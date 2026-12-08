"""
Unified Telemetry Hub, Incremental Log Parser & Markdown Snapshot Renderer.

Ingests:
  1. Incremental log stream (`__GPU_TELEMETRY__`, `__METRIC__`, `key=value`,
     `Stage N: ...`, `step X/Y`, `Alloc round X/Y`, `Allocated <GPU> session`)
  2. Optional live `colab` CLI account/session status & remote piggyback probe
  3. Optional local `nvidia-smi` hardware polling (for GPU workstations / inside Colab)
  4. `DualStateKeepAliveScheduler` + `SniperAndOrchestrator` + `bridge.json` sync
"""

from __future__ import annotations

import collections
import datetime
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence

from . import UPSTREAM_ATTRIBUTION, __version__
from .account import ColabAccountAdapter, atomic_write_json, build_subprocess_env, now_iso, write_agy_bridge
from .catalog import (
    ACCELERATOR_SPECS,
    GPU_TELEMETRY_MARKER,
    METRIC_CATALOG,
    METRIC_LINE_MARKER,
    PROFILES,
    REMOTE_GPU_PROBE_SNIPPET,
    SCHEMA_VERSION,
    ascii_sparkline,
    canonicalize_metric_key,
    get_metric_meta,
    resolve_profiles,
)
from .diagnostics import evaluate_diagnostics
from .keepalive import DualStateKeepAliveScheduler
from .ledger import (
    DEFAULT_ANALYTICS_TZ,
    DEFAULT_MIN_SAMPLES,
    _extract_line_timestamp,
    analyze_allocation_history,
    append_events,
    default_ledger_path,
    get_local_tzinfo,
    make_import_event_id,
    parse_log_allocation_events,
    resolve_timezone,
)
from .orchestrator import SniperAndOrchestrator, SniperConfig

_RE_STAGE = re.compile(r"={3,}\s*(Stage\s+\d+\s*:\s*.+?)\s*={3,}", re.I)
_RE_STAGE_FAIL = re.compile(
    r"\b(Stage\s+\d+)\b.*?(?:exited\s+with\s+rc\s*=\s*[1-9]\d*|\bFAILED\b)",
    re.I,
)
_RE_STAGE_SKIP = re.compile(r"\b(Stage\s+\d+)\b.*?\bSKIPPED\b", re.I)
_RE_SUITE_COMPLETE = re.compile(
    r"\b(?:Suite|Pipeline|Workflow|All\s+stages)\s+COMPLETE(?:D)?\b!?",
    re.I,
)
_RE_PROGRESS_FRAC = re.compile(r"\b(?:step|epoch|ep|iter|trial|update)\s*[=:]?\s*(\d+)\s*/\s*(\d+)\b", re.I)
_RE_PROGRESS_PCT = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\s*%")
_RE_ALLOC_ROUND = re.compile(
    r"(?:Alloc round|Round)\s+(\d+)/(\d+)(?:.*?(?:gpu|trying|Phase\d*:)\s*([A-Za-z0-9_]+))?",
    re.I,
)
_RE_ALLOC_ROUND_PREFIX = re.compile(
    r"\[[^\]]*?:([A-Za-z0-9_]+)\]\s+Alloc round\s+(\d+)/(\d+)",
    re.I,
)
_RE_ALLOC_OK = re.compile(r"Allocated\s+([A-Za-z0-9_]+)\s+session\s+'([^']+)'", re.I)
_RE_STOP_SESS = re.compile(r"Stopping\s+([A-Za-z0-9_]+)?\s*session\s+'([^']+)'", re.I)
_RE_CU_BAL = re.compile(r"\bbalance\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:CU|CCU|compute units)?\b", re.I)
_RE_ERROR = re.compile(
    r"\b(Traceback|CUDA out of memory|OutOfMemoryError|OOM_VRAM_WALL|RuntimeError|Xid|NaN|Transient SSL)\b",
    re.I,
)
# Require `=` OR `: ` (colon followed by whitespace) so `train.py:142` is never misparsed!
_RE_KV_METRIC = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9_/-]{1,28})(?:\s*=\s*|:\s+)([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(ms|s|W|C|°C|GB|MB|%|J|Hz|tok/s|it/s)?\b"
)
_IGNORED_KEYS = {
    "rc", "pid", "port", "seed", "offset", "timeout", "attempt", "round",
    "task", "task_id", "active", "off", "s2a_log_offset", "p0_off", "n",
    "line", "shards", "py", "cpp", "http", "https", "code", "status", "epoch", "ep", "step", "iter", "trial",
}


def compute_heartbeat_health(age_s: Optional[float]) -> str:
    if age_s is None:
        return "UNKNOWN"
    if age_s <= 90.0:
        return "LIVE"
    if age_s <= 240.0:
        return "LAGGING"
    return "STALE"


def probe_local_nvidia_smi(timeout_s: float = 4.0) -> Dict[str, Any]:
    """Query local `nvidia-smi` for 9+ hardware fields (safe no-op on macOS/CPU)."""
    q = ",".join([
        "name", "memory.used", "memory.total", "utilization.gpu", "utilization.memory",
        "power.draw", "power.limit", "temperature.gpu", "clocks.sm",
        "clocks_event_reasons.active", "ecc.errors.uncorrected.volatile.total",
    ])
    try:
        r = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return {"has_gpu": False}
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]

        def _f(i: int) -> Optional[float]:
            try:
                v = parts[i]
                return None if v in ("", "N/A", "[N/A]", "[Not Supported]") else float(v)
            except Exception:
                return None

        mu, mt = _f(1), _f(2)
        pw, pl = _f(5), _f(6)
        thr = parts[9] if len(parts) > 9 and parts[9] not in ("", "N/A", "[N/A]", "[Not Supported]", "0x0000000000000000") else None
        ecc = _f(10)
        return {
            "has_gpu": True,
            "actual_model": parts[0] if parts else None,
            "vram_used_gb": round(mu / 1024.0, 2) if mu is not None else None,
            "vram_total_gb": round(mt / 1024.0, 2) if mt is not None else None,
            "vram_alloc_pct": round(mu / mt * 100.0, 1) if (mu is not None and mt and mt > 0) else None,
            "gpu_util_pct": _f(3),
            "mem_util_pct": _f(4),
            "power_w": pw,
            "power_limit_w": pl,
            "power_tdp_pct": round(pw / pl * 100.0, 1) if (pw is not None and pl and pl > 0) else None,
            "temp_c": _f(7),
            "sm_clock_mhz": _f(8),
            "throttle_reasons": thr,
            "ecc_dbe": int(ecc) if ecc is not None else 0,
        }
    except Exception:
        return {"has_gpu": False}


def emit_metric(metrics_dict: Dict[str, Any], step: Optional[int] = None) -> None:
    """1-line helper any user script can import to emit structured metrics."""
    payload = dict(metrics_dict)
    if step is not None and "step" not in payload:
        payload["step"] = step
    print(f"{METRIC_LINE_MARKER} {json.dumps(payload, ensure_ascii=False)}", flush=True)


def emit_gpu_telemetry() -> Dict[str, Any]:
    """1-line helper any user script can import on a GPU machine to emit 9-field telemetry."""
    hw = probe_local_nvidia_smi()
    print(f"{GPU_TELEMETRY_MARKER} {json.dumps(hw, ensure_ascii=False)}", flush=True)
    return hw


class StudioTelemetryHub:
    """Thread-safe live telemetry aggregator, diagnosis runner & state bridge."""

    def __init__(
        self,
        job_name: str = "colab-studio",
        log_path: Optional[Path] = None,
        status_json_path: Optional[Path] = None,
        bridge_path: Optional[Path] = None,
        live_dir: Optional[Path] = None,
        profile_arg: str = "auto",
        selected_metrics: Optional[Sequence[str]] = None,
        custom_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
        probe_colab: bool = True,
        probe_remote_gpu: bool = False,
        probe_local_hw: bool = False,
        colab_poll_interval_s: float = 25.0,
        proxy_url: Optional[str] = None,
        max_points: int = 400,
        ledger_path: Optional[Path] = None,
        record_ledger: bool = True,
    ) -> None:
        self.job_name = job_name
        self.log_path = log_path
        self.status_json_path = status_json_path
        self.bridge_path = bridge_path
        self.live_dir = live_dir
        self.custom_catalog = custom_catalog or {}
        self.probe_colab = probe_colab
        self.probe_remote_gpu = probe_remote_gpu
        self.probe_local_hw = probe_local_hw
        self.colab_poll_interval_s = max(5.0, float(colab_poll_interval_s))
        self.max_points = max_points
        self.ledger_path = ledger_path
        self.record_ledger = record_ledger

        init_profs, auto_mode = resolve_profiles(profile_arg)
        self._lock = threading.RLock()
        self._active_profiles: List[str] = init_profs
        self._auto_profile_mode: bool = auto_mode
        self._pinned_metrics: List[str] = [canonicalize_metric_key(m) for m in (selected_metrics or []) if m]

        self.account_adapter = ColabAccountAdapter(proxy_url=proxy_url, bridge_path=bridge_path)
        self.keepalive = DualStateKeepAliveScheduler(
            proxy_url=proxy_url,
            on_event=lambda kind, msg: self.record_event(kind, msg),
        )
        self.sniper = SniperAndOrchestrator(
            account_adapter=self.account_adapter,
            on_log=lambda line: self.feed_line(line),
            on_acquired=self._on_sniper_acquired,
            is_session_busy_fn=self._is_runtime_busy,
            ledger_path=ledger_path,
        )
        self._log_mon_window: Deque[str] = collections.deque(maxlen=6)
        self._analytics_tz: str = DEFAULT_ANALYTICS_TZ
        self._analytics_tier: Optional[str] = None
        self._analytics_strategy: Optional[str] = None
        self._analytics_min_samples: int = DEFAULT_MIN_SAMPLES
        self._analytics_cache_key: Optional[tuple] = None
        self._analytics_cache_val: Optional[Dict[str, Any]] = None

        # Incremental log file cursor
        self._log_offset: int = 0
        self._sample_idx: int = 0
        self._last_heartbeat_epoch: Optional[float] = None
        self._last_colab_poll_epoch: float = 0.0
        self._command: Optional[str] = None

        # Core 4-dimension state
        self._gpu: Dict[str, Any] = {
            "has_gpu": False,
            "allocation_state": "NO_GPU",
            "requested_tier": None,
            "actual_model": None,
            "vram_used_gb": None,
            "vram_total_gb": None,
            "vram_alloc_pct": None,
            "gpu_util_pct": None,
            "mem_util_pct": None,
            "power_w": None,
            "power_limit_w": None,
            "power_tdp_pct": None,
            "temp_c": None,
            "sm_clock_mhz": None,
            "throttle_reasons": None,
            "ecc_dbe": 0,
            "session_name": None,
            "alloc_round": None,
            "alloc_max_rounds": None,
        }
        self._account: Dict[str, Any] = {
            "tier": "UNKNOWN",
            "cu_balance": None,
            "cu_burn_rate_per_hr": None,
            "estimated_remaining_hours": None,
            "active_sessions": 0,
            "eligible_gpus": [],
            "eligible_tpus": [],
            "proxy_mode": "direct",
        }
        self._runtime: Dict[str, Any] = {
            "status": "IDLE",
            "current_stage": None,
            "current_task": None,
            "progress_current": None,
            "progress_total": None,
            "progress_pct": None,
            "eta_s": None,
            "error_count": 0,
            "exit_code": None,
        }
        self._stages: Dict[str, Dict[str, Any]] = {}
        self._hw_series: Deque[Dict[str, Any]] = collections.deque(maxlen=max_points)
        self._cu_series: Deque[Dict[str, Any]] = collections.deque(maxlen=max_points)
        self._metrics: Dict[str, Deque[Dict[str, Any]]] = {}
        self._events: Deque[Dict[str, str]] = collections.deque(maxlen=100)
        self._log_tail: Deque[str] = collections.deque(maxlen=500)
        self._started_epoch: float = time.time()

    def _on_sniper_acquired(self, session_name: str, tier: str, auto_keepalive: bool) -> None:
        """Immediately update GPU state & activate keep-alive outside `_lock` upon acquisition."""
        spec = ACCELERATOR_SPECS.get(tier.upper(), {})
        with self._lock:
            self._gpu["has_gpu"] = True
            self._gpu["allocation_state"] = "ALLOCATED_RUNNING"
            self._gpu["session_name"] = session_name
            self._gpu["requested_tier"] = tier.upper()
            self._gpu["actual_model"] = spec.get("label", tier.upper())
            self._gpu["vram_total_gb"] = spec.get("vram_gb")
            self._gpu["power_limit_w"] = spec.get("tdp_w")
            self._gpu["alloc_round"] = None
            self._gpu["alloc_max_rounds"] = None
            self._account["active_sessions"] = max(1, int(self._account.get("active_sessions") or 0))
        self.keepalive.bind_session(session_name, is_busy_fn=self._is_runtime_busy)
        if auto_keepalive and not self.keepalive.status().get("enabled"):
            self.keepalive.start(session_name, execute_cli=not bool(self.sniper._dry_run))

    def _record_external_log_allocation(self, line: str) -> None:
        """Capture external orchestrator allocation outcomes from watched logs into the ledger."""
        if not self.record_ledger or line.lstrip().startswith("[sniper "):
            return
        with self._lock:
            self._log_mon_window.append(line)
            window = list(self._log_mon_window)
        low = line.lower()
        if not (
            "allocated " in low
            or "unavailable in round" in low
            or "while allocating" in low
            or "success on " in low
            or "429" in low
        ):
            return
        src_tag = self.log_path.name if self.log_path else self.job_name
        local_tz = get_local_tzinfo()
        parsed = parse_log_allocation_events(
            window,
            source_tag=src_tag,
            source_tz=local_tz,
            source="log_monitor",
            strategy="external",
        )
        if not parsed:
            return
        # Only persist the event generated by the current outcome line (last in window)
        ev = dict(parsed[-1])
        # Use deterministic event_id when line has a timestamp so re-tailing a log never duplicates
        if _extract_line_timestamp(line, local_tz) is not None:
            ev["event_id"] = make_import_event_id(
                src_tag,
                ev["ts_utc"],
                ev["requested_tier"],
                ev["outcome"],
                ev.get("round"),
                ev.get("session_id"),
            )
        try:
            append_events([ev], ledger_path=self.ledger_path, dedup=True)
        except Exception:
            pass
        with self._lock:
            self._log_mon_window.clear()

    def attach_command(self, cmd_str: str) -> None:
        with self._lock:
            self._command = cmd_str
            self._runtime["status"] = "RUNNING"
            self._last_heartbeat_epoch = time.time()
        self.record_event("start", f"启动托管进程: {cmd_str}")

    def mark_command_exited(self, rc: int) -> None:
        with self._lock:
            self._runtime["exit_code"] = rc
            self._runtime["status"] = "COMPLETED" if rc == 0 else "ERROR"
            if rc == 0 and self._runtime.get("progress_pct") is None:
                self._runtime["progress_pct"] = 100.0
        self.record_event("exit", f"托管命令退出 (rc={rc})")

    def configure_analytics(
        self,
        *,
        timezone_name: Optional[str] = None,
        tier: Optional[str] = None,
        strategy: Optional[str] = None,
        min_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        if timezone_name is not None:
            tz_clean = str(timezone_name).strip()
            resolve_timezone(tz_clean)
        with self._lock:
            if timezone_name is not None:
                self._analytics_tz = str(timezone_name).strip() or DEFAULT_ANALYTICS_TZ
            if tier is not None:
                t_clean = str(tier).strip().upper()
                self._analytics_tier = None if t_clean in ("", "ALL") else t_clean
            if strategy is not None:
                s_clean = str(strategy).strip().lower()
                self._analytics_strategy = None if s_clean in ("", "all") else s_clean
            if min_samples is not None:
                self._analytics_min_samples = max(1, int(min_samples))
        return self.get_analytics()

    def get_analytics(
        self,
        *,
        timezone_name: Optional[str] = None,
        tier: Optional[str] = None,
        strategy: Optional[str] = None,
        days: Optional[int] = None,
        min_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            tz_eff = timezone_name if timezone_name is not None else self._analytics_tz
            tier_eff = tier if tier is not None else self._analytics_tier
            strat_eff = strategy if strategy is not None else self._analytics_strategy
            ms_eff = min_samples if min_samples is not None else self._analytics_min_samples
        eff_path = self.ledger_path or default_ledger_path()
        try:
            st = eff_path.stat()
            file_sig: tuple = (st.st_mtime_ns, st.st_size)
        except OSError:
            file_sig = (None, 0)
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        hour_key = (now_utc.year, now_utc.month, now_utc.day, now_utc.hour)
        cache_key = (str(eff_path), file_sig[0], file_sig[1], tz_eff, tier_eff, strat_eff, days, ms_eff, hour_key)
        with self._lock:
            if self._analytics_cache_key == cache_key and self._analytics_cache_val is not None:
                return self._analytics_cache_val
        result = analyze_allocation_history(
            ledger_path=eff_path,
            timezone_name=tz_eff,
            tier=tier_eff,
            strategy=strat_eff,
            days=days,
            min_samples=ms_eff,
            now_utc=now_utc,
        )
        with self._lock:
            self._analytics_cache_key = cache_key
            self._analytics_cache_val = result
        return result

    def configure_view(
        self,
        profiles: Optional[Sequence[str]] = None,
        pinned_metrics: Optional[Sequence[str]] = None,
        auto_mode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if profiles is not None:
                valid = [p for p in profiles if p in PROFILES]
                if valid:
                    self._active_profiles = valid
            if pinned_metrics is not None:
                self._pinned_metrics = [canonicalize_metric_key(m) for m in pinned_metrics if m]
            if auto_mode is not None:
                self._auto_profile_mode = bool(auto_mode)
        return {
            "active_profiles": list(self._active_profiles),
            "pinned_metrics": list(self._pinned_metrics),
            "auto_profile_mode": self._auto_profile_mode,
        }

    def _clear_allocated_gpu_locked(self) -> None:
        self._gpu["has_gpu"] = False
        self._gpu["session_name"] = None
        self._gpu["actual_model"] = None
        self._gpu["vram_used_gb"] = None
        self._gpu["vram_total_gb"] = None
        self._gpu["vram_alloc_pct"] = None
        self._gpu["gpu_util_pct"] = None
        self._gpu["mem_util_pct"] = None
        self._gpu["power_w"] = None
        self._gpu["power_limit_w"] = None
        self._gpu["power_tdp_pct"] = None
        self._gpu["temp_c"] = None
        self._gpu["sm_clock_mhz"] = None
        self._gpu["throttle_reasons"] = None
        self._gpu["ecc_dbe"] = 0

    def _reset_queuing_if_no_gpu_locked(self) -> None:
        if not self._gpu.get("has_gpu"):
            self._gpu["alloc_round"] = None
            self._gpu["alloc_max_rounds"] = None
            self._gpu["requested_tier"] = None
            if self._gpu.get("allocation_state") == "QUEUING":
                self._gpu["allocation_state"] = "NO_GPU"
            cur_task = str(self._runtime.get("current_task") or "")
            if cur_task.startswith("排队申请"):
                self._runtime["current_task"] = None

    def _find_stage_locked(self, raw_sid: str) -> Optional[Dict[str, Any]]:
        norm = re.sub(r"\s+", " ", raw_sid.strip()).lower()
        for k, st in self._stages.items():
            if re.sub(r"\s+", " ", k.strip()).lower() == norm:
                return st
        return None

    def record_event(self, kind: str, message: str, ts: Optional[str] = None) -> None:
        with self._lock:
            self._events.append({"ts": ts or now_iso(), "kind": kind, "message": message[:220]})

    def ingest_hardware_sample(self, hw: Dict[str, Any], ts: Optional[str] = None) -> None:
        stamp = ts or now_iso()
        with self._lock:
            self._last_heartbeat_epoch = time.time()
            if hw.get("has_gpu") is False:
                return
            self._gpu["has_gpu"] = True
            if self._gpu["allocation_state"] in ("NO_GPU", "QUEUING", "STOPPED"):
                self._gpu["allocation_state"] = "ALLOCATED_RUNNING"
            if self._runtime["status"] == "IDLE":
                self._runtime["status"] = "RUNNING"

            for field in (
                "actual_model", "vram_used_gb", "vram_total_gb", "vram_alloc_pct",
                "gpu_util_pct", "mem_util_pct", "power_w", "power_limit_w",
                "power_tdp_pct", "temp_c", "sm_clock_mhz", "throttle_reasons", "ecc_dbe",
            ):
                if hw.get(field) is not None:
                    self._gpu[field] = hw[field]

            # Compute derived % if missing
            if self._gpu.get("vram_alloc_pct") is None and self._gpu.get("vram_used_gb") is not None and self._gpu.get("vram_total_gb"):
                self._gpu["vram_alloc_pct"] = round(
                    float(self._gpu["vram_used_gb"]) / float(self._gpu["vram_total_gb"]) * 100.0, 1
                )
            if self._gpu.get("power_tdp_pct") is None and self._gpu.get("power_w") is not None:
                lim = self._gpu.get("power_limit_w")
                if not lim and self._gpu.get("requested_tier") in ACCELERATOR_SPECS:
                    lim = ACCELERATOR_SPECS[self._gpu["requested_tier"]].get("tdp_w")
                if lim and float(lim) > 0:
                    self._gpu["power_tdp_pct"] = round(float(self._gpu["power_w"]) / float(lim) * 100.0, 1)

            self._sample_idx += 1
            pt = {"idx": self._sample_idx, "ts": stamp}
            for k in (
                "gpu_util_pct", "power_tdp_pct", "power_w", "mem_util_pct",
                "vram_alloc_pct", "vram_used_gb", "temp_c", "sm_clock_mhz", "ecc_dbe",
            ):
                if self._gpu.get(k) is not None:
                    pt[k] = self._gpu[k]
            self._hw_series.append(pt)
        self.keepalive.notify_activity()

    def ingest_metric_point(self, key: str, value: float, step: Optional[int] = None, ts: Optional[str] = None) -> None:
        canon = canonicalize_metric_key(key)
        if canon in _IGNORED_KEYS:
            return
        stamp = ts or now_iso()
        with self._lock:
            self._last_heartbeat_epoch = time.time()
            if canon == "cu_balance":
                self._account["cu_balance"] = float(value)
                self._cu_series.append({"x": len(self._cu_series) + 1, "y": float(value), "ts": stamp})
                return
            if canon == "cu_burn_rate":
                self._account["cu_burn_rate_per_hr"] = float(value)
                return

            dq = self._metrics.setdefault(canon, collections.deque(maxlen=self.max_points))
            x_val = int(step) if step is not None else (dq[-1]["x"] + 1 if dq else 1)
            dq.append({"x": x_val, "y": round(float(value), 6), "ts": stamp})

            if self._auto_profile_mode:
                meta = get_metric_meta(canon, self.custom_catalog)
                prof = meta.get("profile")
                if prof in PROFILES and prof not in self._active_profiles:
                    self._active_profiles.append(prof)
        self.keepalive.notify_activity()

    def feed_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            return
        stamp = now_iso()
        with self._lock:
            self._log_tail.append(line)
            self._last_heartbeat_epoch = time.time()
            if self._runtime["status"] == "IDLE":
                self._runtime["status"] = "RUNNING"

        # 1. Structured __GPU_TELEMETRY__
        g_idx = line.find(GPU_TELEMETRY_MARKER)
        if g_idx >= 0:
            try:
                obj = json.loads(line[g_idx + len(GPU_TELEMETRY_MARKER):].strip())
                if isinstance(obj, dict):
                    self.ingest_hardware_sample(obj, ts=stamp)
                    return
            except Exception:
                pass

        # 2. Structured __METRIC__
        m_idx = line.find(METRIC_LINE_MARKER)
        if m_idx >= 0:
            try:
                obj = json.loads(line[m_idx + len(METRIC_LINE_MARKER):].strip())
                if isinstance(obj, dict):
                    step_val = int(obj["step"]) if isinstance(obj.get("step"), (int, float)) else None
                    for k, v in obj.items():
                        if k in ("step", "ts", "stage", "series") or not isinstance(v, (int, float)) or isinstance(v, bool):
                            continue
                        self.ingest_metric_point(k, float(v), step=step_val, ts=stamp)
                    return
            except Exception:
                pass

        # 3. Stage transitions, failure/skip & suite completion
        m_st = _RE_STAGE.search(line)
        if m_st and "===" in line:
            st_title = m_st.group(1).strip()
            sid = st_title.split(":")[0].strip()
            with self._lock:
                for prev in self._stages.values():
                    if prev["status"] == "RUNNING":
                        prev["status"] = "DONE"
                self._stages[sid] = {"id": sid, "name": st_title, "status": "RUNNING"}
                self._runtime["current_stage"] = st_title
                self._reset_queuing_if_no_gpu_locked()
            self.record_event("stage", f"进入阶段 {st_title}", ts=stamp)
        else:
            m_sf = _RE_STAGE_FAIL.search(line)
            if m_sf:
                sid_raw = re.sub(r"\s+", " ", m_sf.group(1).strip())
                with self._lock:
                    existing = self._find_stage_locked(sid_raw)
                    if existing is not None:
                        existing["status"] = "FAILED"
                    else:
                        self._stages[sid_raw] = {"id": sid_raw, "name": sid_raw, "status": "FAILED"}
                    self._reset_queuing_if_no_gpu_locked()
                self.record_event("stage_failed", f"阶段失败 {sid_raw}", ts=stamp)
            else:
                m_sk = _RE_STAGE_SKIP.search(line)
                if m_sk:
                    sid_raw = re.sub(r"\s+", " ", m_sk.group(1).strip())
                    with self._lock:
                        existing = self._find_stage_locked(sid_raw)
                        if existing is not None:
                            existing["status"] = "SKIPPED"
                        else:
                            self._stages[sid_raw] = {"id": sid_raw, "name": sid_raw, "status": "SKIPPED"}
                    self.record_event("stage_skipped", f"阶段跳过 {sid_raw}", ts=stamp)

            if _RE_SUITE_COMPLETE.search(line):
                with self._lock:
                    for st in self._stages.values():
                        if st.get("status") == "RUNNING":
                            st["status"] = "DONE"
                    self._runtime["status"] = "COMPLETED"
                    self._reset_queuing_if_no_gpu_locked()
                self.record_event("completed", f"编排完成: {line.strip()[:140]}", ts=stamp)

        # 4. Allocation queuing / session acquisition / teardown
        self._record_external_log_allocation(line)
        m_arp = _RE_ALLOC_ROUND_PREFIX.search(line)
        m_ar = _RE_ALLOC_ROUND.search(line)
        if m_arp or m_ar:
            if m_arp:
                tier = m_arp.group(1).upper()
                rnd, max_r = int(m_arp.group(2)), int(m_arp.group(3))
            else:
                assert m_ar is not None
                rnd, max_r = int(m_ar.group(1)), int(m_ar.group(2))
                tier = (m_ar.group(3) or self._gpu.get("requested_tier") or "GPU").upper()
            with self._lock:
                self._clear_allocated_gpu_locked()
                self._gpu["allocation_state"] = "QUEUING"
                self._gpu["requested_tier"] = tier
                self._gpu["alloc_round"] = rnd
                self._gpu["alloc_max_rounds"] = max_r
                self._account["active_sessions"] = 0
                max_lbl = "∞" if max_r == 0 else str(max_r)
                self._runtime["current_task"] = f"排队申请 {tier} (第 {rnd}/{max_lbl} 轮)"
            self.keepalive.bind_session(None)

        m_ok = _RE_ALLOC_OK.search(line)
        if m_ok:
            tier, sess = m_ok.group(1).upper(), m_ok.group(2)
            spec = ACCELERATOR_SPECS.get(tier, {})
            with self._lock:
                self._gpu["has_gpu"] = True
                self._gpu["allocation_state"] = "ALLOCATED_RUNNING"
                self._gpu["requested_tier"] = tier
                self._gpu["actual_model"] = spec.get("label", tier)
                self._gpu["vram_total_gb"] = spec.get("vram_gb")
                self._gpu["vram_used_gb"] = None
                self._gpu["vram_alloc_pct"] = None
                self._gpu["power_limit_w"] = spec.get("tdp_w")
                self._gpu["power_w"] = None
                self._gpu["power_tdp_pct"] = None
                self._gpu["session_name"] = sess
                self._gpu["alloc_round"] = None
                self._gpu["alloc_max_rounds"] = None
                self._account["active_sessions"] = max(1, int(self._account.get("active_sessions") or 0))
            self.keepalive.bind_session(sess, is_busy_fn=self._is_runtime_busy)
            self.record_event("allocated", f"拿卡成功: {tier} (Session={sess})", ts=stamp)

        m_stop = _RE_STOP_SESS.search(line)
        if m_stop:
            sess = m_stop.group(2)
            with self._lock:
                self._clear_allocated_gpu_locked()
                self._gpu["allocation_state"] = "STOPPED"
                self._account["active_sessions"] = 0
            self.keepalive.bind_session(None)
            self.record_event("stopped", f"已释放会话 {sess}", ts=stamp)

        # 5. CU Balance mentions
        m_cu = _RE_CU_BAL.search(line)
        if m_cu:
            self.ingest_metric_point("cu_balance", float(m_cu.group(1)), ts=stamp)

        # 6. Progress fraction (`step 120/1000`) or percentage
        step_for_kv: Optional[int] = None
        m_pf = _RE_PROGRESS_FRAC.search(line)
        if m_pf:
            cur, tot = int(m_pf.group(1)), int(m_pf.group(2))
            step_for_kv = cur
            if tot > 0 and cur <= tot:
                pct = round(cur / tot * 100.0, 1)
                elapsed = max(1.0, time.time() - self._started_epoch)
                eta = int(round(elapsed * (tot - cur) / max(1, cur))) if cur > 0 else None
                with self._lock:
                    self._runtime["progress_current"] = cur
                    self._runtime["progress_total"] = tot
                    self._runtime["progress_pct"] = pct
                    self._runtime["eta_s"] = eta
                    self._runtime["current_task"] = line.strip()[:140]
        else:
            m_pct = _RE_PROGRESS_PCT.search(line)
            if m_pct and any(w in line.lower() for w in ("progress", "it/s", "s/it", "|", "[")):
                pct = min(100.0, float(m_pct.group(1)))
                with self._lock:
                    self._runtime["progress_pct"] = round(pct, 1)

        # 7. Error / OOM detection
        if _RE_ERROR.search(line):
            with self._lock:
                self._runtime["error_count"] = int(self._runtime.get("error_count") or 0) + 1
            if "OOM" in line.upper() or "OUT OF MEMORY" in line.upper():
                self.record_event("oom", f"检测到显存溢出 (OOM): {line.strip()[:140]}", ts=stamp)

        # 8. Unstructured key=value metric discovery
        for match in _RE_KV_METRIC.finditer(line):
            raw_k, raw_v = match.group(1), match.group(2)
            canon = canonicalize_metric_key(raw_k)
            if canon in _IGNORED_KEYS:
                continue
            try:
                val = float(raw_v)
            except ValueError:
                continue
            if canon in ("vram_used_gb", "power_w", "temp_c", "gpu_util_pct", "mem_util_pct", "sm_clock_mhz"):
                self.ingest_hardware_sample({"has_gpu": True, canon: val}, ts=stamp)
            else:
                self.ingest_metric_point(canon, val, step=step_for_kv, ts=stamp)

    def _is_runtime_busy(self) -> bool:
        with self._lock:
            if self._runtime.get("status") != "RUNNING":
                return False
            if self._last_heartbeat_epoch is None:
                return False
            return (time.time() - self._last_heartbeat_epoch) < 60.0

    def _refresh_inputs(self, force_colab: bool = False) -> None:
        # 1. Incremental read from watched log file
        if self.log_path and self.log_path.exists():
            try:
                size = self.log_path.stat().st_size
                if size < self._log_offset:
                    self._log_offset = 0
                if size > self._log_offset:
                    with self.log_path.open("rb") as fh:
                        fh.seek(self._log_offset)
                        chunk = fh.read()
                        self._log_offset = fh.tell()
                    for ln in chunk.decode("utf-8", errors="replace").splitlines():
                        self.feed_line(ln)
            except Exception:
                pass

        # 2. Merge structured status.json if configured
        if self.status_json_path and self.status_json_path.exists():
            try:
                st = json.loads(self.status_json_path.read_text(encoding="utf-8"))
                if isinstance(st, dict):
                    with self._lock:
                        if isinstance(st.get("gpu"), dict):
                            for k, v in st["gpu"].items():
                                if v is not None:
                                    self._gpu[k] = v
                        if isinstance(st.get("account"), dict):
                            for k, v in st["account"].items():
                                if v is not None:
                                    self._account[k] = v
                        if isinstance(st.get("runtime"), dict):
                            for k, v in st["runtime"].items():
                                if v is not None:
                                    self._runtime[k] = v
            except Exception:
                pass

        # 3. Local GPU hardware poll if enabled
        if self.probe_local_hw:
            hw = probe_local_nvidia_smi()
            if hw.get("has_gpu"):
                self.ingest_hardware_sample(hw)

        # 4. Periodic Colab CLI / bridge.json poll
        now = time.time()
        if self.probe_colab and (force_colab or (now - self._last_colab_poll_epoch >= self.colab_poll_interval_s)):
            self._last_colab_poll_epoch = now
            acct = self.account_adapter.query_live()
            with self._lock:
                if acct.tier != "UNKNOWN":
                    self._account["tier"] = acct.tier
                if acct.cu_burn_rate_per_hr is not None:
                    self._account["cu_burn_rate_per_hr"] = acct.cu_burn_rate_per_hr
                if acct.estimated_remaining_hours is not None:
                    self._account["estimated_remaining_hours"] = acct.estimated_remaining_hours
                if acct.eligible_gpus:
                    self._account["eligible_gpus"] = acct.eligible_gpus
                if acct.eligible_tpus:
                    self._account["eligible_tpus"] = acct.eligible_tpus
                self._account["proxy_mode"] = acct.proxy_mode
                if acct.source != "none":
                    self._account["active_sessions"] = acct.active_sessions
                if acct.sessions and not self._gpu.get("session_name"):
                    s0 = acct.sessions[0]
                    self._gpu["session_name"] = s0["name"]
                    self._gpu["has_gpu"] = True
                    self._gpu["allocation_state"] = "ALLOCATED_RUNNING"
                    if s0.get("accelerator"):
                        self._gpu["requested_tier"] = s0["accelerator"]
                        spec = ACCELERATOR_SPECS.get(s0["accelerator"], {})
                        self._gpu["actual_model"] = self._gpu.get("actual_model") or spec.get("label")
                        self._gpu["vram_total_gb"] = self._gpu.get("vram_total_gb") or spec.get("vram_gb")
                    self.keepalive.bind_session(s0["name"], is_busy_fn=self._is_runtime_busy)
                elif (
                    acct.source == "colab_cli"
                    and acct.active_sessions == 0
                    and not acct.sessions
                    and not self.probe_local_hw
                ):
                    if self._gpu.get("has_gpu") or self._gpu.get("session_name") or self._gpu.get("actual_model"):
                        self._clear_allocated_gpu_locked()
                        self.keepalive.bind_session(None)
                    if self._gpu.get("alloc_round") is not None:
                        self._gpu["allocation_state"] = "QUEUING"
                    elif self._gpu.get("allocation_state") in ("ALLOCATED_RUNNING", "ALLOCATED_IDLE"):
                        self._gpu["allocation_state"] = "NO_GPU"
            if acct.cu_balance is not None:
                self.ingest_metric_point("cu_balance", acct.cu_balance)

            # Optional active remote GPU probe via `colab exec` (stdin)
            sess = self._gpu.get("session_name")
            if self.probe_remote_gpu and sess and self.account_adapter.has_colab_cli():
                env = build_subprocess_env(self.account_adapter.proxy_url)
                try:
                    r = subprocess.run(
                        ["colab", "exec", "-s", sess, "--timeout", "20"],
                        input=REMOTE_GPU_PROBE_SNIPPET + "\n",
                        capture_output=True,
                        text=True,
                        timeout=30,
                        env=env,
                    )
                    for ln in (r.stdout or "").splitlines():
                        if GPU_TELEMETRY_MARKER in ln:
                            self.feed_line(ln)
                except Exception:
                    pass

    def snapshot(self, force_colab: bool = False, log_tail_limit: int = 80) -> Dict[str, Any]:
        self._refresh_inputs(force_colab=force_colab)
        need_ka_bind: Optional[str] = None
        need_ka_start: Optional[str] = None
        with self._lock:
            hb_age = round(time.time() - self._last_heartbeat_epoch, 1) if self._last_heartbeat_epoch else None
            hb_health = compute_heartbeat_health(hb_age)

            sniper_st = self.sniper.status()
            if sniper_st["state"] == "QUEUING":
                self._gpu["allocation_state"] = "QUEUING"
                self._gpu["requested_tier"] = sniper_st["current_target"]
                self._gpu["alloc_round"] = sniper_st["current_round"]
                self._gpu["alloc_max_rounds"] = sniper_st["max_rounds"]
            elif sniper_st["state"] == "ACQUIRED" and sniper_st["acquired_session"]:
                prev_sess = self._gpu.get("session_name")
                self._gpu["has_gpu"] = True
                self._gpu["allocation_state"] = "ALLOCATED_RUNNING"
                self._gpu["session_name"] = sniper_st["acquired_session"]
                self._gpu["requested_tier"] = sniper_st["acquired_tier"]
                if prev_sess != sniper_st["acquired_session"]:
                    need_ka_bind = sniper_st["acquired_session"]
                    if sniper_st.get("auto_keepalive"):
                        need_ka_start = sniper_st["acquired_session"]

            if self._runtime["status"] == "RUNNING" and hb_health == "STALE" and self._gpu["has_gpu"]:
                alloc_state = "STALE_UNKNOWN"
            else:
                alloc_state = self._gpu["allocation_state"]

            gpu_copy = dict(self._gpu)
            gpu_copy["allocation_state"] = alloc_state

            rt_copy = dict(self._runtime)
            rt_copy["heartbeat_age_s"] = hb_age
            rt_copy["heartbeat_health"] = hb_health

            tail_cap = max(80, int(log_tail_limit or 80))
            log_tail_out = list(self._log_tail)[-tail_cap:]
            if tail_cap > len(self._log_tail) and self.log_path and self.log_path.exists():
                try:
                    with self.log_path.open("r", encoding="utf-8", errors="replace") as fh:
                        dq_tail: Deque[str] = collections.deque(
                            (ln.rstrip("\r\n") for ln in fh if ln.strip()),
                            maxlen=tail_cap,
                        )
                    log_tail_out = list(dq_tail)
                except OSError:
                    pass
            metrics_dict = {k: list(v) for k, v in self._metrics.items()}

        if need_ka_bind:
            self.keepalive.bind_session(need_ka_bind, is_busy_fn=self._is_runtime_busy)
            if need_ka_start and not self.keepalive.status().get("enabled"):
                self.keepalive.start(need_ka_start, execute_cli=not bool(sniper_st.get("dry_run")))

        try:
            analytics_data = self.get_analytics()
        except Exception:
            analytics_data = None

        with self._lock:
            snap: Dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "studio_version": __version__,
                "attribution": UPSTREAM_ATTRIBUTION,
                "updated_at": now_iso(),
                "job_name": self.job_name,
                "command": self._command,
                "log_path": str(self.log_path) if self.log_path else None,
                "active_profiles": list(self._active_profiles),
                "pinned_metrics": list(self._pinned_metrics),
                "auto_profile_mode": self._auto_profile_mode,
                "gpu": gpu_copy,
                "account": dict(self._account),
                "runtime": rt_copy,
                "keepalive": self.keepalive.status(),
                "sniper": sniper_st,
                "analytics": analytics_data,
                "stages": list(self._stages.values()),
                "hw_series": list(self._hw_series),
                "cu_series": list(self._cu_series),
                "metrics": metrics_dict,
                "events": list(self._events),
                "log_tail": log_tail_out,
            }

        snap["diagnostics"] = evaluate_diagnostics(snap)

        # Persist live artifacts & agy-colab-panel compatible bridge.json if configured
        if self.live_dir:
            try:
                atomic_write_json(self.live_dir / "status.json", snap)
                (self.live_dir / "STATUS.md").write_text(render_markdown_report(snap), encoding="utf-8")
            except Exception:
                pass
        if self.bridge_path:
            try:
                write_agy_bridge(self.bridge_path, snap)
            except Exception:
                pass
        return snap


def render_markdown_report(snap: Dict[str, Any]) -> str:
    """Render the mandatory 4-element Colab observability report with ASCII sparklines."""
    g = snap.get("gpu") or {}
    a = snap.get("account") or {}
    r = snap.get("runtime") or {}
    ka = snap.get("keepalive") or {}
    diags = snap.get("diagnostics") or []

    badge_map = {
        "ALLOCATED_RUNNING": "🟢 有卡 · 运行中 (ALLOCATED_RUNNING)",
        "ALLOCATED_IDLE": "🔵 有卡 · 空闲待命 (ALLOCATED_IDLE)",
        "QUEUING": "🟡 无卡 · Sniper 排队申请中 (QUEUING)",
        "NO_GPU": "⚪ 无卡 (NO_GPU)",
        "STOPPED": "⚪ 已安全释放 (STOPPED)",
        "STALE_UNKNOWN": "🔴 心跳超时/状态不明 (STALE_UNKNOWN)",
        "ERROR_ABORTED": "🔴 异常中止 (ERROR_ABORTED)",
    }
    state_str = badge_map.get(g.get("allocation_state", "NO_GPU"), str(g.get("allocation_state")))
    max_r = g.get("alloc_max_rounds")
    max_r_lbl = "∞" if max_r == 0 else (str(max_r) if max_r is not None else "?")
    sess_str = g.get("session_name") or (
        f"第 {g.get('alloc_round')}/{max_r_lbl} 轮" if g.get("alloc_round") else "无"
    )
    vram_str = (
        f"{g['vram_used_gb']} / {g['vram_total_gb']} GB ({g.get('vram_alloc_pct', '—')}%)"
        if (g.get("vram_used_gb") is not None and g.get("vram_total_gb") is not None)
        else (f"{g['vram_total_gb']} GB (标称)" if g.get("vram_total_gb") else "—")
    )
    hw_str = " · ".join(
        x for x in [
            f"GPU {g['gpu_util_pct']}%" if g.get("gpu_util_pct") is not None else "",
            f"MemBW {g['mem_util_pct']}%" if g.get("mem_util_pct") is not None else "",
            f"Power {g['power_w']}W ({g.get('power_tdp_pct', '—')}% TDP)" if g.get("power_w") is not None else "",
            f"Temp {g['temp_c']}°C" if g.get("temp_c") is not None else "",
        ] if x
    ) or "—"
    cu_str = f"{a['cu_balance']:.2f} CU" if a.get("cu_balance") is not None else "—"
    if a.get("cu_burn_rate_per_hr"):
        cu_str += f" (-{a['cu_burn_rate_per_hr']:.2f}/hr)"

    model_str = (g.get("actual_model") or g.get("requested_tier") or "未分配") if g.get("has_gpu") else "未分配"
    lines = [
        f"## ⚡ Colab Studio 实时状态 (`{snap.get('job_name')}`) · Profiles: `{','.join(snap.get('active_profiles', []))}`",
        "",
        f"- **1. 是否有卡**：**{state_str}** | Session：`{sess_str}` | 活跃会话：`{a.get('active_sessions', 0)}` | 4m 保活：`{'开启' if ka.get('enabled') else '待命'}` (空闲倒计时 `{ka.get('idle_remaining_min', 90.0)}m`)",
        f"- **2. 什么卡**：`{model_str}` (申请 `{g.get('requested_tier') or '—'}`) | 显存：`{vram_str}` | 硬件：`{hw_str}` | 套餐/余额：`{a.get('tier', 'UNKNOWN')} · {cu_str}`",
        f"- **3. 运行状态**：`{r.get('status')}` | 阶段：`{r.get('current_stage') or '—'}` | 进度：`{r.get('progress_pct') if r.get('progress_pct') is not None else '—'}%` | 心跳：`{r.get('heartbeat_health')}`（`{r.get('heartbeat_age_s') if r.get('heartbeat_age_s') is not None else '—'}s` 前）| 异常计数：`{r.get('error_count', 0)}`",
    ]
    if r.get("current_task"):
        lines.append(f"- **当前子任务**：`{r['current_task']}`")

    if diags:
        lines.extend(["", "### ⚠️ 自动交叉诊断 (Diagnostics)"])
        for d in diags:
            icon = "🔴" if d["severity"] == "critical" else ("🟡" if d["severity"] == "warning" else "🔵")
            lines.append(f"- {icon} **[{d['id']}] {d['title']}** — {d['action']}")

    lines.extend(["", "### 📈 实时曲线 (ASCII Sparklines)"])
    hw_series = snap.get("hw_series") or []
    for hk in ("gpu_util_pct", "power_tdp_pct", "mem_util_pct", "vram_alloc_pct", "temp_c"):
        vals = [float(p[hk]) for p in hw_series if p.get(hk) is not None]
        if vals:
            meta = METRIC_CATALOG.get(hk, {})
            u = meta.get("unit", "")
            lines.append(
                f"- `{hk}`: `{ascii_sparkline(vals)}` (min={min(vals):.1f}{u}, last={vals[-1]:.1f}{u}, max={max(vals):.1f}{u}, n={len(vals)})"
            )

    for mk, pts in (snap.get("metrics") or {}).items():
        vals = [float(p["y"]) for p in pts if p.get("y") is not None]
        if vals:
            meta = get_metric_meta(mk)
            u = meta.get("unit", "")
            lines.append(
                f"- `{mk}`: `{ascii_sparkline(vals)}` (min={min(vals):.4g}{u}, last={vals[-1]:.4g}{u}, max={max(vals):.4g}{u}, n={len(vals)})"
            )

    cu_pts = snap.get("cu_series") or []
    if cu_pts:
        cvals = [float(p["y"]) for p in cu_pts]
        lines.append(f"- `cu_balance`: `{ascii_sparkline(cvals)}` ({cvals[0]:.2f} → {cvals[-1]:.2f} CU)")

    lines.extend([
        "",
        f"> _Inspired by & compatible (`bridge.json`) with [cyscjl/agy-colab-panel]({UPSTREAM_ATTRIBUTION['upstream_url']})_",
    ])
    return "\n".join(lines)


def _select_brief_metrics(
    snap: Dict[str, Any],
    *,
    all_metrics: bool = False,
    custom_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
) -> tuple[Dict[str, List[Dict[str, Any]]], int]:
    """Filter raw metrics to Catalog-known + pinned keys unless `all_metrics=True`."""
    raw_metrics = snap.get("metrics") or {}
    pinned = set(snap.get("pinned_metrics") or [])
    known = set(METRIC_CATALOG.keys())
    if custom_catalog:
        known.update(custom_catalog.keys())

    selected: Dict[str, List[Dict[str, Any]]] = {}
    omitted = 0
    for mk, pts in raw_metrics.items():
        if not pts:
            continue
        if all_metrics or mk in known or mk in pinned:
            selected[mk] = pts
        else:
            omitted += 1
    return selected, omitted


def build_brief_snapshot(
    snap: Dict[str, Any],
    *,
    all_metrics: bool = False,
    section: Optional[str] = None,
    tail: int = 0,
    custom_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a low-token structured summary snapshot (~150-250 tokens) with optional drill-down."""
    g = snap.get("gpu") or {}
    a = snap.get("account") or {}
    r = snap.get("runtime") or {}
    stages = snap.get("stages") or []
    diags = snap.get("diagnostics") or []
    selected_metrics, omitted_noise = _select_brief_metrics(
        snap, all_metrics=all_metrics, custom_catalog=custom_catalog,
    )

    latest_metrics: Dict[str, Any] = {}
    for mk, pts in selected_metrics.items():
        vals = [p["y"] for p in pts if p.get("y") is not None]
        if vals:
            latest_metrics[mk] = vals[-1]

    brief: Dict[str, Any] = {
        "job_name": snap.get("job_name"),
        "log_path": snap.get("log_path"),
        "updated_at": snap.get("updated_at"),
        "status": {
            "allocation_state": g.get("allocation_state", "NO_GPU"),
            "has_gpu": bool(g.get("has_gpu")),
            "gpu_model": g.get("actual_model") if g.get("has_gpu") else None,
            "requested_tier": g.get("requested_tier"),
            "session_name": g.get("session_name"),
            "alloc_round": g.get("alloc_round"),
            "alloc_max_rounds": g.get("alloc_max_rounds"),
            "active_sessions": a.get("active_sessions", 0),
            "tier": a.get("tier", "UNKNOWN"),
            "cu_balance": a.get("cu_balance"),
            "cu_burn_rate_per_hr": a.get("cu_burn_rate_per_hr"),
            "runtime_status": r.get("status", "IDLE"),
            "current_stage": r.get("current_stage"),
            "current_task": r.get("current_task"),
            "progress_pct": r.get("progress_pct"),
            "heartbeat_health": r.get("heartbeat_health", "UNKNOWN"),
            "heartbeat_age_s": r.get("heartbeat_age_s"),
            "error_count": r.get("error_count", 0),
        },
        "stages": [
            {"id": s.get("id"), "name": s.get("name"), "status": s.get("status")}
            for s in stages
        ],
        "metrics": latest_metrics,
        "omitted_noise_metrics": omitted_noise,
        "diagnostics": [
            {"id": d.get("id"), "severity": d.get("severity"), "title": d.get("title")}
            for d in diags
        ],
    }

    if g.get("has_gpu"):
        hw_latest = {
            k: g.get(k)
            for k in ("vram_used_gb", "vram_total_gb", "vram_alloc_pct", "gpu_util_pct", "mem_util_pct", "power_w", "power_tdp_pct", "temp_c")
            if g.get(k) is not None
        }
        if hw_latest:
            brief["hardware"] = hw_latest

    if section == "logs" or tail > 0:
        n_tail = tail if tail > 0 else 15
        brief["log_tail"] = list(snap.get("log_tail") or [])[-n_tail:]

    if section == "metrics":
        details: Dict[str, Any] = {}
        for mk, pts in selected_metrics.items():
            vals = [float(p["y"]) for p in pts if p.get("y") is not None]
            if vals:
                meta = get_metric_meta(mk, custom_catalog)
                details[mk] = {
                    "min": round(min(vals), 4),
                    "last": round(vals[-1], 4),
                    "max": round(max(vals), 4),
                    "n": len(vals),
                    "unit": meta.get("unit", ""),
                    "sparkline": ascii_sparkline(vals),
                }
        brief["metrics_detail"] = details

    if section == "diagnostics":
        brief["diagnostics"] = list(diags)

    return brief


def render_brief_report(
    snap: Dict[str, Any],
    *,
    all_metrics: bool = False,
    section: Optional[str] = None,
    tail: int = 0,
    custom_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    """Render an Agent-friendly ~150-250 token status summary with optional drill-down."""
    g = snap.get("gpu") or {}
    a = snap.get("account") or {}
    r = snap.get("runtime") or {}
    stages = snap.get("stages") or []
    diags = snap.get("diagnostics") or []
    selected_metrics, omitted_noise = _select_brief_metrics(
        snap, all_metrics=all_metrics, custom_catalog=custom_catalog,
    )

    state_short = {
        "ALLOCATED_RUNNING": "🟢 运行中",
        "ALLOCATED_IDLE": "🔵 空闲有卡",
        "QUEUING": "🟡 排队抢卡",
        "NO_GPU": "⚪ 无卡",
        "STOPPED": "⚪ 已释放",
        "STALE_UNKNOWN": "🔴 心跳超时",
        "ERROR_ABORTED": "🔴 异常中止",
    }.get(g.get("allocation_state", "NO_GPU"), str(g.get("allocation_state", "NO_GPU")))

    if g.get("allocation_state") == "QUEUING" and g.get("alloc_round"):
        max_r = g.get("alloc_max_rounds")
        max_r_lbl = "∞" if max_r == 0 else (str(max_r) if max_r is not None else "?")
        state_short += f" ({g['alloc_round']}/{max_r_lbl}轮)"

    model_str = (g.get("actual_model") or g.get("requested_tier") or "未分配") if g.get("has_gpu") else "未分配"
    req_str = f" (申请 {g['requested_tier']})" if g.get("requested_tier") else ""
    cu_str = f"{a['cu_balance']:.2f} CU" if a.get("cu_balance") is not None else "—"
    tier_str = f"{a.get('tier', 'UNKNOWN')} {cu_str}" if a.get("tier") and a.get("tier") != "UNKNOWN" else cu_str

    core_parts = [
        f"⚡ `{snap.get('job_name')}`",
        state_short,
        f"卡: `{model_str}`{req_str}",
        f"会话: `{a.get('active_sessions', 0)}`",
        f"余额: `{tier_str}`",
        f"运行: `{r.get('status', 'IDLE')}` · 心跳 `{r.get('heartbeat_health', 'UNKNOWN')}`",
    ]
    if g.get("has_gpu"):
        hw_bits = []
        if g.get("gpu_util_pct") is not None:
            hw_bits.append(f"GPU {g['gpu_util_pct']}%")
        if g.get("power_tdp_pct") is not None:
            hw_bits.append(f"TDP {g['power_tdp_pct']}%")
        if g.get("vram_alloc_pct") is not None:
            hw_bits.append(f"VRAM {g['vram_alloc_pct']}%")
        if hw_bits:
            core_parts.append(" / ".join(hw_bits))

    lines = [" | ".join(core_parts)]

    if stages:
        done_cnt = sum(1 for s in stages if s.get("status") == "DONE")
        st_items = []
        for s in stages:
            st_val = s.get("status")
            if st_val == "DONE":
                icon = "✅"
            elif st_val == "FAILED":
                icon = "❌"
            elif st_val == "SKIPPED":
                icon = "⏭️"
            elif g.get("allocation_state") == "QUEUING":
                icon = "🟡"
            else:
                icon = "🔵"
            sname = str(s.get("name") or s.get("id") or "")
            if len(sname) > 42:
                sname = sname[:39] + "..."
            st_items.append(f"{icon} {sname}")
        lines.append(f"- **阶段 ({done_cnt}/{len(stages)})**：" + " · ".join(st_items))
    elif r.get("current_stage"):
        lines.append(f"- **阶段**：`{r['current_stage']}`")

    task_bits = []
    if r.get("current_task"):
        task_bits.append(str(r["current_task"])[:100])
    if r.get("progress_pct") is not None and g.get("allocation_state") != "QUEUING":
        task_bits.append(f"进度 {r['progress_pct']}%")
    if r.get("error_count"):
        task_bits.append(f"日志错误计数 {r['error_count']}")
    if task_bits:
        lines.append(f"- **当前**：" + " | ".join(task_bits))

    if selected_metrics:
        m_items = []
        for mk, pts in selected_metrics.items():
            vals = [float(p["y"]) for p in pts if p.get("y") is not None]
            if not vals:
                continue
            unit = get_metric_meta(mk, custom_catalog).get("unit", "")
            m_items.append(f"`{mk}={vals[-1]:.4g}{unit}`")
        note = f"（已过滤 {omitted_noise} 项非核心键值，`--all-metrics` 可展开）" if omitted_noise > 0 else ""
        lines.append(f"- **核心指标**：{' · '.join(m_items)}{note}")
    elif omitted_noise > 0:
        lines.append(f"- **核心指标**：无（已过滤 {omitted_noise} 项非核心键值，`--all-metrics` 可展开）")

    if diags:
        d_items = [
            f"{'🔴' if d.get('severity') == 'critical' else '🟡'} `[{d.get('id')}]` {d.get('title')}"
            for d in diags
        ]
        lines.append("- **告警**：" + "；".join(d_items))

    # Optional progressive drill-down sections
    if section == "metrics":
        lines.append("")
        lines.append("### 指标详情 (`--section metrics`)")
        for mk, pts in selected_metrics.items():
            vals = [float(p["y"]) for p in pts if p.get("y") is not None]
            if vals:
                u = get_metric_meta(mk, custom_catalog).get("unit", "")
                lines.append(
                    f"- `{mk}`: `{ascii_sparkline(vals)}` (min={min(vals):.4g}{u}, last={vals[-1]:.4g}{u}, max={max(vals):.4g}{u}, n={len(vals)})"
                )
        if not selected_metrics:
            lines.append("- 无匹配指标")

    if section == "diagnostics":
        lines.append("")
        lines.append("### 诊断详情 (`--section diagnostics`)")
        if diags:
            for d in diags:
                icon = "🔴" if d.get("severity") == "critical" else ("🟡" if d.get("severity") == "warning" else "🔵")
                lines.append(f"- {icon} **[{d.get('id')}] {d.get('title')}** — {d.get('action')}")
        else:
            lines.append("- 无活跃异常告警")

    if section == "logs" or tail > 0:
        n_tail = tail if tail > 0 else 15
        tail_lines = list(snap.get("log_tail") or [])[-n_tail:]
        lines.append("")
        lines.append(f"### 最近日志 (`tail={len(tail_lines)}`)")
        if tail_lines:
            lines.append("```text")
            lines.extend(tail_lines)
            lines.append("```")
        else:
            lines.append("- 暂无日志行")

    return "\n".join(lines)
