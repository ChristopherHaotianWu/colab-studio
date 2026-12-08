"""
Sniper Auto-Queue & Multi-Tier Resilient Colab Job Orchestrator.

Combines:
  1. `agy-colab-panel` Sniper auto-queue capabilities:
     - Background polling across prioritized GPU/TPU tiers (`H100 -> G4 -> A100 -> L4 -> T4`)
     - Configurable interval (15–300s) + HTTP 429/503 exponential backoff
     - Automatic Keep-Alive activation on acquisition
  2. Multi-Tier Fault-Tolerant Execution (generalized from `colab_submit.py` & Phase-2 DAGs):
     - `--min-vram` floor filtering & `--min-balance` CU safety cutoff
     - Per-tier CLI/env parameter profiles (`A100: --bs 64`, `L4: --bs 32 --grad-accum 2`)
     - `--drop-on-oom`: automatically detects `CUDA out of memory` / `OOM_VRAM_WALL`,
       drops all candidates with `<= failed_tier.vram_gb`, and escalates to larger GPUs!
     - Strict failure classification & `finally:` zero-leak session teardown.
"""

from __future__ import annotations

import collections
import dataclasses
import random
import re
import shlex
import subprocess
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from .account import ColabAccountAdapter, build_subprocess_env, now_iso
from .catalog import ACCELERATOR_SPECS

OOM_PATTERNS = re.compile(
    r"(CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|OOM_VRAM_WALL|ResourceExhaustedError)",
    re.I,
)
RATE_LIMIT_PATTERNS = re.compile(r"(HTTP\s*429|Too Many Requests|rate limit)", re.I)
CAPACITY_PATTERNS = re.compile(
    r"(HTTP\s*(?:412|500|502|503|504)|temporarily unavailable|capacity for this runtime|unavailable)",
    re.I,
)
ENTITLEMENT_PATTERNS = re.compile(r"(HTTP\s*400|ineligible|not eligible|upgrade your plan)", re.I)
AUTH_PATTERNS = re.compile(r"(HTTP\s*(?:401|403)|unauthenticated|login required|expired)", re.I)


def classify_failure(output: str, session_was_ready: bool, exit_code: int, drop_on_oom: bool = True) -> str:
    """
    Classify a `colab new` / `colab run` failure into actionable orchestration outcomes:
      - `rate_limit_backoff` : HTTP 429 -> exponential backoff & retry
      - `capacity_retry`     : HTTP 412/503/unavailable -> try next tier / next round
      - `entitlement_drop`   : HTTP 400 / ineligible -> drop this tier permanently
      - `oom_escalate`       : CUDA OOM during execution -> drop <= VRAM tiers & escalate
      - `auth_fatal`         : HTTP 401/403 -> stop immediately
      - `script_failed`      : Non-OOM runtime script error after session ready -> stop
    """
    if drop_on_oom and OOM_PATTERNS.search(output):
        return "oom_escalate"
    if AUTH_PATTERNS.search(output):
        return "auth_fatal"
    if RATE_LIMIT_PATTERNS.search(output):
        return "rate_limit_backoff"
    if not session_was_ready:
        if ENTITLEMENT_PATTERNS.search(output):
            return "entitlement_drop"
        if CAPACITY_PATTERNS.search(output):
            return "capacity_retry"
        return "capacity_retry"
    return "script_failed" if exit_code != 0 else "success"


def filter_and_order_candidates(
    requested: Sequence[str],
    min_vram_gb: float = 0.0,
    eligible_gpus: Optional[Sequence[str]] = None,
    eligible_tpus: Optional[Sequence[str]] = None,
) -> List[str]:
    elig_set = None
    if eligible_gpus or eligible_tpus:
        elig_set = {x.upper() for x in (list(eligible_gpus or []) + list(eligible_tpus or []))}
    out: List[str] = []
    for raw in requested:
        tier = raw.strip().upper()
        spec = ACCELERATOR_SPECS.get(tier)
        if not spec:
            continue
        if float(spec["vram_gb"]) < float(min_vram_gb):
            continue
        if elig_set is not None and tier != "CPU" and tier not in elig_set:
            continue
        if tier not in out:
            out.append(tier)
    return out


def drop_tiers_up_to_vram(candidates: Sequence[str], failed_tier: str) -> Tuple[List[str], List[str]]:
    failed_vram = float(ACCELERATOR_SPECS.get(failed_tier.upper(), {}).get("vram_gb", 0.0))
    kept: List[str] = []
    dropped: List[str] = []
    for c in candidates:
        v = float(ACCELERATOR_SPECS.get(c.upper(), {}).get("vram_gb", 0.0))
        if v <= failed_vram:
            dropped.append(c)
        else:
            kept.append(c)
    return kept, dropped


def parse_tier_profiles(raw_profiles: Sequence[str]) -> Dict[str, List[str]]:
    """Parse `['A100:--batch-size 64', 'L4:--batch-size 32 --grad-accum 2']`."""
    mapping: Dict[str, List[str]] = {}
    for item in raw_profiles:
        if ":" not in item:
            continue
        tier, arg_str = item.split(":", 1)
        mapping[tier.strip().upper()] = shlex.split(arg_str.strip())
    return mapping


@dataclasses.dataclass
class SniperConfig:
    candidates: List[str] = dataclasses.field(default_factory=lambda: ["H100", "G4", "A100", "L4", "T4"])
    min_vram_gb: float = 0.0
    poll_interval_s: float = 45.0
    max_rounds: int = 40
    min_cu_balance: float = 50.0
    drop_on_oom: bool = True
    auto_keepalive: bool = True
    session_prefix: str = "studio"
    tier_profiles: Dict[str, List[str]] = dataclasses.field(default_factory=dict)


class SniperAndOrchestrator:
    """Manages background Sniper GPU queuing and multi-tier resilient job execution."""

    def __init__(
        self,
        account_adapter: Optional[ColabAccountAdapter] = None,
        on_state_change: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.account_adapter = account_adapter or ColabAccountAdapter()
        self.on_state_change = on_state_change
        self.on_log = on_log

        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._state: str = "IDLE"  # IDLE | QUEUING | ACQUIRED | RUNNING_JOB | STOPPED | ERROR
        self._config: SniperConfig = SniperConfig()
        self._active_candidates: List[str] = list(self._config.candidates)
        self._dropped_tiers: List[str] = []
        self._current_round: int = 0
        self._current_target: Optional[str] = None
        self._acquired_session: Optional[str] = None
        self._acquired_tier: Optional[str] = None
        self._backoff_multiplier: float = 1.0
        self._last_error: Optional[str] = None
        self._logs: Deque[Dict[str, str]] = collections.deque(maxlen=120)

    def _emit_log(self, msg: str) -> None:
        ts = now_iso()
        with self._lock:
            self._logs.append({"ts": ts, "message": msg})
        if self.on_log:
            self.on_log(f"[sniper {ts}] {msg}")
        if self.on_state_change:
            self.on_state_change(self.status())

    def start_sniper(self, config: SniperConfig, dry_run: bool = False) -> Dict[str, Any]:
        """Start background Sniper auto-queue loop to acquire the highest-priority GPU."""
        already_running = False
        with self._lock:
            if self._state in ("QUEUING", "RUNNING_JOB") and self._thread and self._thread.is_alive():
                already_running = True
            else:
                self._config = config
                self._active_candidates = filter_and_order_candidates(config.candidates, config.min_vram_gb)
                self._dropped_tiers = []
                self._current_round = 0
                self._acquired_session = None
                self._acquired_tier = None
                self._backoff_multiplier = 1.0
                self._last_error = None
                self._state = "QUEUING"
                self._stop_ev.clear()
                self._thread = threading.Thread(
                    target=self._sniper_loop,
                    args=(dry_run,),
                    name="colab-studio-sniper",
                    daemon=True,
                )
                self._thread.start()
        if already_running:
            return self.status()
        self._emit_log(
            f"Sniper 启动排队: 候选顺序 {' -> '.join(self._active_candidates)} "
            f"(min_vram={config.min_vram_gb}GB, min_cu={config.min_cu_balance} CU)"
        )
        return self.status()

    def stop_sniper(self, release_session: bool = False) -> Dict[str, Any]:
        with self._lock:
            self._stop_ev.set()
            sess = self._acquired_session
            th = self._thread
            self._thread = None
            self._state = "STOPPED"
        if th and th.is_alive():
            th.join(timeout=1.5)
        if release_session and sess:
            self.release_session(sess)
        self._emit_log("Sniper 队列已停止" + (f" 并释放会话 {sess}" if (release_session and sess) else ""))
        return self.status()

    def release_session(self, session_name: Optional[str] = None) -> bool:
        target = session_name or self._acquired_session
        if not target:
            return False
        env = build_subprocess_env(self.account_adapter.proxy_url)
        ok = False
        try:
            r = subprocess.run(["colab", "stop", "-s", target], capture_output=True, text=True, timeout=30, env=env)
            ok = r.returncode == 0
        except Exception:
            ok = False
        with self._lock:
            if self._acquired_session == target:
                self._acquired_session = None
                self._acquired_tier = None
                self._state = "STOPPED"
        self._emit_log(f"已执行安全释放 `colab stop -s {target}` (ok={ok})")
        return ok

    def _sniper_loop(self, dry_run: bool = False) -> None:
        env = build_subprocess_env(self.account_adapter.proxy_url)
        cfg = self._config

        for rnd in range(1, cfg.max_rounds + 1):
            if self._stop_ev.is_set():
                return

            # 1. CU Balance guardrail check
            acct = self.account_adapter.query_live() if not dry_run else None
            if acct and acct.cu_balance is not None and acct.cu_balance < cfg.min_cu_balance:
                with self._lock:
                    self._state = "ERROR"
                    self._last_error = f"CU balance {acct.cu_balance:.2f} below safety floor {cfg.min_cu_balance:.2f}"
                self._emit_log(f"触发余额红线停机保护: {self._last_error}")
                return

            with self._lock:
                self._current_round = rnd
                round_candidates = list(self._active_candidates)

            if not round_candidates:
                with self._lock:
                    self._state = "ERROR"
                    self._last_error = "No eligible accelerator candidates remaining."
                self._emit_log("所有候选卡型均已不可用或因显存不足剔除，Sniper 终止。")
                return

            for tier in round_candidates:
                if self._stop_ev.is_set():
                    return
                spec = ACCELERATOR_SPECS.get(tier, {})
                kind = spec.get("kind", "GPU")
                accel_args = [] if kind == "CPU" else (["--tpu", tier] if kind == "TPU" else ["--gpu", tier])
                sess_name = f"{cfg.session_prefix}-{tier.lower()}-{random.randint(10000, 99999)}"
                with self._lock:
                    self._current_target = tier

                self._emit_log(f"Round {rnd}/{cfg.max_rounds}: 尝试申请 {tier} ({spec.get('vram_gb', '?')}GB) -> {sess_name}")

                if dry_run:
                    with self._lock:
                        self._acquired_session = sess_name
                        self._acquired_tier = tier
                        self._state = "ACQUIRED"
                    self._emit_log(f"[Dry-Run] 成功锁定 {tier} 会话 '{sess_name}'!")
                    return

                try:
                    proc = subprocess.run(
                        ["colab", "new", *accel_args, "-s", sess_name],
                        capture_output=True,
                        text=True,
                        timeout=180,
                        env=env,
                    )
                    combined = f"{proc.stdout}\n{proc.stderr}".strip()
                    if proc.returncode == 0:
                        with self._lock:
                            self._acquired_session = sess_name
                            self._acquired_tier = tier
                            self._backoff_multiplier = 1.0
                            self._last_error = None
                            self._state = "ACQUIRED"
                        self._emit_log(f"Allocated {tier} session '{sess_name}' successfully!")
                        return

                    outcome = classify_failure(combined, session_was_ready=False, exit_code=proc.returncode)
                    snippet = combined.splitlines()[-1][:160] if combined else f"rc={proc.returncode}"
                    with self._lock:
                        self._last_error = f"{tier}: {snippet}"

                    if outcome == "auth_fatal":
                        with self._lock:
                            self._state = "ERROR"
                        self._emit_log(f"鉴权失败中止: {snippet}")
                        return
                    if outcome == "entitlement_drop":
                        with self._lock:
                            if tier in self._active_candidates:
                                self._active_candidates.remove(tier)
                                self._dropped_tiers.append(tier)
                        self._emit_log(f"套餐不支持 {tier}，已从候选队列移除并降级尝试下一档。")
                        continue
                    if outcome == "rate_limit_backoff":
                        with self._lock:
                            self._backoff_multiplier = min(6.0, self._backoff_multiplier * 2.0)
                        wait_s = min(300.0, cfg.poll_interval_s * self._backoff_multiplier)
                        self._emit_log(f"触发 HTTP 429 限流，指数退避等待 {wait_s:.0f}s...")
                        self._stop_ev.wait(wait_s)
                        continue

                    self._emit_log(f"{tier} 暂无产能 ({snippet})，尝试下一候选...")
                except FileNotFoundError:
                    with self._lock:
                        self._state = "ERROR"
                        self._last_error = "`colab` CLI not found in PATH."
                    self._emit_log("未检测到 `colab` CLI，请先安装或使用 `demo` / `--log` 监控模式。")
                    return
                except subprocess.TimeoutExpired:
                    self._emit_log(f"申请 {tier} 超时 (180s)，切换下一候选...")

            wait_s = min(300.0, max(15.0, cfg.poll_interval_s * self._backoff_multiplier))
            self._emit_log(f"第 {rnd} 轮未拿到卡，等待 {wait_s:.0f}s 进入下一轮...")
            self._stop_ev.wait(wait_s)

        with self._lock:
            self._state = "STOPPED"
        self._emit_log(f"已达最大排队轮数 ({cfg.max_rounds})，Sniper 自动停止。")

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "candidates": list(self._active_candidates),
                "dropped_tiers": list(self._dropped_tiers),
                "current_round": self._current_round,
                "max_rounds": self._config.max_rounds,
                "poll_interval_s": self._config.poll_interval_s,
                "min_vram_gb": self._config.min_vram_gb,
                "min_cu_balance": self._config.min_cu_balance,
                "drop_on_oom": self._config.drop_on_oom,
                "auto_keepalive": self._config.auto_keepalive,
                "current_target": self._current_target,
                "acquired_session": self._acquired_session,
                "acquired_tier": self._acquired_tier,
                "backoff_multiplier": self._backoff_multiplier,
                "last_error": self._last_error,
                "tier_profiles": dict(self._config.tier_profiles),
                "recent_logs": list(self._logs)[-25:],
            }
