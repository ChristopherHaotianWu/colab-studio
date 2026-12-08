"""
Sniper Multi-Strategy Auto-Queue & Multi-Tier Resilient Colab Job Orchestrator.

Strategies (`SNIPER_STRATEGIES`):
  1. `conservative` (default):
     - Checks active sessions first and adopts an existing eligible session to prevent
       duplicate billing sessions (safely ignores `[colab] Error: No active sessions found`
       and never mis-adopts unknown/CPU sessions as GPU candidates).
     - Single-lane prioritized polling (`H100 -> G4 -> A100 -> L4 -> T4`), ±25% jitter,
       per-tier consecutive-failure cooldown, and HTTP 429 exponential backoff.
  2. `time_aware`:
     - Reads local `allocation_history.jsonl` and computes current-hour availability
       in `timezone` (default `America/New_York`, full DST support).
     - Golden window (>= min_samples, high success rate): active 30–45s probing.
     - Cold / 429 window: gentle 3–8 min probing so quota & rounds aren't burned.
     - Insufficient samples: safely falls back to conservative default interval.
     - Supports `max_rounds=0` for overnight persistent waiting.
  3. `strict_target`:
     - Only accepts requested target tiers; immediately verifies actual allocated GPU/VRAM
       after `colab new` (fail-closed if unverified) and releases any silently downgraded
       or unverified GPU via `colab stop` (recording `downgraded_rejected`).
     - Supports optional `idle_auto_stop_min` hook to auto-release idle sessions and save CU.
  4. `hedged_burst`:
     - Hard-capped in code at `MAX_HEDGED_CONCURRENCY = 2` (cannot be bypassed by CLI/HTTP/MCP).
     - Concurrently probes Top-2 candidates with atomic winner arbitration: regardless of
       double-wins, late-arriving responses, or `stop_sniper()` / restart, every non-winning
       new session is reliably stopped via `colab stop` (`hedged_released` or `cancelled`).
     - Circuit breaker: any HTTP 429 (concurrent or serial tail) immediately and persistently
       downgrades the run to `conservative` with exponential backoff and logs the downgrade.

Strict single-account compliance: no multi-account rotation or browser fingerprint spoofing.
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
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from .account import ColabAccountAdapter, build_subprocess_env, now_iso
from .catalog import ACCELERATOR_SPECS
from .ledger import (
    DEFAULT_ANALYTICS_TZ,
    DEFAULT_MIN_SAMPLES,
    analyze_allocation_history,
    record_allocation_event,
    resolve_timezone,
)

SNIPER_STRATEGIES = ("conservative", "time_aware", "strict_target", "hedged_burst")
MAX_HEDGED_CONCURRENCY = 2

OOM_PATTERNS = re.compile(
    r"(CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|OOM_VRAM_WALL|ResourceExhaustedError)",
    re.I,
)
RATE_LIMIT_PATTERNS = re.compile(r"(HTTP\s*429|Too Many Requests|rate[\s_-]*limit)", re.I)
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


def infer_tier_from_gpu_name(model_name: Optional[str]) -> Optional[str]:
    if not model_name:
        return None
    up = str(model_name).strip().upper()
    if not up:
        return None
    if "H100" in up:
        return "H100"
    if "RTX PRO 6000" in up or "BLACKWELL" in up or re.search(r"\bG4\b", up):
        return "G4"
    if "A100" in up:
        return "A100"
    if re.search(r"\bL4\b", up):
        return "L4"
    if re.search(r"\bT4\b", up):
        return "T4"
    if "V6E" in up:
        return "V6E1"
    if "V5E" in up:
        return "V5E1"
    return None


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


def validate_strategy(strategy: Optional[str]) -> str:
    s = (strategy or "conservative").strip().lower()
    if s not in SNIPER_STRATEGIES:
        raise ValueError(f"Invalid sniper strategy {strategy!r}; expected one of {SNIPER_STRATEGIES}")
    return s


@dataclasses.dataclass
class SniperConfig:
    candidates: List[str] = dataclasses.field(default_factory=lambda: ["H100", "G4", "A100", "L4", "T4"])
    min_vram_gb: float = 0.0
    poll_interval_s: float = 45.0
    max_rounds: int = 40  # 0 means infinite until acquired or stopped
    min_cu_balance: float = 50.0
    drop_on_oom: bool = True
    auto_keepalive: bool = True
    session_prefix: str = "studio"
    tier_profiles: Dict[str, List[str]] = dataclasses.field(default_factory=dict)
    strategy: str = "conservative"
    timezone: str = DEFAULT_ANALYTICS_TZ
    min_samples: int = DEFAULT_MIN_SAMPLES
    jitter_ratio: float = 0.25
    cooldown_fail_threshold: int = 3
    cooldown_rounds: int = 2
    hedged_concurrency: int = MAX_HEDGED_CONCURRENCY
    idle_auto_stop_min: Optional[float] = None
    adopt_existing_session: bool = True
    ledger_path: Optional[Path] = None

    def __post_init__(self) -> None:
        self.strategy = validate_strategy(self.strategy)
        resolve_timezone(self.timezone)
        if self.max_rounds < 0:
            raise ValueError("max_rounds must be >= 0 (0 = infinite)")
        if self.min_vram_gb < 0:
            raise ValueError("min_vram_gb must be >= 0")
        if self.poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be > 0")
        if self.min_cu_balance < 0:
            raise ValueError("min_cu_balance must be >= 0")
        # Hard-lock concurrency <= MAX_HEDGED_CONCURRENCY (2) so nothing can bypass it
        self.hedged_concurrency = max(1, min(MAX_HEDGED_CONCURRENCY, int(self.hedged_concurrency)))
        self.min_samples = max(1, int(self.min_samples))
        self.jitter_ratio = max(0.0, min(0.5, float(self.jitter_ratio)))
        self.cooldown_fail_threshold = max(1, int(self.cooldown_fail_threshold))
        self.cooldown_rounds = max(0, int(self.cooldown_rounds))
        if self.idle_auto_stop_min is not None and float(self.idle_auto_stop_min) <= 0:
            self.idle_auto_stop_min = None


class SniperAndOrchestrator:
    """Manages background multi-strategy Sniper GPU queuing and resilient job orchestration."""

    def __init__(
        self,
        account_adapter: Optional[ColabAccountAdapter] = None,
        on_state_change: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_acquired: Optional[Callable[[str, str, bool], None]] = None,
        is_session_busy_fn: Optional[Callable[[], bool]] = None,
        ledger_path: Optional[Path] = None,
    ) -> None:
        self.account_adapter = account_adapter or ColabAccountAdapter()
        self.on_state_change = on_state_change
        self.on_log = on_log
        self.on_acquired = on_acquired
        self.is_session_busy_fn = is_session_busy_fn
        self.ledger_path = ledger_path

        self._lock = threading.Lock()
        self._tls = threading.local()
        self._stop_ev = threading.Event()
        self._run_gen: int = 0
        self._dry_run: bool = False
        self._thread: Optional[threading.Thread] = None
        self._idle_watch_ev = threading.Event()
        self._idle_watch_thread: Optional[threading.Thread] = None
        self._inflight_workers: List[threading.Thread] = []

        self._state: str = "IDLE"  # IDLE | QUEUING | ACQUIRED | RUNNING_JOB | STOPPED | ERROR
        self._config: SniperConfig = SniperConfig()
        self._effective_strategy: str = "conservative"
        self._strategy_downgraded_from: Optional[str] = None
        self._strategy_downgrade_reason: Optional[str] = None
        self._active_candidates: List[str] = list(self._config.candidates)
        self._dropped_tiers: List[str] = []
        self._tier_failures: Dict[str, int] = {}
        self._tier_cooldown_until_round: Dict[str, int] = {}
        self._current_round: int = 0
        self._current_target: Optional[str] = None
        self._acquired_session: Optional[str] = None
        self._acquired_tier: Optional[str] = None
        self._acquired_vram_gb: Optional[float] = None
        self._backoff_multiplier: float = 1.0
        self._last_error: Optional[str] = None
        self._last_time_regime: Optional[str] = None
        self._last_poll_interval_s: float = 45.0
        self._logs: Deque[Dict[str, str]] = collections.deque(maxlen=120)

    def _is_run_stale_locked(self, run_ev: threading.Event, run_gen: int) -> bool:
        return run_ev.is_set() or self._run_gen != run_gen

    def _is_run_stale(self, run_ev: threading.Event, run_gen: int) -> bool:
        if run_ev.is_set():
            return True
        with self._lock:
            return self._run_gen != run_gen

    def _effective_ledger_path(self, cfg: Optional[SniperConfig] = None) -> Optional[Path]:
        c = cfg or self._config
        return c.ledger_path or self.ledger_path

    def _emit_log(self, msg: str) -> None:
        """Append log under lock, then invoke external callbacks strictly outside `_lock`."""
        ts = now_iso()
        with self._lock:
            self._logs.append({"ts": ts, "message": msg})
        if self.on_log:
            try:
                self.on_log(f"[sniper {ts}] {msg}")
            except Exception:
                pass
        if self.on_state_change:
            try:
                self.on_state_change(self.status())
            except Exception:
                pass

    def _record_ledger_safe(
        self,
        *,
        requested_tier: str,
        outcome: str,
        strategy: str,
        allocated_tier: Optional[str] = None,
        allocated_vram_gb: Optional[float] = None,
        duration_sec: Optional[float] = None,
        round_num: Optional[int] = None,
        session_id: Optional[str] = None,
        note: str = "",
        dry_run: bool = False,
        cfg: Optional[SniperConfig] = None,
    ) -> None:
        if dry_run:
            return
        try:
            record_allocation_event(
                requested_tier=requested_tier,
                outcome=outcome,
                source="sniper",
                strategy=strategy,
                allocated_tier=allocated_tier,
                allocated_vram_gb=allocated_vram_gb,
                duration_sec=duration_sec,
                round_num=round_num,
                session_id=session_id,
                note=note,
                ledger_path=self._effective_ledger_path(cfg),
            )
        except Exception:
            pass

    def _jittered_wait(self, base_s: float, jitter_ratio: float) -> float:
        base = max(0.05, float(base_s))
        if jitter_ratio <= 0:
            return base
        factor = random.uniform(1.0 - jitter_ratio, 1.0 + jitter_ratio)
        return max(0.05, round(base * factor, 3))

    def _run_subprocess(
        self,
        argv: Sequence[str],
        *,
        timeout: float,
        env: Dict[str, str],
        input_text: Optional[str] = None,
    ) -> subprocess.CompletedProcess:  # type: ignore[type-arg]
        return subprocess.run(
            list(argv),
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )

    def _stop_session_cli(self, session_name: str, env: Dict[str, str]) -> bool:
        try:
            r = self._run_subprocess(["colab", "stop", "-s", session_name], timeout=30, env=env)
            return r.returncode == 0
        except Exception:
            return False

    def _probe_nvidia_smi_once(
        self,
        session_name: str,
        env: Dict[str, str],
    ) -> Tuple[Optional[str], Optional[float]]:
        probe_py = (
            "import subprocess; "
            "r = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'],"
            "capture_output=True,text=True,timeout=8); "
            "print(r.stdout.strip())"
        )
        r = self._run_subprocess(
            ["colab", "exec", "-s", session_name, "--timeout", "20"],
            timeout=25,
            env=env,
            input_text=probe_py + "\n",
        )
        if r.returncode == 0 and (r.stdout or "").strip():
            for ln in reversed((r.stdout or "").strip().splitlines()):
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 2:
                    tier_guess = infer_tier_from_gpu_name(parts[0])
                    try:
                        vram_gb: Optional[float] = round(float(parts[1]) / 1024.0, 2)
                    except ValueError:
                        vram_gb = float(ACCELERATOR_SPECS.get(tier_guess or "", {}).get("vram_gb", 0.0)) or None
                    if tier_guess or vram_gb is not None:
                        return tier_guess, vram_gb
        return None, None

    def _verify_allocated_hardware(
        self,
        session_name: str,
        requested_tier: str,
        alloc_output: str,
        env: Dict[str, str],
        run_ev: Optional[threading.Event] = None,
    ) -> Tuple[Optional[str], Optional[float]]:
        """
        Verify actual allocated GPU tier & VRAM for `strict_target` mode (fail-closed!).
        1. Probes `nvidia-smi` via `colab exec` (with 1 interruptible retry after 1.5s on failure).
        2. Falls back to sanitized `colab sessions` listing (session name stripped).
        3. Falls back to `colab new` output AFTER stripping `session_name` so names like
           `studio-h100-12345` never spoof real hardware.
        4. Never blindly trusts `requested_tier`: returns `(None, None)` if unverified so
           `strict_target` rejects and releases the session safely.
        """
        _ = requested_tier
        ev = run_ev or self._stop_ev

        # 1. Probe nvidia-smi via `colab exec` (retry once after 1.5s if kernel is warming up)
        for attempt in range(2):
            if ev.is_set():
                return None, None
            try:
                tier_guess, vram_gb = self._probe_nvidia_smi_once(session_name, env)
                if tier_guess or vram_gb is not None:
                    return tier_guess, vram_gb
            except Exception:
                pass
            if attempt == 0 and ev.wait(1.5):
                return None, None

        if ev.is_set():
            return None, None

        # 2. Fallback: inspect sanitized `colab sessions` listing
        try:
            acct = self.account_adapter.query_live(timeout_s=10.0)
            for s in acct.sessions:
                if s.get("name") == session_name and s.get("accelerator"):
                    t = str(s["accelerator"]).upper()
                    v = float(ACCELERATOR_SPECS.get(t, {}).get("vram_gb", 0.0)) or None
                    return t, v
        except Exception:
            pass

        # 3. Fallback: inspect `colab new` stdout/stderr AFTER stripping session_name
        cleaned_out = alloc_output or ""
        if session_name:
            cleaned_out = re.sub(re.escape(session_name), "", cleaned_out, flags=re.I)
        tier_from_out = infer_tier_from_gpu_name(cleaned_out)
        if tier_from_out:
            return tier_from_out, float(ACCELERATOR_SPECS.get(tier_from_out, {}).get("vram_gb", 0.0)) or None

        # Fail-closed: cannot prove allocated GPU meets strict_target
        return None, None

    def _is_hardware_acceptable_strict(
        self,
        actual_tier: Optional[str],
        actual_vram_gb: Optional[float],
        allowed_targets: Sequence[str],
        min_vram_gb: float,
    ) -> bool:
        if not actual_tier:
            return False
        allowed_set = {t.upper() for t in allowed_targets}
        t_up = actual_tier.upper()
        if t_up not in allowed_set:
            return False
        if min_vram_gb > 0:
            nominal_vram = float(ACCELERATOR_SPECS.get(t_up, {}).get("vram_gb", 0.0))
            if nominal_vram < min_vram_gb:
                return False
            # Also enforce measured VRAM floor (with 15% OS/driver overhead tolerance)
            if actual_vram_gb is not None and float(actual_vram_gb) < float(min_vram_gb) * 0.85:
                return False
        return True

    def _start_idle_auto_stop_watcher(
        self,
        session_name: str,
        idle_minutes: float,
        run_ev: threading.Event,
        run_gen: int,
    ) -> None:
        self._stop_idle_watcher()
        watch_ev = threading.Event()
        self._idle_watch_ev = watch_ev

        def _watch() -> None:
            idle_limit_s = max(0.05, float(idle_minutes) * 60.0)
            check_step_s = min(15.0, max(0.05, idle_limit_s / 4.0))
            last_busy = time.monotonic()
            while not watch_ev.is_set() and not self._is_run_stale(run_ev, run_gen):
                busy = False
                if self.is_session_busy_fn:
                    try:
                        busy = bool(self.is_session_busy_fn())
                    except Exception:
                        busy = False
                if busy:
                    last_busy = time.monotonic()
                elif (time.monotonic() - last_busy) >= idle_limit_s:
                    with self._lock:
                        cur_sess = self._acquired_session
                        cur_state = self._state
                        stale = self._is_run_stale_locked(run_ev, run_gen)
                    if not stale and cur_state == "ACQUIRED" and cur_sess == session_name:
                        self._emit_log(
                            f"空闲超过 {idle_minutes:.1f} 分钟，触发自动关机保护释放会话 {session_name}"
                        )
                        self.release_session(session_name)
                    return
                watch_ev.wait(check_step_s)

        th = threading.Thread(target=_watch, name="colab-studio-idle-autostop", daemon=True)
        self._idle_watch_thread = th
        th.start()

    def _stop_idle_watcher(self) -> None:
        self._idle_watch_ev.set()
        th = self._idle_watch_thread
        self._idle_watch_thread = None
        if th and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)

    def _notify_acquired(
        self,
        session_name: str,
        tier: str,
        auto_keepalive: bool,
        idle_auto_stop_min: Optional[float],
        run_ev: threading.Event,
        run_gen: int,
        dry_run: bool = False,
    ) -> None:
        """Re-check ownership under lock (prevent TOCTOU), then invoke callbacks strictly outside `_lock`."""
        with self._lock:
            if (
                self._is_run_stale_locked(run_ev, run_gen)
                or self._acquired_session != session_name
                or self._state != "ACQUIRED"
            ):
                return
        if self.on_acquired:
            try:
                self.on_acquired(session_name, tier, auto_keepalive)
            except Exception:
                pass
        if not dry_run and idle_auto_stop_min and idle_auto_stop_min > 0:
            self._start_idle_auto_stop_watcher(session_name, idle_auto_stop_min, run_ev, run_gen)

    def _compute_round_wait_s(
        self,
        cfg: SniperConfig,
        effective_strategy: str,
        round_candidates: Sequence[str],
        run_ev: Optional[threading.Event] = None,
        run_gen: Optional[int] = None,
    ) -> Tuple[float, Optional[str]]:
        base_wait = float(cfg.poll_interval_s)
        regime: Optional[str] = None

        if effective_strategy == "time_aware":
            try:
                tier_filter = round_candidates[0] if len(round_candidates) == 1 else None
                rep = analyze_allocation_history(
                    ledger_path=self._effective_ledger_path(cfg),
                    timezone_name=cfg.timezone,
                    tier=tier_filter,
                    min_samples=cfg.min_samples,
                )
                adv = rep.get("current_hour_advice") or {}
                regime = adv.get("regime")
                rec_s = adv.get("recommended_poll_interval_s")
                if rec_s is not None:
                    base_wait = float(rec_s)
            except Exception:
                regime = "insufficient_data"

        with self._lock:
            mult = self._backoff_multiplier
        cap = 480.0 if (effective_strategy == "time_aware" and regime in ("cold", "rate_limited")) else 300.0
        scaled = min(cap, max(0.05, base_wait * mult))
        wait_s = self._jittered_wait(scaled, cfg.jitter_ratio)
        with self._lock:
            if run_ev is None or run_gen is None or not self._is_run_stale_locked(run_ev, run_gen):
                self._last_time_regime = regime
                self._last_poll_interval_s = wait_s
        return wait_s, regime

    def _downgrade_hedged_on_429(
        self,
        detail: str,
        run_ev: threading.Event,
        run_gen: int,
    ) -> None:
        changed = False
        with self._lock:
            if self._is_run_stale_locked(run_ev, run_gen):
                return
            if self._effective_strategy == "hedged_burst":
                self._effective_strategy = "conservative"
                self._strategy_downgraded_from = "hedged_burst"
                self._strategy_downgrade_reason = f"HTTP 429 rate limit ({detail[:100]})"
                changed = True
            self._backoff_multiplier = min(6.0, self._backoff_multiplier * 2.0)
        if changed:
            self._emit_log(
                f"触发 HTTP 429 熔断：hedged_burst 已持久降级为 conservative 并指数退避 ({detail[:100]})"
            )

    def _prune_inflight_workers(self) -> None:
        with self._lock:
            self._inflight_workers = [t for t in self._inflight_workers if t.is_alive()]

    def _thread_bootstrap(self, dry_run: bool, run_ev: threading.Event, run_gen: int) -> None:
        self._tls.run_ev = run_ev
        self._tls.run_gen = run_gen
        self._sniper_loop(dry_run)

    def start_sniper(self, config: SniperConfig, dry_run: bool = False) -> Dict[str, Any]:
        """Start background Sniper auto-queue loop with a fresh per-run Event & generation."""
        already_running = False
        with self._lock:
            if self._state in ("QUEUING", "RUNNING_JOB") and self._thread and self._thread.is_alive():
                already_running = True
            else:
                self._config = config
                self._dry_run = bool(dry_run)
                self._effective_strategy = config.strategy
                self._strategy_downgraded_from = None
                self._strategy_downgrade_reason = None
                self._active_candidates = filter_and_order_candidates(config.candidates, config.min_vram_gb)
                self._dropped_tiers = []
                self._tier_failures = {}
                self._tier_cooldown_until_round = {}
                self._current_round = 0
                self._current_target = None
                self._acquired_session = None
                self._acquired_tier = None
                self._acquired_vram_gb = None
                self._backoff_multiplier = 1.0
                self._last_error = None
                self._last_time_regime = None
                self._last_poll_interval_s = float(config.poll_interval_s)
                self._state = "QUEUING"
                # Always mint a brand-new Event (NEVER `.clear()` an old run's Event!)
                run_ev = threading.Event()
                self._stop_ev = run_ev
                self._run_gen += 1
                run_gen = self._run_gen
                self._thread = threading.Thread(
                    target=self._thread_bootstrap,
                    args=(dry_run, run_ev, run_gen),
                    name="colab-studio-sniper",
                    daemon=True,
                )
                self._thread.start()
        if already_running:
            return self.status()
        rounds_lbl = "∞" if config.max_rounds == 0 else str(config.max_rounds)
        self._emit_log(
            f"Sniper 启动排队 [{config.strategy}]: 候选顺序 {' -> '.join(self._active_candidates)} "
            f"(min_vram={config.min_vram_gb}GB, min_cu={config.min_cu_balance} CU, max_rounds={rounds_lbl})"
        )
        return self.status()

    def stop_sniper(self, release_session: bool = False) -> Dict[str, Any]:
        self._stop_idle_watcher()
        with self._lock:
            self._stop_ev.set()
            self._run_gen += 1
            sess = self._acquired_session
            th = self._thread
            self._thread = None
            workers = list(self._inflight_workers)
            self._state = "STOPPED"
        cur = threading.current_thread()
        if th and th.is_alive() and th is not cur:
            th.join(timeout=2.0)
        for w in workers:
            if w.is_alive() and w is not cur:
                w.join(timeout=2.0)
        self._prune_inflight_workers()
        if release_session and sess:
            self.release_session(sess)
        self._emit_log("Sniper 队列已停止" + (f" 并释放会话 {sess}" if (release_session and sess) else ""))
        return self.status()

    def release_session(self, session_name: Optional[str] = None) -> bool:
        with self._lock:
            target = session_name or self._acquired_session
        if not target:
            return False
        self._stop_idle_watcher()
        env = build_subprocess_env(self.account_adapter.proxy_url)
        ok = self._stop_session_cli(target, env)
        with self._lock:
            if self._acquired_session == target:
                self._acquired_session = None
                self._acquired_tier = None
                self._acquired_vram_gb = None
                self._state = "STOPPED"
        self._emit_log(f"已执行安全释放 `colab stop -s {target}` (ok={ok})")
        return ok

    def _try_adopt_existing_session(
        self,
        acct: Any,
        candidates: Sequence[str],
        cfg: SniperConfig,
        effective_strategy: str,
        rnd: int,
        dry_run: bool,
        run_ev: threading.Event,
        run_gen: int,
    ) -> bool:
        """Prevent duplicate sessions by adopting an already-active eligible session (never adopts unknown/CPU as GPU)."""
        if not cfg.adopt_existing_session or not acct or not getattr(acct, "sessions", None):
            return False
        cand_set = {c.upper() for c in candidates}
        for s in acct.sessions:
            sess_name = str(s.get("name") or "").strip()
            acc = str(s.get("accelerator") or "").strip().upper()
            if not sess_name:
                continue
            if not acc:
                # Never map an unknown/CPU session onto candidates[0]!
                if "CPU" not in cand_set or cfg.min_vram_gb > 0 or effective_strategy == "strict_target":
                    continue
                chosen_tier = "CPU"
            else:
                if acc not in cand_set:
                    continue
                chosen_tier = acc
            vram_gb = float(ACCELERATOR_SPECS.get(chosen_tier, {}).get("vram_gb", 0.0)) or None
            if cfg.min_vram_gb > 0 and (vram_gb is None or vram_gb < cfg.min_vram_gb):
                continue
            with self._lock:
                if self._is_run_stale_locked(run_ev, run_gen):
                    return False
                self._acquired_session = sess_name
                self._acquired_tier = chosen_tier
                self._acquired_vram_gb = vram_gb
                self._backoff_multiplier = 1.0
                self._last_error = None
                self._state = "ACQUIRED"
            self._record_ledger_safe(
                requested_tier=chosen_tier,
                allocated_tier=chosen_tier,
                allocated_vram_gb=vram_gb,
                outcome="success",
                strategy=effective_strategy,
                duration_sec=0.0,
                round_num=rnd,
                session_id=sess_name,
                note="adopted existing active session",
                dry_run=dry_run,
                cfg=cfg,
            )
            self._emit_log(f"检测到已有活跃会话 '{sess_name}' ({chosen_tier})，直接接管防重复开卡！")
            self._notify_acquired(sess_name, chosen_tier, cfg.auto_keepalive, cfg.idle_auto_stop_min, run_ev, run_gen, dry_run=dry_run)
            return True
        return False

    def _attempt_single_tier(
        self,
        tier: str,
        rnd: int,
        cfg: SniperConfig,
        effective_strategy: str,
        allowed_targets: Sequence[str],
        env: Dict[str, str],
        dry_run: bool,
        run_ev: threading.Event,
        run_gen: int,
    ) -> str:
        """
        Execute one single-lane allocation attempt.
        Returns one of: 'acquired', 'auth_fatal', 'rate_limit_backoff', 'entitlement_drop',
                        'downgraded_rejected', 'unavailable', 'stopped'.
        """
        if self._is_run_stale(run_ev, run_gen):
            return "stopped"
        spec = ACCELERATOR_SPECS.get(tier, {})
        kind = spec.get("kind", "GPU")
        accel_args = [] if kind == "CPU" else (["--tpu", tier] if kind == "TPU" else ["--gpu", tier])
        sess_name = f"{cfg.session_prefix}-{tier.lower()}-{random.randint(10000, 99999)}"
        rounds_lbl = "∞" if cfg.max_rounds == 0 else str(cfg.max_rounds)

        with self._lock:
            if self._is_run_stale_locked(run_ev, run_gen):
                return "stopped"
            self._current_target = tier

        self._emit_log(
            f"Round {rnd}/{rounds_lbl} [{effective_strategy}]: 尝试申请 {tier} ({spec.get('vram_gb', '?')}GB) -> {sess_name}"
        )

        if dry_run:
            vram_gb = float(spec.get("vram_gb", 0.0)) or None
            with self._lock:
                if self._is_run_stale_locked(run_ev, run_gen):
                    return "stopped"
                self._acquired_session = sess_name
                self._acquired_tier = tier
                self._acquired_vram_gb = vram_gb
                self._state = "ACQUIRED"
            self._emit_log(f"[Dry-Run] 成功锁定 {tier} 会话 '{sess_name}'!")
            self._notify_acquired(sess_name, tier, cfg.auto_keepalive, cfg.idle_auto_stop_min, run_ev, run_gen, dry_run=True)
            return "acquired"

        t0 = time.monotonic()
        try:
            proc = self._run_subprocess(
                ["colab", "new", *accel_args, "-s", sess_name],
                timeout=180,
                env=env,
            )
            dur = round(time.monotonic() - t0, 3)
            combined = f"{proc.stdout}\n{proc.stderr}".strip()

            if proc.returncode == 0:
                if self._is_run_stale(run_ev, run_gen):
                    self._stop_session_cli(sess_name, env)
                    self._record_ledger_safe(
                        requested_tier=tier,
                        allocated_tier=tier,
                        outcome="cancelled",
                        strategy=effective_strategy,
                        duration_sec=dur,
                        round_num=rnd,
                        session_id=sess_name,
                        note="stale/stopped run while allocation in flight; released",
                        dry_run=dry_run,
                        cfg=cfg,
                    )
                    return "stopped"

                actual_tier: Optional[str] = tier
                actual_vram: Optional[float] = float(spec.get("vram_gb", 0.0)) or None
                if effective_strategy == "strict_target":
                    actual_tier, actual_vram = self._verify_allocated_hardware(
                        sess_name, tier, combined, env, run_ev=run_ev
                    )
                    if self._is_run_stale(run_ev, run_gen):
                        self._stop_session_cli(sess_name, env)
                        self._record_ledger_safe(
                            requested_tier=tier,
                            allocated_tier=actual_tier,
                            allocated_vram_gb=actual_vram,
                            outcome="cancelled",
                            strategy=effective_strategy,
                            duration_sec=dur,
                            round_num=rnd,
                            session_id=sess_name,
                            note="stopped during strict_target verify; released",
                            dry_run=dry_run,
                            cfg=cfg,
                        )
                        return "stopped"
                    if not self._is_hardware_acceptable_strict(actual_tier, actual_vram, allowed_targets, cfg.min_vram_gb):
                        self._stop_session_cli(sess_name, env)
                        note = (
                            f"strict_target rejected unverified/downgraded GPU: requested={tier}, "
                            f"got={actual_tier or 'UNVERIFIED'} ({actual_vram}GB)"
                        )
                        with self._lock:
                            if not self._is_run_stale_locked(run_ev, run_gen):
                                self._last_error = note
                        self._record_ledger_safe(
                            requested_tier=tier,
                            allocated_tier=actual_tier,
                            allocated_vram_gb=actual_vram,
                            outcome="downgraded_rejected",
                            strategy=effective_strategy,
                            duration_sec=dur,
                            round_num=rnd,
                            session_id=sess_name,
                            note=note,
                            dry_run=dry_run,
                            cfg=cfg,
                        )
                        self._emit_log(
                            f"严选防降级拒收: 申请 {tier} 但实得 {actual_tier or 'UNVERIFIED'} ({actual_vram}GB)，已立即释放 '{sess_name}' 继续等待"
                        )
                        return "downgraded_rejected"

                final_tier = (actual_tier or tier).upper()
                stale_during_claim = False
                with self._lock:
                    if self._is_run_stale_locked(run_ev, run_gen):
                        stale_during_claim = True
                    else:
                        self._acquired_session = sess_name
                        self._acquired_tier = final_tier
                        self._acquired_vram_gb = actual_vram
                        self._backoff_multiplier = 1.0
                        self._last_error = None
                        self._tier_failures[tier] = 0
                        self._state = "ACQUIRED"
                if stale_during_claim:
                    self._stop_session_cli(sess_name, env)
                    self._record_ledger_safe(
                        requested_tier=tier,
                        allocated_tier=final_tier,
                        allocated_vram_gb=actual_vram,
                        outcome="cancelled",
                        strategy=effective_strategy,
                        duration_sec=dur,
                        round_num=rnd,
                        session_id=sess_name,
                        note="stale/stopped during claim; released",
                        dry_run=dry_run,
                        cfg=cfg,
                    )
                    return "stopped"
                self._record_ledger_safe(
                    requested_tier=tier,
                    allocated_tier=final_tier,
                    allocated_vram_gb=actual_vram,
                    outcome="success",
                    strategy=effective_strategy,
                    duration_sec=dur,
                    round_num=rnd,
                    session_id=sess_name,
                    note="allocated",
                    dry_run=dry_run,
                    cfg=cfg,
                )
                self._emit_log(f"Allocated {final_tier} session '{sess_name}' successfully!")
                self._notify_acquired(sess_name, final_tier, cfg.auto_keepalive, cfg.idle_auto_stop_min, run_ev, run_gen, dry_run=dry_run)
                return "acquired"

            if self._is_run_stale(run_ev, run_gen):
                return "stopped"

            outcome = classify_failure(combined, session_was_ready=False, exit_code=proc.returncode)
            snippet = combined.splitlines()[-1][:160] if combined else f"rc={proc.returncode}"
            with self._lock:
                if self._is_run_stale_locked(run_ev, run_gen):
                    return "stopped"
                self._last_error = f"{tier}: {snippet}"

            if outcome == "auth_fatal":
                self._record_ledger_safe(
                    requested_tier=tier,
                    outcome="error",
                    strategy=effective_strategy,
                    duration_sec=dur,
                    round_num=rnd,
                    session_id=sess_name,
                    note=f"auth_fatal: {snippet}",
                    dry_run=dry_run,
                    cfg=cfg,
                )
                with self._lock:
                    if not self._is_run_stale_locked(run_ev, run_gen):
                        self._state = "ERROR"
                self._emit_log(f"鉴权失败中止: {snippet}")
                return "auth_fatal"

            if outcome == "entitlement_drop":
                self._record_ledger_safe(
                    requested_tier=tier,
                    outcome="error",
                    strategy=effective_strategy,
                    duration_sec=dur,
                    round_num=rnd,
                    session_id=sess_name,
                    note=f"entitlement_drop: {snippet}",
                    dry_run=dry_run,
                    cfg=cfg,
                )
                with self._lock:
                    if not self._is_run_stale_locked(run_ev, run_gen) and tier in self._active_candidates:
                        self._active_candidates.remove(tier)
                        self._dropped_tiers.append(tier)
                self._emit_log(f"套餐不支持 {tier}，已从候选队列移除并降级尝试下一档。")
                return "entitlement_drop"

            if outcome == "rate_limit_backoff":
                self._record_ledger_safe(
                    requested_tier=tier,
                    outcome="rate_limited_429",
                    strategy=effective_strategy,
                    duration_sec=dur,
                    round_num=rnd,
                    session_id=sess_name,
                    note=snippet,
                    dry_run=dry_run,
                    cfg=cfg,
                )
                if effective_strategy == "hedged_burst":
                    # P1-3: Single-tier tail or single-candidate 429 must also trip the hedged_burst circuit breaker!
                    self._downgrade_hedged_on_429(snippet, run_ev, run_gen)
                else:
                    with self._lock:
                        if not self._is_run_stale_locked(run_ev, run_gen):
                            self._backoff_multiplier = min(6.0, self._backoff_multiplier * 2.0)
                    self._emit_log(f"触发 HTTP 429 限流 ({snippet})，本轮提前结束并指数退避...")
                # P2-2: Return immediately so outer loop executes a SINGLE backoff wait (no double wait)
                return "rate_limit_backoff"

            self._record_ledger_safe(
                requested_tier=tier,
                outcome="unavailable",
                strategy=effective_strategy,
                duration_sec=dur,
                round_num=rnd,
                session_id=sess_name,
                note=snippet,
                dry_run=dry_run,
                cfg=cfg,
            )
            self._note_tier_failure_cooldown(tier, rnd, cfg, run_ev, run_gen)
            self._emit_log(f"{tier} 暂无产能 ({snippet})，尝试下一候选...")
            return "unavailable"

        except FileNotFoundError:
            self._record_ledger_safe(
                requested_tier=tier,
                outcome="error",
                strategy=effective_strategy,
                duration_sec=round(time.monotonic() - t0, 3),
                round_num=rnd,
                session_id=sess_name,
                note="colab CLI not found",
                dry_run=dry_run,
                cfg=cfg,
            )
            with self._lock:
                if not self._is_run_stale_locked(run_ev, run_gen):
                    self._state = "ERROR"
                    self._last_error = "`colab` CLI not found in PATH."
            self._emit_log("未检测到 `colab` CLI，请先安装或使用 `demo` / `--log` 监控模式。")
            return "auth_fatal"
        except subprocess.TimeoutExpired:
            dur = round(time.monotonic() - t0, 3)
            # P2-2: Best-effort cleanup in case Colab finished creating the session right at timeout
            self._stop_session_cli(sess_name, env)
            self._record_ledger_safe(
                requested_tier=tier,
                outcome="unavailable",
                strategy=effective_strategy,
                duration_sec=dur,
                round_num=rnd,
                session_id=sess_name,
                note="allocation timeout (180s); best-effort stop sent",
                dry_run=dry_run,
                cfg=cfg,
            )
            self._note_tier_failure_cooldown(tier, rnd, cfg, run_ev, run_gen)
            self._emit_log(f"申请 {tier} 超时 (180s)，已发送释放保护并切换下一候选...")
            return "unavailable"

    def _note_tier_failure_cooldown(
        self,
        tier: str,
        rnd: int,
        cfg: SniperConfig,
        run_ev: threading.Event,
        run_gen: int,
    ) -> None:
        if cfg.cooldown_rounds <= 0:
            return
        with self._lock:
            if self._is_run_stale_locked(run_ev, run_gen):
                return
            fails = self._tier_failures.get(tier, 0) + 1
            self._tier_failures[tier] = fails
            if fails >= cfg.cooldown_fail_threshold and len(self._active_candidates) > 1:
                self._tier_cooldown_until_round[tier] = rnd + cfg.cooldown_rounds
                self._tier_failures[tier] = 0

    def _run_hedged_burst_round(
        self,
        batch_tiers: Sequence[str],
        rnd: int,
        cfg: SniperConfig,
        env: Dict[str, str],
        dry_run: bool,
        run_ev: threading.Event,
        run_gen: int,
    ) -> str:
        """
        Concurrently probe at most `MAX_HEDGED_CONCURRENCY` (2) candidates with atomic
        winner selection, guaranteed release of all non-winning/late/post-stop sessions,
        and immediate persistent downgrade to `conservative` on HTTP 429.
        """
        targets = list(batch_tiers[:MAX_HEDGED_CONCURRENCY])
        if not targets:
            return "unavailable"
        if dry_run:
            return self._attempt_single_tier(
                targets[0], rnd, cfg, "hedged_burst", targets, env, dry_run=True, run_ev=run_ev, run_gen=run_gen
            )

        rounds_lbl = "∞" if cfg.max_rounds == 0 else str(cfg.max_rounds)
        with self._lock:
            if self._is_run_stale_locked(run_ev, run_gen):
                return "stopped"
            self._current_target = "+".join(targets)
        self._emit_log(
            f"Round {rnd}/{rounds_lbl} [hedged_burst x{len(targets)}]: 并行探测 {' + '.join(targets)}"
        )

        round_lock = threading.Lock()
        round_done_ev = threading.Event()
        shared: Dict[str, Any] = {
            "winner_claimed": False,
            "winner_session": None,
            "winner_tier": None,
            "winner_vram": None,
            "auth_fatal": False,
            "rate_limited": False,
            "rate_limit_snippet": "",
            "remaining": len(targets),
        }

        def _worker(tier: str) -> None:
            spec = ACCELERATOR_SPECS.get(tier, {})
            kind = spec.get("kind", "GPU")
            accel_args = [] if kind == "CPU" else (["--tpu", tier] if kind == "TPU" else ["--gpu", tier])
            sess_name = f"{cfg.session_prefix}-{tier.lower()}-{random.randint(10000, 99999)}"
            t0 = time.monotonic()

            try:
                proc = self._run_subprocess(
                    ["colab", "new", *accel_args, "-s", sess_name],
                    timeout=180,
                    env=env,
                )
                dur = round(time.monotonic() - t0, 3)
                combined = f"{proc.stdout}\n{proc.stderr}".strip()

                if proc.returncode == 0:
                    vram_gb = float(spec.get("vram_gb", 0.0)) or None
                    won = False
                    stop_was_set = False
                    with round_lock:
                        stop_was_set = self._is_run_stale(run_ev, run_gen)
                        if not stop_was_set and not shared["winner_claimed"]:
                            shared["winner_claimed"] = True
                            shared["winner_session"] = sess_name
                            shared["winner_tier"] = tier
                            shared["winner_vram"] = vram_gb
                            won = True

                    if won:
                        with self._lock:
                            if self._is_run_stale_locked(run_ev, run_gen):
                                won = False
                                stop_was_set = True
                            else:
                                self._acquired_session = sess_name
                                self._acquired_tier = tier
                                self._acquired_vram_gb = vram_gb
                                self._backoff_multiplier = 1.0
                                self._last_error = None
                                self._state = "ACQUIRED"
                    if won:
                        self._record_ledger_safe(
                            requested_tier=tier,
                            allocated_tier=tier,
                            allocated_vram_gb=vram_gb,
                            outcome="success",
                            strategy="hedged_burst",
                            duration_sec=dur,
                            round_num=rnd,
                            session_id=sess_name,
                            note="hedged_burst winner",
                            dry_run=dry_run,
                            cfg=cfg,
                        )
                        self._emit_log(f"Allocated {tier} session '{sess_name}' successfully! (hedged_burst 胜出)")
                        self._notify_acquired(sess_name, tier, cfg.auto_keepalive, cfg.idle_auto_stop_min, run_ev, run_gen, dry_run=dry_run)
                        round_done_ev.set()
                    else:
                        # Non-winning branch (double-win, late arrival, OR user called stop_sniper()/restarted):
                        # MUST reliably stop this session so zero zombie billing cards remain!
                        stopped_ok = self._stop_session_cli(sess_name, env)
                        # P1-4: stop_sniper() / stale-run release -> `cancelled`; surplus winner -> `hedged_released`
                        release_outcome = "cancelled" if stop_was_set else "hedged_released"
                        reason_note = (
                            f"released post-stop/stale (stop_ok={stopped_ok})"
                            if stop_was_set
                            else f"released non-winner hedged session (stop_ok={stopped_ok})"
                        )
                        self._record_ledger_safe(
                            requested_tier=tier,
                            allocated_tier=tier,
                            allocated_vram_gb=vram_gb,
                            outcome=release_outcome,
                            strategy="hedged_burst",
                            duration_sec=dur,
                            round_num=rnd,
                            session_id=sess_name,
                            note=reason_note,
                            dry_run=dry_run,
                            cfg=cfg,
                        )
                        self._emit_log(
                            f"hedged_burst 释放冗余会话 '{sess_name}' ({tier}, {reason_note})"
                        )
                    return

                if self._is_run_stale(run_ev, run_gen):
                    return

                outcome = classify_failure(combined, session_was_ready=False, exit_code=proc.returncode)
                snippet = combined.splitlines()[-1][:160] if combined else f"rc={proc.returncode}"
                with self._lock:
                    if not self._is_run_stale_locked(run_ev, run_gen):
                        self._last_error = f"{tier}: {snippet}"

                if outcome == "auth_fatal":
                    self._record_ledger_safe(
                        requested_tier=tier,
                        outcome="error",
                        strategy="hedged_burst",
                        duration_sec=dur,
                        round_num=rnd,
                        session_id=sess_name,
                        note=f"auth_fatal: {snippet}",
                        dry_run=dry_run,
                        cfg=cfg,
                    )
                    with round_lock:
                        shared["auth_fatal"] = True
                    return

                if outcome == "entitlement_drop":
                    self._record_ledger_safe(
                        requested_tier=tier,
                        outcome="error",
                        strategy="hedged_burst",
                        duration_sec=dur,
                        round_num=rnd,
                        session_id=sess_name,
                        note=f"entitlement_drop: {snippet}",
                        dry_run=dry_run,
                        cfg=cfg,
                    )
                    with self._lock:
                        if not self._is_run_stale_locked(run_ev, run_gen) and tier in self._active_candidates:
                            self._active_candidates.remove(tier)
                            self._dropped_tiers.append(tier)
                    self._emit_log(f"套餐不支持 {tier}，已从候选队列移除。")
                    return

                if outcome == "rate_limit_backoff":
                    self._record_ledger_safe(
                        requested_tier=tier,
                        outcome="rate_limited_429",
                        strategy="hedged_burst",
                        duration_sec=dur,
                        round_num=rnd,
                        session_id=sess_name,
                        note=snippet,
                        dry_run=dry_run,
                        cfg=cfg,
                    )
                    with round_lock:
                        shared["rate_limited"] = True
                        shared["rate_limit_snippet"] = snippet
                    self._downgrade_hedged_on_429(snippet, run_ev, run_gen)
                    return

                self._record_ledger_safe(
                    requested_tier=tier,
                    outcome="unavailable",
                    strategy="hedged_burst",
                    duration_sec=dur,
                    round_num=rnd,
                    session_id=sess_name,
                    note=snippet,
                    dry_run=dry_run,
                    cfg=cfg,
                )
                self._note_tier_failure_cooldown(tier, rnd, cfg, run_ev, run_gen)
            except FileNotFoundError:
                self._record_ledger_safe(
                    requested_tier=tier,
                    outcome="error",
                    strategy="hedged_burst",
                    duration_sec=round(time.monotonic() - t0, 3),
                    round_num=rnd,
                    session_id=sess_name,
                    note="colab CLI not found",
                    dry_run=dry_run,
                    cfg=cfg,
                )
                with self._lock:
                    if not self._is_run_stale_locked(run_ev, run_gen):
                        self._last_error = "`colab` CLI not found in PATH."
                with round_lock:
                    shared["auth_fatal"] = True
            except subprocess.TimeoutExpired:
                self._stop_session_cli(sess_name, env)
                self._record_ledger_safe(
                    requested_tier=tier,
                    outcome="unavailable",
                    strategy="hedged_burst",
                    duration_sec=round(time.monotonic() - t0, 3),
                    round_num=rnd,
                    session_id=sess_name,
                    note="allocation timeout (180s); best-effort stop sent",
                    dry_run=dry_run,
                    cfg=cfg,
                )
                self._note_tier_failure_cooldown(tier, rnd, cfg, run_ev, run_gen)
            finally:
                with round_lock:
                    shared["remaining"] -= 1
                    if shared["remaining"] <= 0:
                        round_done_ev.set()

        workers: List[threading.Thread] = []
        for idx, t in enumerate(targets):
            w = threading.Thread(
                target=_worker,
                args=(t,),
                name=f"colab-studio-hedged-{run_gen}-{rnd}-{idx}",
                daemon=True,
            )
            workers.append(w)

        with self._lock:
            if self._is_run_stale_locked(run_ev, run_gen):
                return "stopped"
            self._inflight_workers.extend(workers)
        for w in workers:
            w.start()

        while not round_done_ev.is_set() and not self._is_run_stale(run_ev, run_gen):
            round_done_ev.wait(timeout=0.05)

        if self._is_run_stale(run_ev, run_gen):
            return "stopped"

        with round_lock:
            if shared["winner_claimed"]:
                return "acquired"
            if shared["auth_fatal"]:
                with self._lock:
                    if not self._is_run_stale_locked(run_ev, run_gen):
                        self._state = "ERROR"
                return "auth_fatal"
            if shared["rate_limited"]:
                return "rate_limit_backoff"
        return "unavailable"

    def _sniper_loop(self, dry_run: bool = False) -> None:
        run_ev = getattr(self._tls, "run_ev", None)
        run_gen = getattr(self._tls, "run_gen", None)
        with self._lock:
            if run_ev is None or run_gen is None:
                run_ev = self._stop_ev
                run_gen = self._run_gen
            cfg = self._config
        env = build_subprocess_env(self.account_adapter.proxy_url)
        rnd = 0

        while True:
            if self._is_run_stale(run_ev, run_gen):
                return
            if cfg.max_rounds > 0 and rnd >= cfg.max_rounds:
                break
            rnd += 1
            self._prune_inflight_workers()

            with self._lock:
                if self._is_run_stale_locked(run_ev, run_gen):
                    return
                self._current_round = rnd
                round_candidates = list(self._active_candidates)
                eff_strategy = self._effective_strategy

            if not round_candidates:
                with self._lock:
                    if not self._is_run_stale_locked(run_ev, run_gen):
                        self._state = "ERROR"
                        self._last_error = "No eligible accelerator candidates remaining."
                self._emit_log("所有候选卡型均已不可用或因显存不足剔除，Sniper 终止。")
                return

            # 1. Live account check: CU balance guardrail + duplicate-session adoption
            acct = self.account_adapter.query_live() if not dry_run else None
            if self._is_run_stale(run_ev, run_gen):
                return
            if acct and acct.cu_balance is not None and acct.cu_balance < cfg.min_cu_balance:
                with self._lock:
                    if not self._is_run_stale_locked(run_ev, run_gen):
                        self._state = "ERROR"
                        self._last_error = f"CU balance {acct.cu_balance:.2f} below safety floor {cfg.min_cu_balance:.2f}"
                self._emit_log(f"触发余额红线停机保护: CU balance {acct.cu_balance:.2f} < {cfg.min_cu_balance:.2f}")
                return

            if acct and self._try_adopt_existing_session(acct, round_candidates, cfg, eff_strategy, rnd, dry_run, run_ev, run_gen):
                return

            # 2. Apply per-tier cooldown filter (never drop ALL candidates in a round)
            eligible_this_round: List[str] = []
            with self._lock:
                if self._is_run_stale_locked(run_ev, run_gen):
                    return
                for tier in round_candidates:
                    until_rnd = self._tier_cooldown_until_round.get(tier, 0)
                    if until_rnd <= rnd:
                        eligible_this_round.append(tier)
            if not eligible_this_round:
                eligible_this_round = list(round_candidates)

            # 3. Dispatch by effective strategy
            if eff_strategy == "hedged_burst" and len(eligible_this_round) >= 2:
                top_batch = eligible_this_round[: min(MAX_HEDGED_CONCURRENCY, cfg.hedged_concurrency)]
                res = self._run_hedged_burst_round(top_batch, rnd, cfg, env, dry_run, run_ev=run_ev, run_gen=run_gen)
                if res in ("acquired", "auth_fatal", "stopped"):
                    return
                with self._lock:
                    if self._is_run_stale_locked(run_ev, run_gen):
                        return
                    eff_strategy = self._effective_strategy
                if res != "rate_limit_backoff":
                    for tier in eligible_this_round[len(top_batch):]:
                        if self._is_run_stale(run_ev, run_gen):
                            return
                        with self._lock:
                            eff_strategy = self._effective_strategy
                        r2 = self._attempt_single_tier(
                            tier, rnd, cfg, eff_strategy, round_candidates, env, dry_run, run_ev=run_ev, run_gen=run_gen
                        )
                        if r2 in ("acquired", "auth_fatal", "stopped"):
                            return
                        if r2 == "rate_limit_backoff":
                            break
            else:
                for tier in eligible_this_round:
                    if self._is_run_stale(run_ev, run_gen):
                        return
                    with self._lock:
                        eff_strategy = self._effective_strategy
                    r_single = self._attempt_single_tier(
                        tier, rnd, cfg, eff_strategy, round_candidates, env, dry_run, run_ev=run_ev, run_gen=run_gen
                    )
                    if r_single in ("acquired", "auth_fatal", "stopped"):
                        return
                    if r_single == "rate_limit_backoff":
                        break

            if self._is_run_stale(run_ev, run_gen):
                return

            with self._lock:
                if self._is_run_stale_locked(run_ev, run_gen):
                    return
                eff_strategy = self._effective_strategy
                rem_cands = list(self._active_candidates)

            wait_s, regime = self._compute_round_wait_s(cfg, eff_strategy, rem_cands, run_ev=run_ev, run_gen=run_gen)
            regime_txt = f" [regime={regime}]" if regime else ""
            self._emit_log(f"第 {rnd} 轮未拿到卡{regime_txt}，等待 {wait_s:.1f}s 进入下一轮...")
            if run_ev.wait(wait_s) or self._is_run_stale(run_ev, run_gen):
                return

        with self._lock:
            if not self._is_run_stale_locked(run_ev, run_gen):
                self._state = "STOPPED"
        self._emit_log(f"已达最大排队轮数 ({cfg.max_rounds})，Sniper 自动停止。")

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "dry_run": self._dry_run,
                "strategy": self._effective_strategy,
                "configured_strategy": self._config.strategy,
                "strategy_downgraded_from": self._strategy_downgraded_from,
                "strategy_downgrade_reason": self._strategy_downgrade_reason,
                "timezone": self._config.timezone,
                "time_regime": self._last_time_regime,
                "hedged_concurrency": min(MAX_HEDGED_CONCURRENCY, self._config.hedged_concurrency),
                "idle_auto_stop_min": self._config.idle_auto_stop_min,
                "candidates": list(self._active_candidates),
                "dropped_tiers": list(self._dropped_tiers),
                "current_round": self._current_round,
                "max_rounds": self._config.max_rounds,
                "poll_interval_s": self._config.poll_interval_s,
                "last_poll_interval_s": self._last_poll_interval_s,
                "min_vram_gb": self._config.min_vram_gb,
                "min_cu_balance": self._config.min_cu_balance,
                "drop_on_oom": self._config.drop_on_oom,
                "auto_keepalive": self._config.auto_keepalive,
                "current_target": self._current_target,
                "acquired_session": self._acquired_session,
                "acquired_tier": self._acquired_tier,
                "acquired_vram_gb": self._acquired_vram_gb,
                "backoff_multiplier": self._backoff_multiplier,
                "last_error": self._last_error,
                "tier_profiles": dict(self._config.tier_profiles),
                "recent_logs": list(self._logs)[-25:],
            }
