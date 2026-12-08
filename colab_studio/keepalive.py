"""
Dual-State Non-Disruptive Colab Session Keep-Alive Engine.

Inspired by `cyscjl/agy-colab-panel`:
  - Runs an independent 4-minute (240s default) background heartbeat loop to
    prevent Google Colab's ~90-minute idle runtime recycling.
  - Distinguishes **Busy** vs. **Idle** states:
      * Busy runtime (active workload heartbeat < 60s): performs a read-only
        session/kernel info probe (`colab sessions` / `kernel_info_request`
        semantics) that NEVER interrupts running CUDA kernels or pollutes logs.
      * Idle runtime: sends a silent lightweight activity touch
        (`_agy_keepalive = 1`) without polluting notebook/stdout history,
        resetting the 90-minute idle recycling timer.
"""

from __future__ import annotations

import subprocess
import threading
import time
from typing import Any, Callable, Dict, Optional

from .account import build_subprocess_env, now_iso

DEFAULT_KEEPALIVE_INTERVAL_S = 240.0  # 4 minutes
COLAB_IDLE_TIMEOUT_S = 5400.0  # 90 minutes


class DualStateKeepAliveScheduler:
    """Thread-safe 4-minute non-disruptive keep-alive scheduler."""

    def __init__(
        self,
        interval_s: float = DEFAULT_KEEPALIVE_INTERVAL_S,
        idle_timeout_s: float = COLAB_IDLE_TIMEOUT_S,
        proxy_url: Optional[str] = None,
        on_event: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.interval_s = max(30.0, float(interval_s))
        self.idle_timeout_s = float(idle_timeout_s)
        self.proxy_url = proxy_url
        self.on_event = on_event

        self._lock = threading.Lock()
        self._enabled = False
        self._execute_cli = True
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._target_session: Optional[str] = None
        self._is_busy_fn: Optional[Callable[[], bool]] = None
        self._last_activity_epoch: float = time.time()
        self._last_ping_epoch: Optional[float] = None
        self._last_ping_iso: Optional[str] = None
        self._last_mode: str = "standby"  # standby | idle_silent_ping | busy_safe_probe | dry_ping
        self._ping_count: int = 0
        self._last_error: Optional[str] = None

    def bind_session(self, session_name: Optional[str], is_busy_fn: Optional[Callable[[], bool]] = None) -> None:
        with self._lock:
            self._target_session = session_name
            if is_busy_fn is not None:
                self._is_busy_fn = is_busy_fn
            if session_name:
                self._last_activity_epoch = time.time()

    def notify_activity(self) -> None:
        with self._lock:
            self._last_activity_epoch = time.time()

    def start(self, session_name: Optional[str] = None, *, execute_cli: bool = True) -> Dict[str, Any]:
        already_running = False
        with self._lock:
            if session_name:
                self._target_session = session_name
            self._execute_cli = bool(execute_cli)
            if self._enabled and self._thread and self._thread.is_alive():
                already_running = True
            else:
                self._enabled = True
                run_ev = threading.Event()
                self._stop_ev = run_ev
                self._last_activity_epoch = time.time()
                self._thread = threading.Thread(
                    target=self._loop,
                    args=(run_ev,),
                    name="colab-studio-keepalive",
                    daemon=True,
                )
                self._thread.start()
        if already_running:
            return self.status()
        if self.on_event:
            self.on_event("keepalive", f"已开启 4 分钟双态无感保活 (Session={self._target_session or 'auto'})")
        return self.status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._enabled = False
            self._stop_ev.set()
            th = self._thread
            self._thread = None
        if th and th.is_alive():
            th.join(timeout=1.5)
        if self.on_event:
            self.on_event("keepalive", "已暂停后台保活调度器")
        return self.status()

    def pulse_once(self, execute_cli: bool = True) -> Dict[str, Any]:
        """Execute a single dual-state keep-alive pulse (safe to call from tests or MCP)."""
        with self._lock:
            sess = self._target_session
            busy_fn = self._is_busy_fn
        is_busy = bool(busy_fn()) if busy_fn else False
        now = time.time()
        err: Optional[str] = None

        if not sess:
            mode = "standby"
        elif not execute_cli:
            mode = "busy_safe_probe" if is_busy else "idle_silent_ping"
        else:
            env = build_subprocess_env(self.proxy_url)
            try:
                if is_busy:
                    # Busy kernel: strictly read-only session metadata check (never touches running execution stream!)
                    mode = "busy_safe_probe"
                    r = subprocess.run(
                        ["colab", "sessions"],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        env=env,
                    )
                    if r.returncode != 0:
                        err = (r.stderr or r.stdout or "colab sessions failed").strip()[:160]
                else:
                    # Idle kernel: lightweight silent Python assignment (`_agy_keepalive = 1`) via stdin
                    mode = "idle_silent_ping"
                    r = subprocess.run(
                        ["colab", "exec", "-s", sess, "--timeout", "20"],
                        input="_agy_keepalive = 1\n",
                        capture_output=True,
                        text=True,
                        timeout=30,
                        env=env,
                    )
                    if r.returncode != 0:
                        err = (r.stderr or r.stdout or "keepalive ping failed").strip()[:160]
            except FileNotFoundError:
                mode = "dry_ping"
            except Exception as exc:
                err = str(exc)[:160]

        with self._lock:
            self._last_ping_epoch = now
            self._last_ping_iso = now_iso()
            self._last_mode = mode
            self._last_error = err
            if err is None and sess:
                self._last_activity_epoch = now
                self._ping_count += 1
        return self.status()

    def _loop(self, run_ev: Optional[threading.Event] = None) -> None:
        ev = run_ev or self._stop_ev
        while not ev.is_set():
            with self._lock:
                exec_cli = self._execute_cli
            self.pulse_once(execute_cli=exec_cli)
            ev.wait(self.interval_s)

    def status(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            idle_elapsed = max(0.0, now - self._last_activity_epoch)
            idle_remaining = max(0.0, self.idle_timeout_s - idle_elapsed)
            next_ping = None
            if self._enabled:
                if self._last_ping_epoch is None:
                    next_ping = 0.0
                else:
                    next_ping = max(0.0, self.interval_s - (now - self._last_ping_epoch))
            return {
                "enabled": self._enabled,
                "interval_s": self.interval_s,
                "target_session": self._target_session,
                "last_mode": self._last_mode,
                "ping_count": self._ping_count,
                "last_ping_at": self._last_ping_iso,
                "next_ping_in_s": round(next_ping, 1) if next_ping is not None else None,
                "idle_timeout_s": self.idle_timeout_s,
                "idle_remaining_s": round(idle_remaining, 0),
                "idle_remaining_min": round(idle_remaining / 60.0, 1),
                "last_error": self._last_error,
            }
