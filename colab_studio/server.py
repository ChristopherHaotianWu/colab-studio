"""
Local HTTP Dashboard Server (`:8765`) & Shared UI Action Dispatcher.

Shares `dispatch_studio_action(hub, action, payload)` identically between:
  1. Standalone Web UI (`POST /api/action` on `http://127.0.0.1:8765`)
  2. Antigravity MCP App (`tools/call` -> `app_dispatch_action`)
"""

from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlsplit

from .catalog import ACCELERATOR_SPECS, METRIC_CATALOG, PROFILES
from .collector import StudioTelemetryHub
from .ledger import DEFAULT_ANALYTICS_TZ, DEFAULT_MIN_SAMPLES, VALID_STRATEGIES, resolve_timezone
from .orchestrator import (
    MAX_HEDGED_CONCURRENCY,
    SNIPER_STRATEGIES,
    SniperConfig,
    filter_and_order_candidates,
    validate_strategy,
)
from .ui.renderer import render_studio_html

MAX_ACTION_BODY_BYTES = 1024 * 1024  # 1 MiB


def _require_float(val: Any, name: str, *, min_val: Optional[float] = None, allow_zero: bool = True) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ValueError(f"{name} must be a number")
    try:
        num = float(val)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a valid number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    if min_val is not None:
        if allow_zero and num < min_val:
            raise ValueError(f"{name} must be >= {min_val}")
        if not allow_zero and num <= min_val:
            raise ValueError(f"{name} must be > {min_val}")
    return num


def _require_int(val: Any, name: str, *, min_val: Optional[int] = None) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(val, float):
        if not val.is_integer():
            raise ValueError(f"{name} must be an integer")
        num = int(val)
    elif isinstance(val, int):
        num = val
    elif isinstance(val, str):
        s = val.strip()
        if not s or (s.startswith("-") and not s[1:].isdigit()) or (not s.startswith("-") and not s.isdigit()):
            raise ValueError(f"{name} must be an integer")
        num = int(s)
    else:
        raise ValueError(f"{name} must be an integer")
    if min_val is not None and num < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    return num


def dispatch_studio_action(hub: StudioTelemetryHub, action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute an interactive frontend or MCP action and return the updated snapshot."""
    args = payload or {}
    act = (action or "").strip().lower()
    if not act:
        raise ValueError("action must be a non-empty string")

    if act == "configure_view":
        profs = args.get("profiles")
        metrics = args.get("pinned_metrics")
        auto_mode = args.get("auto_mode")
        if profs is not None:
            if not isinstance(profs, list) or not all(isinstance(p, str) for p in profs):
                raise ValueError("profiles must be a list of strings")
        if metrics is not None:
            if not isinstance(metrics, list) or not all(isinstance(m, str) for m in metrics):
                raise ValueError("pinned_metrics must be a list of strings")
        hub.configure_view(
            profiles=profs,
            pinned_metrics=metrics,
            auto_mode=auto_mode if isinstance(auto_mode, bool) else None,
        )
    elif act == "configure_analytics":
        tz_val = args.get("timezone")
        tier_val = args.get("tier")
        strat_val = args.get("strategy")
        ms_val = args.get("min_samples")
        if tz_val is not None:
            if not isinstance(tz_val, str) or not tz_val.strip():
                raise ValueError("timezone must be a non-empty IANA timezone string")
            resolve_timezone(tz_val.strip())
        if tier_val is not None and not isinstance(tier_val, str):
            raise ValueError("tier must be a string")
        if strat_val is not None:
            if not isinstance(strat_val, str):
                raise ValueError("strategy must be a string")
            sc = strat_val.strip().lower()
            if sc and sc != "all" and sc not in VALID_STRATEGIES:
                raise ValueError(f"strategy must be one of {VALID_STRATEGIES} or 'all'")
        ms_int = _require_int(ms_val, "min_samples", min_val=1) if ms_val is not None else None
        hub.configure_analytics(
            timezone_name=tz_val.strip() if isinstance(tz_val, str) else None,
            tier=tier_val,
            strategy=strat_val,
            min_samples=ms_int,
        )
    elif act == "toggle_keepalive":
        enable = bool(args.get("enable", not hub.keepalive.status().get("enabled")))
        sess = args.get("session_name") or hub._gpu.get("session_name")
        if enable:
            hub.keepalive.start(sess)
        else:
            hub.keepalive.stop()
    elif act == "pulse_keepalive":
        hub.keepalive.pulse_once(execute_cli=bool(args.get("execute_cli", False)))
    elif act == "start_sniper":
        raw_cands = args.get("candidates")
        if raw_cands is None:
            cands = ["H100", "G4", "A100", "L4", "T4"]
        else:
            if not isinstance(raw_cands, (list, tuple)) or not raw_cands or not all(isinstance(c, str) and c.strip() for c in raw_cands):
                raise ValueError("candidates must be a non-empty list of strings")
            cands = [c.strip().upper() for c in raw_cands]

        raw_strat = args.get("strategy", "conservative")
        if not isinstance(raw_strat, str):
            raise ValueError(f"strategy must be a string in {SNIPER_STRATEGIES}")
        strat = validate_strategy(raw_strat)

        raw_tz = args.get("timezone", DEFAULT_ANALYTICS_TZ)
        if not isinstance(raw_tz, str) or not raw_tz.strip():
            raise ValueError("timezone must be a valid IANA timezone string")
        resolve_timezone(raw_tz.strip())

        min_vram = _require_float(args.get("min_vram_gb", 0.0), "min_vram_gb", min_val=0.0, allow_zero=True)
        filtered_cands = filter_and_order_candidates(cands, min_vram_gb=min_vram)
        if not filtered_cands:
            raise ValueError("No eligible accelerator candidates remain after applying min_vram_gb filter")
        poll_s = _require_float(args.get("poll_interval_s", 45.0), "poll_interval_s", min_val=0.0, allow_zero=False)
        max_rounds = _require_int(args.get("max_rounds", 40), "max_rounds", min_val=0)
        min_cu = _require_float(args.get("min_cu_balance", 50.0), "min_cu_balance", min_val=0.0, allow_zero=True)
        min_samples = _require_int(args.get("min_samples", DEFAULT_MIN_SAMPLES), "min_samples", min_val=1)

        raw_hc = args.get("hedged_concurrency", MAX_HEDGED_CONCURRENCY)
        hedged_conc = _require_int(raw_hc, "hedged_concurrency", min_val=1)
        # Hard cap enforced in both server validation & SniperConfig
        hedged_conc = min(MAX_HEDGED_CONCURRENCY, hedged_conc)

        raw_idle = args.get("idle_auto_stop_min")
        idle_auto_stop: Optional[float] = None
        if raw_idle is not None and raw_idle != "":
            idle_auto_stop = _require_float(raw_idle, "idle_auto_stop_min", min_val=0.0, allow_zero=True)
            if idle_auto_stop == 0.0:
                idle_auto_stop = None

        cfg = SniperConfig(
            candidates=cands,
            min_vram_gb=min_vram,
            poll_interval_s=poll_s,
            max_rounds=max_rounds,
            min_cu_balance=min_cu,
            drop_on_oom=bool(args.get("drop_on_oom", True)),
            auto_keepalive=bool(args.get("auto_keepalive", True)),
            strategy=strat,
            timezone=raw_tz.strip(),
            min_samples=min_samples,
            hedged_concurrency=hedged_conc,
            idle_auto_stop_min=idle_auto_stop,
            adopt_existing_session=bool(args.get("adopt_existing_session", True)),
            ledger_path=hub.ledger_path,
        )
        hub.sniper.start_sniper(cfg, dry_run=bool(args.get("dry_run", False)))
    elif act == "stop_sniper":
        hub.sniper.stop_sniper(release_session=bool(args.get("release_session", False)))
    elif act == "release_session":
        hub.sniper.release_session(args.get("session_name") or hub._gpu.get("session_name"))
        hub.keepalive.stop()
    else:
        raise ValueError(f"Unknown action: {act}")

    return hub.snapshot()


def create_http_server(
    hub: StudioTelemetryHub,
    host: str = "127.0.0.1",
    port: int = 8765,
    refresh_s: int = 4,
) -> ThreadingHTTPServer:
    class StudioRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path == "/api/catalog":
                merged = dict(METRIC_CATALOG)
                merged.update(hub.custom_catalog)
                self._send_json({
                    "profiles": PROFILES,
                    "accelerators": ACCELERATOR_SPECS,
                    "sniper_strategies": list(SNIPER_STRATEGIES),
                    "max_hedged_concurrency": MAX_HEDGED_CONCURRENCY,
                    "metrics": merged,
                })
                return
            if path == "/api/status":
                self._send_json(hub.snapshot())
                return
            if path == "/api/analytics":
                qs = parse_qs(parsed.query)
                tz_arg = (qs.get("tz") or qs.get("timezone") or [None])[0]
                tier_arg = (qs.get("tier") or [None])[0]
                strat_arg = (qs.get("strategy") or [None])[0]
                days_arg = (qs.get("days") or [None])[0]
                ms_arg = (qs.get("min_samples") or [None])[0]
                try:
                    days_val = _require_int(days_arg, "days", min_val=1) if days_arg is not None else None
                    ms_val = _require_int(ms_arg, "min_samples", min_val=1) if ms_arg is not None else None
                    tier_clean = None if (not tier_arg or tier_arg.upper() == "ALL") else tier_arg.upper()
                    strat_clean = None if (not strat_arg or strat_arg.lower() == "all") else strat_arg.lower()
                    rep = hub.get_analytics(
                        timezone_name=tz_arg,
                        tier=tier_clean,
                        strategy=strat_clean,
                        days=days_val,
                        min_samples=ms_val,
                    )
                except (ValueError, TypeError) as exc:
                    self._send_json({"error": "invalid_arguments", "detail": str(exc)}, status=400)
                    return
                self._send_json(rep)
                return
            if path in ("/", "/index.html"):
                html = render_studio_html(
                    hub.snapshot(),
                    live_http=True,
                    refresh_s=refresh_s,
                    custom_catalog=hub.custom_catalog,
                )
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            if parsed.path == "/api/action":
                try:
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    if length < 0:
                        raise ValueError("negative content length")
                except ValueError:
                    self._send_json({"error": "invalid_content_length"}, status=400)
                    return
                if length > MAX_ACTION_BODY_BYTES:
                    self._send_json(
                        {"error": "payload_too_large", "max_bytes": MAX_ACTION_BODY_BYTES},
                        status=413,
                    )
                    return
                raw = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else "{}"
                try:
                    data = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    self._send_json({"error": "invalid_json"}, status=400)
                    return
                if not isinstance(data, dict):
                    self._send_json({"error": "invalid_payload", "detail": "JSON body must be an object"}, status=400)
                    return
                try:
                    updated = dispatch_studio_action(hub, str(data.get("action", "")), data)
                except (ValueError, TypeError) as exc:
                    self._send_json({"error": "invalid_arguments", "detail": str(exc)}, status=400)
                    return
                self._send_json(updated)
                return
            self.send_error(404)

    return ThreadingHTTPServer((host, port), StudioRequestHandler)
