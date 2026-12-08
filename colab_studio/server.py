"""
Local HTTP Dashboard Server (`:8765`) & Shared UI Action Dispatcher.

Shares `dispatch_studio_action(hub, action, payload)` identically between:
  1. Standalone Web UI (`POST /api/action` on `http://127.0.0.1:8765`)
  2. Antigravity MCP App (`tools/call` -> `app_dispatch_action`)
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from .catalog import ACCELERATOR_SPECS, METRIC_CATALOG, PROFILES
from .collector import StudioTelemetryHub
from .orchestrator import SniperConfig
from .ui.renderer import render_studio_html


MAX_ACTION_BODY_BYTES = 1024 * 1024  # 1 MiB


def dispatch_studio_action(hub: StudioTelemetryHub, action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute an interactive frontend or MCP action and return the updated snapshot."""
    args = payload or {}
    act = (action or "").strip().lower()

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
            if not isinstance(raw_cands, (list, tuple)) or not all(isinstance(c, str) for c in raw_cands):
                raise ValueError("candidates must be a list or tuple of strings")
            cands = [c.upper() for c in raw_cands]
        cfg = SniperConfig(
            candidates=cands,
            min_vram_gb=float(args.get("min_vram_gb", 0.0)),
            poll_interval_s=float(args.get("poll_interval_s", 45.0)),
            max_rounds=int(args.get("max_rounds", 40)),
            min_cu_balance=float(args.get("min_cu_balance", 50.0)),
            drop_on_oom=bool(args.get("drop_on_oom", True)),
            auto_keepalive=bool(args.get("auto_keepalive", True)),
        )
        hub.sniper.start_sniper(cfg, dry_run=bool(args.get("dry_run", False)))
    elif act == "stop_sniper":
        hub.sniper.stop_sniper(release_session=bool(args.get("release_session", False)))
    elif act == "release_session":
        hub.sniper.release_session(args.get("session_name") or hub._gpu.get("session_name"))
        hub.keepalive.stop()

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
            if self.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if self.path.startswith("/api/catalog"):
                merged = dict(METRIC_CATALOG)
                merged.update(hub.custom_catalog)
                self._send_json({"profiles": PROFILES, "accelerators": ACCELERATOR_SPECS, "metrics": merged})
                return
            if self.path.startswith("/api/status"):
                self._send_json(hub.snapshot())
                return
            if self.path in ("/", "/index.html"):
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
            if self.path.startswith("/api/action"):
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
