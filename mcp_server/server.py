#!/usr/bin/env python3
"""
Zero-Dependency MCP Server & MCP App Host for Colab Studio (`ui://colab-studio/panel.html`).

Implements Model Context Protocol (2025-03-26 / 2024-11-05) + SEP-1865 MCP Apps
over stdio using 100% Python standard library — no `pip install` or `node_modules`
required when the user enables the plugin in Antigravity!

Exposes:
  - UI Resource : `ui://colab-studio/panel.html` (`text/html;profile=mcp-app`)
  - Entrypoints : `aux_pane` ("Colab Studio" right side-pane) & `global` ("Colab Studio" left sidebar)
  - Model Tools : `open_colab_studio`, `get_colab_status`, `get_metric_catalog`,
                  `configure_watch_panel`, `manage_sniper_and_keepalive`
  - App Tools   : `app_get_snapshot`, `app_dispatch_action` (visibility: `["app"]`)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab_studio import __version__  # noqa: E402
from colab_studio.catalog import render_catalog_output  # noqa: E402
from colab_studio.collector import (  # noqa: E402
    StudioTelemetryHub,
    build_brief_snapshot,
    render_brief_report,
    render_markdown_report,
)
from colab_studio.demo import DemoWorkloadSimulator  # noqa: E402
from colab_studio.discovery import resolve_target_job  # noqa: E402
from colab_studio.server import dispatch_studio_action  # noqa: E402
from colab_studio.ui.renderer import render_studio_html  # noqa: E402

APP_URI = "ui://colab-studio/panel.html"

PANE_META = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Colab Studio"},
            {"type": "global", "title": "Colab Studio"},
        ]
    },
}

INLINE_META = {
    "ui": {"resourceUri": APP_URI},
}

APP_ONLY_META = {
    "ui": {"visibility": ["app"]},
}


class ColabStudioMcpServer:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.bridge_path = self.data_dir / "bridge.json"
        self.live_dir = self.data_dir / "live"
        self.hub = StudioTelemetryHub(
            job_name="colab-studio",
            bridge_path=self.bridge_path,
            live_dir=self.live_dir,
            profile_arg="auto",
            probe_colab=True,
        )
        self._demo_sim: Optional[DemoWorkloadSimulator] = None

    def _ensure_demo(self, enable: bool) -> None:
        if enable:
            if self._demo_sim is None:
                self.hub.probe_colab = False
                self.hub.configure_view(profiles=["colab", "hardware", "training", "inference", "rl"])
                self._demo_sim = DemoWorkloadSimulator(self.hub, tick_interval_s=2.0)
                self._demo_sim.populate_initial_history(steps=32)
                self._demo_sim.start_background()
        elif self._demo_sim is not None:
            self._demo_sim.stop()
            self._demo_sim = None

    def tools_manifest(self) -> list[Dict[str, Any]]:
        return [
            {
                "name": "open_colab_studio",
                "title": "Colab Studio",
                "description": (
                    "Open or refresh the Colab Studio interactive GPU/Colab panel in the "
                    "Antigravity side pane (or full-screen view). All arguments are optional."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "log_path": {"type": "string", "description": "Optional path to a training/benchmark log file to watch"},
                        "profiles": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional active profiles: colab, hardware, training, inference, rl",
                        },
                        "demo_mode": {"type": "boolean", "description": "Set true to load simulated live curves when no job is running"},
                    },
                },
                "_meta": PANE_META,
            },
            {
                "name": "get_colab_status",
                "title": "Get Colab & GPU Telemetry Snapshot",
                "description": (
                    "Return the mandatory 4-element Colab & GPU status report (1. Allocation state, "
                    "2. GPU model/VRAM/Power/CU balance, 3. Stage progress & heartbeat health, "
                    "4. Sparkline curves & automated cross-metric bottleneck diagnostics)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "log_path": {"type": "string", "description": "Optional log file path to attach/parse"},
                        "auto": {"type": "boolean", "description": "Auto-discover active local job/log from registry & processes"},
                        "find": {"type": "string", "description": "Find active local job/log by keyword, job name, PID, or conversation ID"},
                        "brief": {"type": "boolean", "description": "Return low-token (~150-250 tokens) Agent summary instead of full snapshot"},
                        "all_metrics": {"type": "boolean", "description": "Include unknown kv metrics when brief=true"},
                        "section": {
                            "type": "string",
                            "enum": ["logs", "metrics", "diagnostics"],
                            "description": "Optional progressive drill-down section",
                        },
                        "tail": {"type": "integer", "description": "Optional number of recent log lines to include"},
                        "probe_remote_gpu": {"type": "boolean", "description": "Whether to run lightweight piggyback nvidia-smi on active session"},
                    },
                },
            },
            {
                "name": "get_metric_catalog",
                "title": "Get Modular GPU & Workload Metric Catalog",
                "description": (
                    "List all 5 scenario profiles (colab, hardware, training, inference, rl) and "
                    "33+ standardized metrics with diagnostic rules so the Agent can pick what to monitor."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "format": {"type": "string", "enum": ["json", "markdown"], "default": "json"},
                    },
                },
            },
            {
                "name": "configure_watch_panel",
                "title": "Configure Watched Log, Profiles & Pinned Curves",
                "description": "Attach Colab Studio to a project log file and customize active profiles/metrics.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "job_name": {"type": "string"},
                        "log_path": {"type": "string"},
                        "profiles": {"type": "array", "items": {"type": "string"}},
                        "pinned_metrics": {"type": "array", "items": {"type": "string"}},
                        "probe_remote_gpu": {"type": "boolean"},
                        "demo_mode": {"type": "boolean"},
                    },
                },
                "_meta": INLINE_META,
            },
            {
                "name": "manage_sniper_and_keepalive",
                "title": "Control Sniper Auto-Queue & 4-Min Keep-Alive",
                "description": (
                    "Start/stop Sniper prioritized GPU queuing (H100->G4->A100->L4->T4 with OOM escalation "
                    "& CU balance floor), toggle 4-minute Dual-State Keep-Alive, or safely release sessions."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["start_sniper", "stop_sniper", "toggle_keepalive", "release_session"],
                        },
                        "candidates": {"type": "array", "items": {"type": "string"}},
                        "min_vram_gb": {"type": "number"},
                        "poll_interval_s": {"type": "number"},
                        "min_cu_balance": {"type": "number"},
                        "drop_on_oom": {"type": "boolean"},
                        "enable_keepalive": {"type": "boolean"},
                        "dry_run": {"type": "boolean"},
                    },
                    "required": ["action"],
                },
            },
            # App-only tools invoked by the embedded MCP App iframe via postMessage
            {
                "name": "app_get_snapshot",
                "title": "Poll Live Studio Snapshot",
                "description": "App-only live snapshot refresh endpoint.",
                "inputSchema": {"type": "object", "properties": {}},
                "_meta": APP_ONLY_META,
            },
            {
                "name": "app_dispatch_action",
                "title": "Dispatch UI Action",
                "description": "App-only interactive control endpoint.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string"},
                        "enable": {"type": "boolean"},
                        "profiles": {"type": "array", "items": {"type": "string"}},
                        "pinned_metrics": {"type": "array", "items": {"type": "string"}},
                        "candidates": {"type": "array", "items": {"type": "string"}},
                        "min_vram_gb": {"type": "number"},
                        "poll_interval_s": {"type": "number"},
                        "min_cu_balance": {"type": "number"},
                        "drop_on_oom": {"type": "boolean"},
                        "release_session": {"type": "boolean"},
                        "dry_run": {"type": "boolean"},
                    },
                    "required": ["action"],
                },
                "_meta": APP_ONLY_META,
            },
        ]

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if args.get("log_path"):
            lp = Path(str(args["log_path"])).expanduser()
            if self.hub.log_path != lp:
                self.hub.log_path = lp
                self.hub._log_offset = 0
                self.hub.job_name = args.get("job_name") or lp.stem

        if "demo_mode" in args:
            self._ensure_demo(bool(args["demo_mode"]))

        if name == "get_metric_catalog":
            fmt = str(args.get("format", "json"))
            return {"content": [{"type": "text", "text": render_catalog_output(fmt)}]}

        if name in ("open_colab_studio", "configure_watch_panel"):
            if args.get("job_name"):
                self.hub.job_name = str(args["job_name"])
            if "probe_remote_gpu" in args:
                self.hub.probe_remote_gpu = bool(args["probe_remote_gpu"])
            if "profiles" in args or "pinned_metrics" in args:
                profs = args.get("profiles")
                pinned = args.get("pinned_metrics")
                self.hub.configure_view(
                    profiles=profs if isinstance(profs, list) else None,
                    pinned_metrics=pinned if isinstance(pinned, list) else None,
                )
            snap = self.hub.snapshot()
            return {
                "content": [{"type": "text", "text": render_markdown_report(snap)}],
                "structuredContent": snap,
            }

        if name == "get_colab_status":
            find_query = str(args.get("find") or "").strip()
            if not args.get("log_path") and (find_query or args.get("auto")):
                hit = resolve_target_job(query=find_query or None)
                if hit and hit.get("log_path"):
                    lp = Path(hit["log_path"])
                    if self.hub.log_path != lp:
                        self.hub.log_path = lp
                        self.hub._log_offset = 0
                        self.hub.job_name = hit.get("job_name") or lp.stem
                elif find_query:
                    msg = f"No matching local job/log found for query: {find_query}"
                    return {
                        "isError": True,
                        "content": [{"type": "text", "text": msg}],
                        "structuredContent": {"error": msg, "query": find_query},
                    }
            if "probe_remote_gpu" in args:
                self.hub.probe_remote_gpu = bool(args["probe_remote_gpu"])
            section = str(args["section"]) if args.get("section") in ("logs", "metrics", "diagnostics") else None
            tail = max(0, int(args.get("tail") or 0))
            all_metrics = bool(args.get("all_metrics", False))
            snap = self.hub.snapshot(force_colab=self.hub.probe_colab, log_tail_limit=max(80, tail))
            if args.get("brief") or section or tail > 0:
                return {
                    "content": [{
                        "type": "text",
                        "text": render_brief_report(
                            snap,
                            all_metrics=all_metrics,
                            section=section,
                            tail=tail,
                            custom_catalog=self.hub.custom_catalog,
                        ),
                    }],
                    "structuredContent": build_brief_snapshot(
                        snap,
                        all_metrics=all_metrics,
                        section=section,
                        tail=tail,
                        custom_catalog=self.hub.custom_catalog,
                    ),
                }
            return {
                "content": [{"type": "text", "text": render_markdown_report(snap)}],
                "structuredContent": snap,
            }

        if name == "manage_sniper_and_keepalive":
            act = str(args.get("action", ""))
            payload = dict(args)
            if "enable_keepalive" in args:
                payload["enable"] = bool(args["enable_keepalive"])
            snap = dispatch_studio_action(self.hub, act, payload)
            return {
                "content": [{"type": "text", "text": render_markdown_report(snap)}],
                "structuredContent": snap,
            }

        if name == "app_get_snapshot":
            snap = self.hub.snapshot()
            return {
                "content": [{"type": "text", "text": "ok"}],
                "structuredContent": snap,
            }

        if name == "app_dispatch_action":
            snap = dispatch_studio_action(self.hub, str(args.get("action", "")), args)
            return {
                "content": [{"type": "text", "text": "ok"}],
                "structuredContent": snap,
            }

        raise ValueError(f"Unknown tool: {name}")

    def handle_rpc(self, req: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(req, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: JSON-RPC message must be an object"},
            }
        method = req.get("method", "")
        req_id = req.get("id")
        raw_params = req.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}

        # Notifications have no `id` and expect no response
        if req_id is None:
            return None

        try:
            if method == "initialize":
                client_proto = params.get("protocolVersion") or "2025-03-26"
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": client_proto,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"listChanged": False},
                        },
                        "serverInfo": {"name": "colab-studio", "version": __version__},
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}
            if method == "resources/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "resources": [
                            {
                                "uri": APP_URI,
                                "name": "Colab Studio Observatory",
                                "description": "Interactive GPU & Colab orchestration, keep-alive, and live telemetry panel.",
                                "mimeType": "text/html;profile=mcp-app",
                                "_meta": {"ui": {"prefersBorder": False}},
                            }
                        ]
                    },
                }
            if method == "resources/read":
                uri = params.get("uri")
                if uri != APP_URI:
                    raise ValueError(f"Unknown resource URI: {uri}")
                override_html = os.environ.get("COLAB_STUDIO_APP_HTML")
                if override_html and Path(override_html).exists():
                    html_text = Path(override_html).read_text(encoding="utf-8")
                else:
                    html_text = render_studio_html(self.hub.snapshot(), live_http=False)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "contents": [
                            {
                                "uri": APP_URI,
                                "mimeType": "text/html;profile=mcp-app",
                                "text": html_text,
                                "_meta": {"ui": {"prefersBorder": False}},
                            }
                        ]
                    },
                }
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tools_manifest()}}
            if method == "tools/call":
                tname = params.get("name", "")
                targs = params.get("arguments")
                if targs is None:
                    targs = {}
                elif not isinstance(targs, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                res = self.call_tool(tname, targs)
                return {"jsonrpc": "2.0", "id": req_id, "result": res}

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }


MAX_MCP_MESSAGE_BYTES = 10 * 1024 * 1024  # 10 MiB


def serve_stdio(server: ColabStudioMcpServer) -> int:
    """Serve MCP over stdio supporting both newline-delimited JSON-RPC and Content-Length framing."""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    def _write_frame(resp_obj: Dict[str, Any], header_framing: bool) -> None:
        encoded = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
        if header_framing:
            stdout.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
        else:
            stdout.write(encoded + b"\n")
        stdout.flush()

    try:
        while True:
            first_line = stdin.readline()
            if not first_line:
                break
            stripped = first_line.strip()
            if not stripped:
                continue

            use_header_framing = False
            if stripped.lower().startswith(b"content-length:"):
                use_header_framing = True
                length: Optional[int]
                try:
                    length = int(stripped.split(b":", 1)[1].strip())
                except ValueError:
                    length = None
                # Always consume remaining headers until blank line before continuing
                while True:
                    hline = stdin.readline()
                    if not hline or hline in (b"\r\n", b"\n"):
                        break
                if length is None or length <= 0:
                    continue
                if length > MAX_MCP_MESSAGE_BYTES:
                    _write_frame(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": f"Invalid Request: Content-Length {length} exceeds max {MAX_MCP_MESSAGE_BYTES} bytes",
                            },
                        },
                        header_framing=True,
                    )
                    continue
                raw_body = stdin.read(length)
            else:
                raw_body = stripped

            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception:
                continue

            resp = server.handle_rpc(req)
            if resp is not None:
                _write_frame(resp, header_framing=use_header_framing)
    finally:
        server._ensure_demo(False)
        server.hub.keepalive.stop()
        server.hub.sniper.stop_sniper(release_session=False)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab Studio MCP & MCP App Server")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".gemini" / "antigravity" / "plugin_data" / "colab-studio",
    )
    args = ap.parse_args()
    srv = ColabStudioMcpServer(data_dir=args.data_dir)
    return serve_stdio(srv)


if __name__ == "__main__":
    sys.exit(main())
