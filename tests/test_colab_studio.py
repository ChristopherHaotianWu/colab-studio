import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab_studio import UPSTREAM_ATTRIBUTION  # noqa: E402
from colab_studio.account import ColabAccountAdapter, read_agy_bridge, write_agy_bridge  # noqa: E402
from colab_studio.bundler import build_single_file_bundle  # noqa: E402
from colab_studio.catalog import PROFILES, render_catalog_output  # noqa: E402
from colab_studio.collector import StudioTelemetryHub, render_markdown_report  # noqa: E402
from colab_studio.demo import DemoWorkloadSimulator  # noqa: E402
from colab_studio.integrations import StudioHFTrainerCallback, StudioRLStepTracker  # noqa: E402
from colab_studio.keepalive import DualStateKeepAliveScheduler  # noqa: E402
from colab_studio.orchestrator import (  # noqa: E402
    SniperAndOrchestrator,
    SniperConfig,
    classify_failure,
    drop_tiers_up_to_vram,
    filter_and_order_candidates,
)
from colab_studio.server import create_http_server  # noqa: E402
from colab_studio.ui.renderer import render_studio_html  # noqa: E402
from mcp_server.server import APP_URI, ColabStudioMcpServer  # noqa: E402


class TestColabStudioEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._reg_tmpdir = tempfile.TemporaryDirectory()
        self._reg_patch = unittest.mock.patch.dict(
            os.environ,
            {
                "COLAB_STUDIO_REGISTRY": str(Path(self._reg_tmpdir.name) / "jobs.json"),
                "COLAB_STUDIO_LEDGER": str(Path(self._reg_tmpdir.name) / "allocation_history.jsonl"),
            },
        )
        self._reg_patch.start()

    def tearDown(self) -> None:
        self._reg_patch.stop()
        self._reg_tmpdir.cleanup()

    def test_01_catalog_and_upstream_attribution(self) -> None:
        self.assertEqual(UPSTREAM_ATTRIBUTION["inspired_by"], "cyscjl/agy-colab-panel")
        cat = json.loads(render_catalog_output("json"))
        for pid in ("colab", "hardware", "training", "inference", "rl"):
            self.assertIn(pid, cat["profiles"])
            self.assertIn(pid, PROFILES)
        self.assertGreaterEqual(len(cat["metrics"]), 33)
        for mk, meta in cat["metrics"].items():
            self.assertTrue(meta.get("value"), f"{mk} missing Hover value guide")
            self.assertTrue(meta.get("healthy"), f"{mk} missing Hover healthy guide")
            self.assertTrue(meta.get("anomaly"), f"{mk} missing Hover anomaly guide")

    def test_02_agy_colab_panel_bridge_interoperability(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bridge_file = Path(td) / "bridge.json"
            # Simulate existing bridge.json created by cyscjl/agy-colab-panel
            bridge_file.write_text(
                json.dumps({
                    "account": {
                        "tier": "PRO+",
                        "cuBalance": 642.5,
                        "burnRateHourly": 11.8,
                        "eligibleGpus": ["H100", "A100", "L4", "T4"],
                    }
                }),
                encoding="utf-8",
            )
            adapter = ColabAccountAdapter(bridge_path=bridge_file)
            # Even when colab CLI is skipped/unavailable, bridge.json enriches account state
            loaded = read_agy_bridge(bridge_file)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["account"]["cuBalance"], 642.5)

            hub = StudioTelemetryHub(job_name="bridge-test", bridge_path=bridge_file, probe_colab=False)
            hub._account["cu_balance"] = 640.0
            hub._account["tier"] = "PRO+"
            snap = hub.snapshot()
            exported = json.loads(bridge_file.read_text(encoding="utf-8"))
            self.assertEqual(exported["attribution"]["inspired_by"], "cyscjl/agy-colab-panel")
            self.assertEqual(exported["account"]["cuBalance"], 640.0)
            self.assertEqual(snap["attribution"]["upstream_url"], "https://github.com/cyscjl/agy-colab-panel")
            _ = adapter

    def test_03_dual_state_keepalive_idle_vs_busy(self) -> None:
        busy_flag = {"busy": False}
        ka = DualStateKeepAliveScheduler(interval_s=240.0)
        ka.bind_session("studio-a100-12345", is_busy_fn=lambda: busy_flag["busy"])

        st_idle = ka.pulse_once(execute_cli=False)
        self.assertEqual(st_idle["last_mode"], "idle_silent_ping")
        self.assertEqual(st_idle["ping_count"], 1)

        busy_flag["busy"] = True
        st_busy = ka.pulse_once(execute_cli=False)
        self.assertEqual(st_busy["last_mode"], "busy_safe_probe")
        self.assertEqual(st_busy["ping_count"], 2)
        self.assertGreater(st_busy["idle_remaining_min"], 88.0)

    def test_04_sniper_and_oom_tier_escalation(self) -> None:
        cands = filter_and_order_candidates(["H100", "G4", "A100", "L4", "T4"], min_vram_gb=24.0)
        self.assertEqual(cands, ["H100", "G4", "A100", "L4"])

        self.assertEqual(classify_failure("RuntimeError: CUDA out of memory", True, 1, drop_on_oom=True), "oom_escalate")
        self.assertEqual(classify_failure("HTTP 429 Too Many Requests", False, 1), "rate_limit_backoff")
        self.assertEqual(classify_failure("HTTP 400 accelerator ineligible", False, 1), "entitlement_drop")
        self.assertEqual(classify_failure("HTTP 503 capacity unavailable", False, 1), "capacity_retry")

        kept, dropped = drop_tiers_up_to_vram(["H100", "G4", "A100", "L4", "T4"], "L4")
        self.assertEqual(dropped, ["L4", "T4"])
        self.assertEqual(kept, ["H100", "G4", "A100"])

        orch = SniperAndOrchestrator()
        orch.start_sniper(SniperConfig(candidates=["A100", "L4"], min_vram_gb=24.0), dry_run=True)
        for _ in range(30):
            if orch.status()["state"] == "ACQUIRED":
                break
            time.sleep(0.05)
        self.assertEqual(orch.status()["state"], "ACQUIRED")
        self.assertEqual(orch.status()["acquired_tier"], "A100")

    def test_05_cross_metric_diagnostics_and_log_parser(self) -> None:
        hub = StudioTelemetryHub(job_name="diag-suite", profile_arg="auto", probe_colab=False)
        lines = [
            "==== Stage 1: SFT & RL Joint Diagnostics ====",
            "Allocated A100 session 'studio-a100-777' successfully",
            "balance=812.40 CU",
            "  File \"/workspace/train.py\", line 194: normal trace line train.py:194 should NOT create metric py",
            '__GPU_TELEMETRY__ {"has_gpu":true,"actual_model":"NVIDIA A100-SXM4-40GB","vram_used_gb":10.0,"vram_total_gb":40.0,"gpu_util_pct":95,"mem_util_pct":86,"power_w":150,"power_limit_w":400,"temp_c":84,"sm_clock_mhz":1110,"ecc_dbe":1}',
            '__GPU_TELEMETRY__ {"has_gpu":true,"vram_used_gb":11.0,"vram_total_gb":40.0,"gpu_util_pct":95,"mem_util_pct":86,"power_w":150,"power_limit_w":400,"temp_c":84}',
            '__GPU_TELEMETRY__ {"has_gpu":true,"vram_used_gb":12.0,"vram_total_gb":40.0,"gpu_util_pct":95,"mem_util_pct":86,"power_w":150,"power_limit_w":400,"temp_c":84}',
            '__GPU_TELEMETRY__ {"has_gpu":true,"vram_used_gb":13.0,"vram_total_gb":40.0,"gpu_util_pct":95,"mem_util_pct":86,"power_w":150,"power_limit_w":400,"temp_c":84}',
            '__GPU_TELEMETRY__ {"has_gpu":true,"vram_used_gb":14.0,"vram_total_gb":40.0,"gpu_util_pct":95,"mem_util_pct":86,"power_w":150,"power_limit_w":400,"temp_c":84}',
            '__GPU_TELEMETRY__ {"has_gpu":true,"vram_used_gb":15.0,"vram_total_gb":40.0,"gpu_util_pct":95,"mem_util_pct":86,"power_w":150,"power_limit_w":400,"temp_c":84}',
            "step=1/100 loss=1.40 grad_norm=1.0 entropy=1.20 approx_kl=0.01",
            "step=2/100 loss=1.20 grad_norm=1.1 entropy=0.90 approx_kl=0.012",
            "step=3/100 loss=1.05 grad_norm=1.0 entropy=0.60 approx_kl=0.015",
            "step=4/100 loss=0.95 grad_norm=1.2 entropy=0.30 approx_kl=0.018",
            "step=5/100 loss=0.88 grad_norm=25.0 entropy=0.05 approx_kl=0.082 kv_cache_pct=95.5",
        ]
        for ln in lines:
            hub.feed_line(ln)

        snap = hub.snapshot()
        self.assertNotIn("py", snap["metrics"])
        self.assertIn("training", snap["active_profiles"])
        self.assertIn("rl", snap["active_profiles"])
        self.assertIn("inference", snap["active_profiles"])

        diag_ids = {d["id"] for d in snap["diagnostics"]}
        for expected in (
            "ECC_DBE_CRITICAL",
            "THERMAL_OR_THROTTLE",
            "MEMORY_BOUND",
            "VRAM_LEAK_SUSPECT",
            "GRAD_NORM_SPIKE",
            "RL_KL_SPIKE",
            "RL_ENTROPY_COLLAPSE",
            "KV_CACHE_SATURATED",
        ):
            self.assertIn(expected, diag_ids)

        md = render_markdown_report(snap)
        self.assertIn("1. 是否有卡", md)
        self.assertIn("2. 什么卡", md)
        self.assertIn("3. 运行状态", md)
        self.assertIn("cyscjl/agy-colab-panel", md)

    def test_06_html_csp_safety_and_http_server(self) -> None:
        hub = StudioTelemetryHub(job_name="web-test", profile_arg="all", probe_colab=False)
        sim = DemoWorkloadSimulator(hub)
        sim.populate_initial_history(steps=12)

        html = render_studio_html(hub.snapshot(), live_http=False)
        self.assertIn("cyscjl/agy-colab-panel", html)
        self.assertIn("真假负载叠加图", html)
        # Strict CSP check: zero external script or stylesheet URLs
        self.assertNotIn("<script src=", html)
        self.assertNotIn("<link rel=\"stylesheet\"", html)

        srv = create_http_server(hub, host="127.0.0.1", port=0, refresh_s=4)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with direct_opener.open(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
                st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["job_name"], "web-test")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/action",
                data=json.dumps({"action": "toggle_keepalive", "enable": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with direct_opener.open(req, timeout=5) as resp2:
                st2 = json.loads(resp2.read().decode("utf-8"))
                self.assertFalse(st2["keepalive"]["enabled"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_07_mcp_and_mcp_app_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mcp = ColabStudioMcpServer(data_dir=Path(td))
            mcp.hub.probe_colab = False
            mcp.hub.keepalive.pulse_once = lambda execute_cli=True: mcp.hub.keepalive.status()

            init_res = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
            self.assertEqual(init_res["result"]["serverInfo"]["name"], "colab-studio")

            res_list = mcp.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "resources/list"})
            self.assertEqual(res_list["result"]["resources"][0]["uri"], APP_URI)
            self.assertEqual(res_list["result"]["resources"][0]["mimeType"], "text/html;profile=mcp-app")

            res_read = mcp.handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": APP_URI}})
            self.assertIn("Colab Studio", res_read["result"]["contents"][0]["text"])

            tools_list = mcp.handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})
            open_tool = next(t for t in tools_list["result"]["tools"] if t["name"] == "open_colab_studio")
            entrypoints = open_tool["_meta"]["com.google.antigravity/ui"]["entrypoints"]
            self.assertEqual({e["type"] for e in entrypoints}, {"aux_pane", "global"})

            # Must handle empty `{}` arguments cleanly when launched from side-pane `+` menu
            call_open = mcp.handle_rpc({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "open_colab_studio", "arguments": {"demo_mode": True}},
            })
            self.assertIn("structuredContent", call_open["result"])
            mcp._ensure_demo(False)

    def test_08_single_file_bundler_and_framework_hooks(self) -> None:
        cb = StudioHFTrainerCallback()
        ctrl = object()
        self.assertIs(cb.on_train_begin(None, None, ctrl), ctrl)
        tracker = StudioRLStepTracker(num_envs=2048)
        tracker.mark_rollout_start()
        tracker.mark_rollout_end()

        with tempfile.TemporaryDirectory() as td:
            bundle_py = build_single_file_bundle(Path(td) / "colab_studio_single.py")
            self.assertTrue(bundle_py.exists())
            r = subprocess.run(
                [sys.executable, str(bundle_py), "catalog", "--format", "json"],
                capture_output=True,
                text=True,
                cwd=td,
                timeout=20,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            parsed = json.loads(r.stdout)
            self.assertIn("hardware", parsed["profiles"])

            demo_html = Path(td) / "demo_preview.html"
            r2 = subprocess.run(
                [sys.executable, str(bundle_py), "demo", "--export-only", str(demo_html)],
                capture_output=True,
                text=True,
                cwd=td,
                timeout=20,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertTrue(demo_html.exists())
            self.assertGreater(demo_html.stat().st_size, 25000)

    def test_09_cli_session_parsing_and_regression_fixes(self) -> None:
        from colab_studio.catalog import canonicalize_metric_key
        from colab_studio.cli import main as cli_main

        # 1. Bracketed session names from `colab sessions` must be stripped cleanly
        parsed = ColabAccountAdapter._parse_sessions_output(
            "[s2a-lib-mt-94487] gpu-a100-s-ass1c0 | Hardware: A100 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["name"], "s2a-lib-mt-94487")
        self.assertEqual(parsed[0]["accelerator"], "A100")

        # 2. `clipfrac` alias must resolve without leading-space bug
        self.assertEqual(canonicalize_metric_key("clipfrac"), "clip_fraction")

        # 3. `submit --min-balance` & `--no-drop-on-oom` & `python3 train.py` dry-run
        rc = cli_main([
            "submit",
            "--accelerators", "A100,CPU",
            "--min-balance", "80",
            "--no-drop-on-oom",
            "--dry-run",
            "--", "python3", "train.py", "--epochs", "5",
        ])
        self.assertEqual(rc, 0)

        # 4. Sniper ACQUIRED auto-binds & activates 4m Keep-Alive in hub.snapshot()
        hub = StudioTelemetryHub(job_name="ka-autobind", probe_colab=False)
        hub.keepalive.pulse_once = lambda execute_cli=True: hub.keepalive.status()
        hub.sniper.start_sniper(SniperConfig(candidates=["A100"], auto_keepalive=True), dry_run=True)
        for _ in range(30):
            if hub.sniper.status()["state"] == "ACQUIRED":
                break
            time.sleep(0.05)
        snap = hub.snapshot()
        self.assertTrue(snap["keepalive"]["enabled"])
        self.assertEqual(snap["keepalive"]["target_session"], snap["gpu"]["session_name"])
        hub.keepalive.stop()

    def test_10_deadlock_safety_and_input_validation(self) -> None:
        import http.client
        from colab_studio.cli import main as cli_main
        from colab_studio.server import MAX_ACTION_BODY_BYTES
        from mcp_server.server import ColabStudioMcpServer, MAX_MCP_MESSAGE_BYTES

        # 1. Repeated DualStateKeepAliveScheduler.start() must not self-deadlock (pulse_once mocked to avoid real colab CLI)
        ka = DualStateKeepAliveScheduler(interval_s=30.0)
        ka.pulse_once = lambda execute_cli=True: ka.status()
        try:
            st1 = ka.start("sess-repeat-1")
            self.assertTrue(st1["enabled"])
            st2 = ka.start("sess-repeat-1")
            self.assertTrue(st2["enabled"])
            self.assertEqual(st2["target_session"], "sess-repeat-1")
        finally:
            ka.stop()

        # 2. Repeated SniperAndOrchestrator.start_sniper() while QUEUING must not self-deadlock
        orch = SniperAndOrchestrator()
        orig_loop = orch._sniper_loop
        gate = threading.Event()
        orch._sniper_loop = lambda dry_run=False: gate.wait(timeout=5.0)
        try:
            cfg = SniperConfig(candidates=["A100"], poll_interval_s=30.0)
            s1 = orch.start_sniper(cfg, dry_run=True)
            self.assertEqual(s1["state"], "QUEUING")
            s2 = orch.start_sniper(cfg, dry_run=True)
            self.assertEqual(s2["state"], "QUEUING")
        finally:
            gate.set()
            orch.stop_sniper()
            orch._sniper_loop = orig_loop

        # 3. HTTP POST /api/action validates non-object JSON, bad types, string candidates, and Content-Length cap
        hub = StudioTelemetryHub(job_name="validation-test", probe_colab=False)
        hub.keepalive.pulse_once = lambda execute_cli=True: hub.keepalive.status()
        hub.keepalive.start("sess-http-ka")
        srv = create_http_server(hub, host="127.0.0.1", port=0, refresh_s=2)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            # Enabling already-active keepalive via HTTP must return 200 without hanging
            req_ka = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/action",
                data=json.dumps({"action": "toggle_keepalive", "enable": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with direct_opener.open(req_ka, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertTrue(json.loads(resp.read().decode("utf-8"))["keepalive"]["enabled"])

            # Bad payloads that must all return HTTP 400
            bad_bodies = [
                b"[1, 2, 3]",
                json.dumps({"action": "start_sniper", "min_vram_gb": "not-a-number"}).encode("utf-8"),
                json.dumps({"action": "start_sniper", "candidates": "A100"}).encode("utf-8"),
                json.dumps({"action": "configure_view", "pinned_metrics": [123]}).encode("utf-8"),
                json.dumps({"action": "configure_view", "profiles": [123]}).encode("utf-8"),
            ]
            for raw_body in bad_bodies:
                req_bad = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/action",
                    data=raw_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                    direct_opener.open(req_bad, timeout=5)
                self.assertEqual(ctx_bad.exception.code, 400)
                ctx_bad.exception.close()

            # Oversized Content-Length (> 1 MiB) must return HTTP 413 without allocating/blocking
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.putrequest("POST", "/api/action")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", str(MAX_ACTION_BODY_BYTES + 1))
                conn.endheaders()
                resp_big = conn.getresponse()
                self.assertEqual(resp_big.status, 413)
                resp_big.read()
            finally:
                conn.close()
        finally:
            hub.keepalive.stop()
            srv.shutdown()
            srv.server_close()

        # 4. MCP server: non-dict JSON returns -32600, pinned_metrics clear/preserve, and stdio Content-Length recovery
        with tempfile.TemporaryDirectory() as td:
            mcp = ColabStudioMcpServer(data_dir=Path(td))
            mcp.hub.probe_colab = False
            mcp.hub.keepalive.pulse_once = lambda execute_cli=True: mcp.hub.keepalive.status()

            bad_rpc = mcp.handle_rpc([1, 2, 3])
            self.assertEqual(bad_rpc["error"]["code"], -32600)

            r_pin = mcp.handle_rpc({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "configure_watch_panel", "arguments": {"pinned_metrics": ["loss"]}},
            })
            self.assertEqual(r_pin["result"]["structuredContent"]["pinned_metrics"], ["loss"])

            r_prof_only = mcp.handle_rpc({
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {"name": "configure_watch_panel", "arguments": {"profiles": ["rl"]}},
            })
            self.assertEqual(r_prof_only["result"]["structuredContent"]["pinned_metrics"], ["loss"])

            r_clr = mcp.handle_rpc({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "configure_watch_panel", "arguments": {"pinned_metrics": []}},
            })
            self.assertEqual(r_clr["result"]["structuredContent"]["pinned_metrics"], [])

            # Subprocess stdio framing: malformed Content-Length with extra headers -> recovers on next ping,
            # and oversized Content-Length -> returns -32600 without crashing
            ping_body = json.dumps({"jsonrpc": "2.0", "id": 42, "method": "ping"}).encode("utf-8")
            stdio_in = (
                b"Content-Length: abc\r\nX-Extra-Header: ignored\r\n\r\n"
                + f"Content-Length: {len(ping_body)}\r\n\r\n".encode("ascii")
                + ping_body
                + f"Content-Length: {MAX_MCP_MESSAGE_BYTES + 1}\r\n\r\n".encode("ascii")
            )
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "mcp_server" / "server.py"), "--data-dir", td],
                input=stdio_in,
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
            out_text = proc.stdout.decode("utf-8")
            self.assertIn('"id": 42', out_text)
            self.assertIn("-32600", out_text)

        # 5. CLI `run` with missing binary returns 127 cleanly instead of raising FileNotFoundError
        with tempfile.TemporaryDirectory() as td:
            with unittest.mock.patch.dict(os.environ, {"COLAB_STUDIO_REGISTRY": str(Path(td) / "jobs.json")}):
                rc = cli_main(["run", "--no-colab", "--no-web", "--log-dir", td, "--", "nonexistent_cmd_colab_studio_xyz"])
            self.assertEqual(rc, 127)

    def test_11_empty_sessions_error_and_queuing_clears_stale_gpu(self) -> None:
        from colab_studio.account import AccountSnapshot

        # 1. Real `colab ls` / `colab sessions` error/empty lines must parse to 0 sessions (never `Session: colab`)
        for raw_out in (
            "[colab] Error: No active sessions found. Create one with 'colab new'.\n",
            "[colab] No active sessions found.\n",
            "Error: No active sessions found.\n",
        ):
            self.assertEqual(ColabAccountAdapter._parse_sessions_output(raw_out), [])

        # Mixed output with header/warning and one real session must keep only the real session
        mixed = (
            "[colab] Warning: using cached credentials\n"
            "[s2a-h100-32894] gpu-h100-s-abc123 | Hardware: H100 | Shape: Standard | Variant: GPU\n"
        )
        parsed_mixed = ColabAccountAdapter._parse_sessions_output(mixed)
        self.assertEqual(len(parsed_mixed), 1)
        self.assertEqual(parsed_mixed[0]["name"], "s2a-h100-32894")
        self.assertEqual(parsed_mixed[0]["accelerator"], "H100")

        # 2. Previous stage allocated A100, then Stage 1 enters H100 queuing with 0 active sessions
        hub = StudioTelemetryHub(job_name="phase2-queue-regression", probe_colab=True)
        hub.account_adapter.query_live = lambda timeout_s=15.0: AccountSnapshot(
            tier="PRO+",
            cu_balance=840.37,
            active_sessions=0,
            sessions=[],
            eligible_gpus=["T4", "L4", "A100", "H100", "G4"],
            source="colab_cli",
        )
        log_lines = [
            "[audit-orch 2026-12-07 17:48:07] ================ Stage 6: LIBERO Multi-Task (task_id=1,2 on A100) ================",
            "[audit-orch 2026-12-07 17:50:12] Allocated A100 session 's2a-a100-77889'",
            '__GPU_TELEMETRY__ {"has_gpu":true,"actual_model":"NVIDIA A100-SXM4-40GB","vram_used_gb":14.5,"vram_total_gb":40.0,"gpu_util_pct":82,"power_w":210,"power_limit_w":400}',
            "[audit-orch 2026-12-08 01:36:21] ================ Stage 1: H100 80GB Full Suite ================",
            "[audit-orch 2026-12-08 04:28:14] [Phase2:H100] Alloc round 37/40 | balance=840.37 CU | active=0",
            "[audit-orch 2026-12-08 04:28:14] $ colab new --gpu H100 -s s2a-h100-32894",
            "[audit-orch 2026-12-08 04:31:27] H100 unavailable in round 37: /colab.research.google.com/ once in a browser to accept the Colab Terms of Service. Otherwise, capacity for this runtime may be temporarily unavailable; wait and retry, try another accelerator, or check `colab sessions`.",
        ]
        for ln in log_lines:
            hub.feed_line(ln)

        snap = hub.snapshot(force_colab=True)
        self.assertFalse(snap["gpu"]["has_gpu"])
        self.assertEqual(snap["gpu"]["allocation_state"], "QUEUING")
        self.assertEqual(snap["gpu"]["requested_tier"], "H100")
        self.assertIsNone(snap["gpu"]["actual_model"])
        self.assertIsNone(snap["gpu"]["session_name"])
        self.assertIsNone(snap["gpu"]["vram_total_gb"])
        self.assertEqual(snap["gpu"]["alloc_round"], 37)
        self.assertEqual(snap["gpu"]["alloc_max_rounds"], 40)
        self.assertEqual(snap["account"]["active_sessions"], 0)

        md = render_markdown_report(snap)
        self.assertIn("QUEUING", md)
        self.assertNotIn("ALLOCATED_RUNNING", md)
        self.assertNotIn("NVIDIA A100-SXM4-40GB", md)
        self.assertIn("`未分配` (申请 `H100`)", md)

    def test_12_brief_summary_noise_filter_sections_and_discovery(self) -> None:
        import io
        from contextlib import redirect_stdout
        from colab_studio.cli import main as cli_main
        from colab_studio.collector import build_brief_snapshot, render_brief_report
        from colab_studio.discovery import discover_jobs, register_job, resolve_target_job, unregister_job

        # 1. Noise kv filtering, Stage progress list, compactness & drill-down sections
        hub = StudioTelemetryHub(job_name="s2a-brief-test", probe_colab=False)
        sample_lines = [
            "[audit-orch 2026-12-07 12:29:18] ================ Stage 2: G4 96GB Profile + 20-Min Long ================",
            "indent=2 camera_heights=256 camera_widths=256 version=3.2 s2a_warmup=1 tf_enable_onednn_opts=0",
            "[audit-orch 2026-12-07 13:55:35] ================ Stage 3: A100 40GB LLM NCU + 20-Min Long ================",
            "p99_ms=680.5 obs_age_ms=890 stalls=12",
            "[audit-orch 2026-12-08 01:36:21] ================ Stage 1: H100 80GB Full Suite ================",
            "[audit-orch 2026-12-08 04:28:14] [Phase2:H100] Alloc round 37/40 | balance=840.37 CU | active=0",
            "[audit-orch 2026-12-08 04:31:27] H100 unavailable in round 37: capacity temporarily unavailable",
        ]
        for ln in sample_lines:
            hub.feed_line(ln)
        snap = hub.snapshot()

        brief_md = render_brief_report(snap)
        # Compact low-token budget (~150-250 tokens -> well under 800 chars)
        self.assertLess(len(brief_md), 800)
        self.assertIn("Stage 2", brief_md)
        self.assertIn("Stage 3", brief_md)
        self.assertIn("Stage 1", brief_md)
        self.assertIn("阶段 (2/3)", brief_md)
        self.assertIn("37/40", brief_md)
        # Core catalog metrics kept; noise kv metrics filtered out by default
        self.assertIn("p99_ms=680.5ms", brief_md)
        self.assertIn("obs_age_ms=890ms", brief_md)
        self.assertNotIn("camera_heights", brief_md)
        self.assertNotIn("indent=", brief_md)
        self.assertIn("--all-metrics", brief_md)

        # `--all-metrics` expands filtered keys
        brief_all = render_brief_report(snap, all_metrics=True)
        self.assertIn("camera_heights=", brief_all)
        self.assertIn("indent=", brief_all)

        # Brief JSON omits heavy 400-point series & log_tail unless requested
        brief_json = build_brief_snapshot(snap)
        self.assertNotIn("hw_series", brief_json)
        self.assertNotIn("log_tail", brief_json)
        self.assertGreaterEqual(brief_json["omitted_noise_metrics"], 5)
        self.assertIn("p99_ms", brief_json["metrics"])
        self.assertNotIn("camera_heights", brief_json["metrics"])

        # Drill-down sections: logs, metrics, diagnostics, tail
        md_logs = render_brief_report(snap, section="logs", tail=2)
        self.assertIn("最近日志 (`tail=2`)", md_logs)
        self.assertIn("H100 unavailable in round 37", md_logs)
        md_metrics = render_brief_report(snap, section="metrics")
        self.assertIn("指标详情 (`--section metrics`)", md_metrics)
        self.assertIn("`p99_ms`", md_metrics)
        md_diag = render_brief_report(snap, section="diagnostics")
        self.assertIn("诊断详情 (`--section diagnostics`)", md_diag)

        # 2. Local job registry + process scan + conversation UUID discovery (no real `ps`/`colab` CLI)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg_path = root / "jobs.json"
            log_a = root / "train_alpha.log"
            log_b = root / "orchestrator_phase2_upgrade.log"
            log_a.write_text("\n".join(sample_lines) + "\n", encoding="utf-8")
            log_b.write_text("\n".join(sample_lines) + "\n", encoding="utf-8")

            import os as _os
            register_job(
                job_name="alpha-train",
                log_path=log_a,
                mode="serve",
                host="127.0.0.1",
                port=8765,
                pid=_os.getpid(),
                registry_path=reg_path,
            )
            fake_ps = [
                f"97220 zsh -c python3 -u /tmp/run_phase2_upgrade_suite.py 2>&1 | tee -a {log_b}",
            ]
            # Find by keyword matches process log
            hit_kw = resolve_target_job("phase2", registry_path=reg_path, process_lines=fake_ps)
            self.assertIsNotNone(hit_kw)
            self.assertEqual(Path(hit_kw["log_path"]).resolve(), log_b.resolve())

            # Find by registry job_name
            hit_reg = resolve_target_job("alpha-train", registry_path=reg_path, process_lines=fake_ps)
            self.assertIsNotNone(hit_reg)
            self.assertEqual(Path(hit_reg["log_path"]).resolve(), log_a.resolve())

            # Conversation UUID lookup via brain transcript tail
            conv_id = "2bdfc52c-6aa4-46b5-933d-22010bb2ca13"
            tpath = root / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
            tpath.parent.mkdir(parents=True, exist_ok=True)
            tpath.write_text(
                json.dumps({"content": f"python3 run.py 2>&1 | tee -a {log_b}"}) + "\n",
                encoding="utf-8",
            )
            hit_conv = resolve_target_job(conv_id, registry_path=reg_path, process_lines=[], brain_root=root)
            self.assertIsNotNone(hit_conv)
            self.assertEqual(Path(hit_conv["log_path"]).resolve(), log_b.resolve())

            all_found = discover_jobs(registry_path=reg_path, process_lines=fake_ps)
            self.assertEqual(len(all_found), 2)
            unregister_job(pid=_os.getpid(), registry_path=reg_path)

            # 3. CLI `once --brief` & `status` (using temp registry via COLAB_STUDIO_REGISTRY)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "once", "--no-colab", "--brief", "--log", str(log_b), "--tail", "2",
                ])
            self.assertEqual(rc, 0)
            cli_out = buf.getvalue()
            self.assertIn("阶段 (2/3)", cli_out)
            self.assertIn("最近日志 (`tail=2`)", cli_out)

            # 4. MCP `get_colab_status` with `brief=True` returns compact structuredContent
            mcp = ColabStudioMcpServer(data_dir=root / "mcp_data")
            mcp.hub.probe_colab = False
            res = mcp.handle_rpc({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "get_colab_status",
                    "arguments": {"log_path": str(log_b), "brief": True, "section": "metrics"},
                },
            })
            sc = res["result"]["structuredContent"]
            self.assertNotIn("hw_series", sc)
            self.assertIn("metrics_detail", sc)
            self.assertIn("p99_ms", sc["metrics_detail"])
            self.assertNotIn("camera_heights", sc["metrics_detail"])

    def test_13_review_regression_stage_discovery_cli_mcp(self) -> None:
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from colab_studio.cli import main as cli_main
        from colab_studio.collector import render_brief_report
        from colab_studio.discovery import discover_jobs, parse_process_lines, register_job, resolve_target_job

        # 1. Stage failure (rc=1), SKIPPED, new-stage queuing reset, and Suite COMPLETE! terminal state
        hub = StudioTelemetryHub(job_name="s2a-terminal", probe_colab=False)
        for ln in (
            "[audit-orch 2026-12-08 01:36:21] ================ Stage 1: H100 80GB Full Suite ================",
            "[audit-orch 2026-12-08 04:42:29] [Phase2:H100] Alloc round 40/40 | balance=840.37 CU | active=0",
            "[audit-orch 2026-12-08 04:47:13] WARNING: Stage 1: H100 80GB Full Suite exited with rc=1; continuing to remaining stages",
            "[audit-orch 2026-12-08 04:47:13] ================ Stage 2: Optional Sanity Check ================",
            "[audit-orch 2026-12-08 04:47:13] Stage 2 SKIPPED due to config",
            "[audit-orch 2026-12-08 04:47:13] ================ Stage 7: Local 5-Tier Re-Aggregation ================",
            "[audit-orch 2026-12-08 04:47:13] Phase-2 Pro+ Upgrade Suite COMPLETE!",
        ):
            hub.feed_line(ln)
        snap = hub.snapshot()
        st_by_id = {s["id"]: s["status"] for s in snap["stages"]}
        self.assertEqual(st_by_id["Stage 1"], "FAILED")
        self.assertEqual(st_by_id["Stage 2"], "SKIPPED")
        self.assertEqual(st_by_id["Stage 7"], "DONE")
        self.assertEqual(snap["runtime"]["status"], "COMPLETED")
        self.assertEqual(snap["gpu"]["allocation_state"], "NO_GPU")
        self.assertIsNone(snap["gpu"]["alloc_round"])
        self.assertIsNone(snap["gpu"]["requested_tier"])
        self.assertIsNone(snap["runtime"]["current_task"])

        brief = render_brief_report(snap)
        self.assertIn("阶段 (1/3)", brief)
        self.assertIn("❌ Stage 1", brief)
        self.assertIn("⏭️ Stage 2", brief)
        self.assertIn("✅ Stage 7", brief)
        self.assertNotIn("排队抢卡", brief)

        # 2. Quoted paths, shell redirection (>, >>, &>), and system log filtering
        parsed_ps = parse_process_lines([
            '1001 python3 train.py --log "/tmp/dir with space/run_a.log"',
            "1002 bash -c 'python3 run.py >> /tmp/run_b.log'",
            "1003 python3 run.py &> '/tmp/run_c.log'",
            "1004 /usr/sbin/syslogd --log /var/log/system.log",
            "1005 /System/Library/CoreServices/Finder /Library/Logs/finder.log",
        ], self_pid=999999)
        found_paths = [p["log_path"] for p in parsed_ps]
        self.assertEqual(found_paths, ["/tmp/dir with space/run_a.log", "/tmp/run_b.log", "/tmp/run_c.log"])

        # 3. Short 8-hex UUID prefix lookup (newest mtime wins), alive=False default & merge promotion,
        #    corrupted non-numeric pid tolerance, --tail > 80, CLI flag boundaries, and MCP find miss
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg_path = root / "jobs.json"
            big_log = root / "big_120.log"
            big_log.write_text("\n".join(f"line_{i:03d}" for i in range(1, 121)) + "\n", encoding="utf-8")

            # --tail 100 must NOT be capped at 80
            buf_t = io.StringIO()
            with redirect_stdout(buf_t):
                rc_t = cli_main(["once", "--no-colab", "--brief", "--log", str(big_log), "--tail", "100"])
            self.assertEqual(rc_t, 0)
            out_t = buf_t.getvalue()
            self.assertIn("最近日志 (`tail=100`)", out_t)
            self.assertIn("line_021", out_t)
            self.assertIn("line_120", out_t)

            # CLI flag boundaries: `status --full --tail 2` and `once --tail 2` stay in full report mode
            for argv in (
                ["status", "--no-colab", "--full", "--log", str(big_log), "--tail", "2"],
                ["once", "--no-colab", "--log", str(big_log), "--tail", "2"],
            ):
                buf_f = io.StringIO()
                with redirect_stdout(buf_f):
                    rc_f = cli_main(argv)
                self.assertEqual(rc_f, 0)
                self.assertIn("## ⚡ Colab Studio 实时状态", buf_f.getvalue())
                self.assertIn("最近日志 (`tail=2`)", buf_f.getvalue())

            # Short 8-hex prefix lookup + mtime ordering + alive=False vs merged alive=True
            log_old = root / "old_run.log"
            log_new = root / "new_run.log"
            log_old.write_text("old\n", encoding="utf-8")
            log_new.write_text("new\n", encoding="utf-8")
            dir_old = root / "2bdfc52c-1111-46b5-933d-22010bb2ca13"
            dir_new = root / "2bdfc52c-2222-46b5-933d-22010bb2ca13"
            for d, lp in ((dir_old, log_old), (dir_new, log_new)):
                tp = d / ".system_generated" / "logs" / "transcript.jsonl"
                tp.parent.mkdir(parents=True, exist_ok=True)
                tp.write_text(json.dumps({"content": f"python3 run.py 2>&1 | tee -a {lp}"}) + "\n", encoding="utf-8")
            os.utime(dir_old, (1000, 1000))
            os.utime(dir_new, (2000, 2000))

            hit_short = resolve_target_job("2bdfc52c", registry_path=reg_path, process_lines=[], brain_root=root)
            self.assertIsNotNone(hit_short)
            self.assertEqual(Path(hit_short["log_path"]).resolve(), log_new.resolve())
            self.assertFalse(hit_short["alive"])

            hit_merged = resolve_target_job(
                "2bdfc52c",
                registry_path=reg_path,
                process_lines=[f"43210 python3 run.py 2>&1 | tee -a {log_new}"],
                brain_root=root,
            )
            self.assertIsNotNone(hit_merged)
            self.assertTrue(hit_merged["alive"])

            # Corrupted non-numeric pid & dead pid tolerance in jobs.json
            reg_path.write_text(
                json.dumps({
                    "version": 1,
                    "jobs": [
                        {"job_name": "corrupt", "pid": "not-an-int", "log_path": str(log_old)},
                        {"job_name": "dead", "pid": 99999999, "log_path": str(log_old)},
                        {"job_name": "alive-job", "pid": os.getpid(), "log_path": str(log_new)},
                    ],
                }),
                encoding="utf-8",
            )
            discovered = discover_jobs(registry_path=reg_path, process_lines=[])
            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0]["job_name"], "alive-job")

            # `status --auto` & `status --find <nonexistent>`
            with unittest.mock.patch.dict(os.environ, {"COLAB_STUDIO_REGISTRY": str(reg_path)}):
                with unittest.mock.patch("colab_studio.discovery.scan_running_processes", return_value=[]):
                    buf_auto = io.StringIO()
                    with redirect_stdout(buf_auto):
                        rc_auto = cli_main(["status", "--no-colab", "--auto"])
                    self.assertEqual(rc_auto, 0)
                    self.assertIn("alive-job", buf_auto.getvalue())

                    buf_err = io.StringIO()
                    with redirect_stderr(buf_err):
                        rc_miss = cli_main(["status", "--no-colab", "--find", "nonexistent_xyz_999"])
                    self.assertEqual(rc_miss, 1)
                    self.assertIn("No matching local job/log found", buf_err.getvalue())

                    # MCP `get_colab_status` with unmatched `find` must return isError=True (never fall back)
                    mcp = ColabStudioMcpServer(data_dir=root / "mcp_err_test")
                    mcp.hub.probe_colab = False
                    mcp.hub.log_path = log_new
                    mcp.hub.job_name = "previously-bound"
                    res_miss = mcp.handle_rpc({
                        "jsonrpc": "2.0",
                        "id": 99,
                        "method": "tools/call",
                        "params": {"name": "get_colab_status", "arguments": {"find": "nonexistent_xyz_999"}},
                    })
                    self.assertTrue(res_miss["result"].get("isError"))
                    self.assertIn("nonexistent_xyz_999", res_miss["result"]["content"][0]["text"])


class TestLedgerAndAnalytics(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._root = Path(self._tmpdir.name)
        self._ledger = self._root / "allocation_history.jsonl"
        self._env_patch = unittest.mock.patch.dict(
            os.environ,
            {
                "COLAB_STUDIO_REGISTRY": str(self._root / "jobs.json"),
                "COLAB_STUDIO_LEDGER": str(self._ledger),
            },
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_01_schema_validation_corrupt_tolerance_and_concurrent_writes(self) -> None:
        from colab_studio.ledger import (
            LEDGER_SCHEMA_VERSION,
            build_allocation_event,
            default_ledger_path,
            read_ledger,
            record_allocation_event,
        )

        self.assertEqual(default_ledger_path(), self._ledger)

        # Invalid enum / timezone checks
        with self.assertRaises(ValueError):
            build_allocation_event(requested_tier="G4", outcome="bad_outcome")
        with self.assertRaises(ValueError):
            build_allocation_event(requested_tier="G4", outcome="success", strategy="invalid_strat")
        with self.assertRaises(ValueError):
            build_allocation_event(requested_tier="G4", outcome="success", source="invalid_src")

        # Seed corrupt lines (blank, truncated JSON, non-dict JSON, naive ts_utc)
        self._ledger.write_text(
            "\n"
            "{truncated json\n"
            "[1, 2, 3]\n"
            '{"schema_version":1,"event_id":"aaaaaaaaaaaaaaaaaaaaaaaa","ts_utc":"2026-12-08T05:00:00"}\n',
            encoding="utf-8",
        )

        # Concurrent multi-thread writes in the exact same second must all persist with unique event_ids
        errors = []

        def _worker(idx: int) -> None:
            try:
                record_allocation_event(
                    requested_tier="G4",
                    allocated_tier="G4" if idx % 2 == 0 else None,
                    outcome="success" if idx % 2 == 0 else "unavailable",
                    source="sniper",
                    strategy="conservative",
                    ts_utc="2026-12-08T09:45:43Z",
                    duration_sec=12.5,
                    round_num=idx + 1,
                    session_id=f"sess-{idx}",
                    note=f"worker-{idx}",
                )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(errors, [])

        recs, corrupt = read_ledger()
        self.assertEqual(corrupt, 3)  # truncated, list, naive ts_utc (blank ignored)
        self.assertEqual(len(recs), 12)
        eids = {r["event_id"] for r in recs}
        self.assertEqual(len(eids), 12)

        required_keys = {
            "schema_version", "event_id", "ts_utc", "source", "strategy",
            "requested_tier", "allocated_tier", "allocated_vram_gb", "outcome",
            "duration_sec", "round", "session_id", "note",
        }
        for r in recs:
            self.assertEqual(set(r.keys()), required_keys)
            self.assertEqual(r["schema_version"], LEDGER_SCHEMA_VERSION)
            self.assertEqual(len(r["event_id"]), 24)
            self.assertTrue(r["ts_utc"].endswith("Z"))
            if r["outcome"] == "success":
                self.assertEqual(r["allocated_tier"], "G4")
                self.assertEqual(r["allocated_vram_gb"], 96.0)
            else:
                self.assertIsNone(r["allocated_tier"])
                self.assertIsNone(r["allocated_vram_gb"])

    def test_02_import_log_idempotent_dedup_and_source_tz(self) -> None:
        from colab_studio.ledger import import_log_file, read_ledger

        log_file = self._root / "orchestrator_phase2_upgrade.log"
        initial_lines = [
            "[audit-orch 2026-12-07 05:08:09] [Phase2:H100] Alloc round 1/40 | balance=940.65 CU | active=0",
            "[audit-orch 2026-12-07 05:08:09] $ colab new --gpu H100 -s s2a-h100-48889",
            "[audit-orch 2026-12-07 05:11:23] H100 unavailable in round 1: capacity temporarily unavailable",
            "[audit-orch 2026-12-07 05:12:55] [Phase2:G4] Alloc round 2/40 | balance=940.65 CU | active=0",
            "[audit-orch 2026-12-07 05:12:55] $ colab new --gpu G4 -s s2a-g4-49175",
            "[audit-orch 2026-12-07 05:13:10] G4 unavailable in round 2: HTTP 429 Too Many Requests",
            "[audit-orch 2026-12-07 11:14:38] [Phase2:G4] Alloc round 38/40 | balance=940.65 CU | active=0",
            "[audit-orch 2026-12-07 11:14:38] $ colab new --gpu G4 -s s2a-g4-up-70878",
            "[audit-orch 2026-12-07 11:16:13] Allocated G4 session 's2a-g4-up-70878' successfully.",
        ]
        log_file.write_text("\n".join(initial_lines) + "\n", encoding="utf-8")

        # Import #1 with explicit source_tz=America/Los_Angeles (PST = UTC-8 in Dec)
        r1 = import_log_file(log_file, source_tz="America/Los_Angeles")
        self.assertEqual(r1["parsed"], 3)
        self.assertEqual(r1["written"], 3)
        self.assertEqual(r1["skipped_duplicate"], 0)

        recs, _ = read_ledger()
        self.assertEqual(len(recs), 3)
        # 2026-12-07 05:11:23 PST -> 2026-12-07T13:11:23Z
        self.assertEqual(recs[0]["ts_utc"], "2026-12-07T13:11:23Z")
        self.assertEqual(recs[0]["requested_tier"], "H100")
        self.assertEqual(recs[0]["outcome"], "unavailable")
        self.assertEqual(recs[0]["duration_sec"], 194.0)
        self.assertEqual(recs[0]["session_id"], "s2a-h100-48889")
        self.assertEqual(recs[0]["round"], 1)

        self.assertEqual(recs[1]["outcome"], "rate_limited_429")
        self.assertEqual(recs[1]["duration_sec"], 15.0)

        self.assertEqual(recs[2]["ts_utc"], "2026-12-07T19:16:13Z")
        self.assertEqual(recs[2]["outcome"], "success")
        self.assertEqual(recs[2]["allocated_tier"], "G4")
        self.assertEqual(recs[2]["allocated_vram_gb"], 96.0)
        self.assertEqual(recs[2]["duration_sec"], 95.0)
        self.assertEqual(recs[2]["round"], 38)

        # Import #2 (exact same file -> 0 written, 3 skipped)
        r2 = import_log_file(log_file, source_tz="America/Los_Angeles")
        self.assertEqual(r2["parsed"], 3)
        self.assertEqual(r2["written"], 0)
        self.assertEqual(r2["skipped_duplicate"], 3)

        # Append one new event with explicit UTC offset -> Import #3 writes only the 1 new record
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write("[audit-orch 2026-12-08T01:00:00+08:00] Allocated A100 session 's2a-a100-99999' successfully.\n")
        r3 = import_log_file(log_file, source_tz="America/Los_Angeles")
        self.assertEqual(r3["parsed"], 4)
        self.assertEqual(r3["written"], 1)
        self.assertEqual(r3["skipped_duplicate"], 3)

        recs_after, _ = read_ledger()
        self.assertEqual(len(recs_after), 4)
        # Explicit +08:00 must NOT be overwritten by --source-tz America/Los_Angeles
        self.assertEqual(recs_after[-1]["ts_utc"], "2026-12-07T17:00:00Z")

        # Invalid source_tz must raise ValueError
        with self.assertRaises(ValueError):
            import_log_file(log_file, source_tz="Mars/Olympus")

    def test_03_analytics_dst_cold_start_low_sample_and_regimes(self) -> None:
        import datetime as _dt
        from colab_studio.ledger import (
            analyze_allocation_history,
            record_allocation_event,
            render_analytics_markdown,
        )

        # 1. Cold start on empty ledger (zero division safety)
        empty = analyze_allocation_history(timezone_name="America/New_York", min_samples=3)
        self.assertEqual(empty["summary"]["attempts"], 0)
        self.assertIsNone(empty["summary"]["success_rate_pct"])
        self.assertEqual(empty["recommended_windows"], [])
        self.assertIsNotNone(empty["cold_start_note"])
        self.assertEqual(empty["current_hour_advice"]["regime"], "insufficient_data")

        # Invalid timezone raises ValueError
        with self.assertRaises(ValueError):
            analyze_allocation_history(timezone_name="Mars/Olympus")

        # 2. Seed records testing DST (EST winter UTC-5 vs EDT summer UTC-4), weekday vs weekend,
        #    low-sample protection (1/1 = 100% at NY 06:00 must NOT be recommended when min_samples=3),
        #    and golden window (3/4 = 75% at NY 03:00).
        seed = [
            # NY 03:00 EST (Mon 2026-01-05 08:00Z) - 3 success + 1 unavailable -> 75% golden
            ("2026-01-05T08:05:00Z", "G4", "success", "conservative", 40.0),
            ("2026-01-06T08:10:00Z", "G4", "success", "time_aware", 35.0),
            ("2026-07-06T07:15:00Z", "G4", "success", "time_aware", 30.0),  # EDT UTC-4 -> also NY 03:15!
            ("2026-01-07T08:20:00Z", "G4", "unavailable", "conservative", 180.0),
            # NY 06:00 EST (Sat 2026-01-10 11:00Z) - only 1 attempt, 100% -> must be filtered out by min_samples=3
            ("2026-01-10T11:05:00Z", "G4", "success", "hedged_burst", 20.0),
            # NY 14:00 EST (Sat 2026-01-10 19:00Z) - 3 attempts, 2 rate_limited_429 -> 66.7% 429 avoid/rate_limited
            ("2026-01-10T19:05:00Z", "G4", "rate_limited_429", "hedged_burst", 5.0),
            ("2026-01-10T19:10:00Z", "G4", "rate_limited_429", "hedged_burst", 5.0),
            ("2026-01-10T19:15:00Z", "G4", "unavailable", "conservative", 180.0),
            # Another tier H100 (should be excluded when filtering tier="G4")
            ("2026-01-05T08:30:00Z", "H100", "unavailable", "strict_target", 190.0),
        ]
        for ts, tier, out, strat, dur in seed:
            record_allocation_event(
                requested_tier=tier,
                allocated_tier=tier if out == "success" else None,
                outcome=out,
                source="sniper",
                strategy=strat,
                ts_utc=ts,
                duration_sec=dur,
            )

        rep = analyze_allocation_history(
            timezone_name="America/New_York",
            tier="G4",
            min_samples=3,
            now_utc=_dt.datetime(2026, 1, 8, 8, 30, tzinfo=_dt.timezone.utc),  # NY 03:30 EST
        )
        self.assertEqual(rep["summary"]["attempts"], 8)
        self.assertEqual(rep["summary"]["success"], 4)
        self.assertEqual(rep["summary"]["success_rate_pct"], 50.0)
        # Only NY 03:00 (4 samples, including summer EDT record!) qualifies as recommended window; 06:00 (1 sample) does NOT
        self.assertEqual([w["hour"] for w in rep["recommended_windows"]], [3])
        self.assertEqual(rep["recommended_windows"][0]["attempts"], 4)
        self.assertEqual(rep["recommended_windows"][0]["success_rate_pct"], 75.0)
        self.assertEqual(rep["hourly"][6]["sufficient_samples"], False)
        self.assertEqual(rep["hourly"][6]["confidence"], "low")
        # Weekday (4 attempts, 75%) vs Weekend (4 attempts, 25%)
        self.assertEqual(rep["weekday_vs_weekend"]["weekday"]["attempts"], 4)
        self.assertEqual(rep["weekday_vs_weekend"]["weekday"]["success_rate_pct"], 75.0)
        self.assertEqual(rep["weekday_vs_weekend"]["weekend"]["attempts"], 4)
        self.assertEqual(rep["weekday_vs_weekend"]["weekend"]["success_rate_pct"], 25.0)
        # Current hour advice at NY 03:30 -> golden (35s)
        self.assertEqual(rep["current_hour_advice"]["regime"], "golden")
        self.assertEqual(rep["current_hour_advice"]["recommended_poll_interval_s"], 35.0)

        # At NY 14:30 EST -> rate_limited regime
        rep_rl = analyze_allocation_history(
            timezone_name="America/New_York",
            tier="G4",
            min_samples=3,
            now_utc=_dt.datetime(2026, 1, 8, 19, 30, tzinfo=_dt.timezone.utc),
        )
        self.assertEqual(rep_rl["current_hour_advice"]["regime"], "rate_limited")
        self.assertGreaterEqual(rep_rl["current_hour_advice"]["recommended_poll_interval_s"], 180.0)

        md = render_analytics_markdown(rep)
        self.assertIn("America/New_York", md)
        self.assertIn("03:00", md)
        self.assertIn("工作日 vs 周末", md)
        self.assertIn("按策略对比", md)


class TestSniperStrategiesAndConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._root = Path(self._tmpdir.name)
        self._ledger = self._root / "allocation_history.jsonl"
        self._env_patch = unittest.mock.patch.dict(
            os.environ,
            {
                "COLAB_STUDIO_REGISTRY": str(self._root / "jobs.json"),
                "COLAB_STUDIO_LEDGER": str(self._ledger),
            },
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmpdir.cleanup()

    @staticmethod
    def _empty_account():
        from colab_studio.account import AccountSnapshot
        return AccountSnapshot(
            tier="PRO+",
            cu_balance=500.0,
            active_sessions=0,
            sessions=[],
            eligible_gpus=["H100", "G4", "A100", "L4", "T4"],
            source="colab_cli",
        )

    def test_01_conservative_adopt_existing_and_per_tier_cooldown(self) -> None:
        from colab_studio.account import AccountSnapshot
        from colab_studio.ledger import read_ledger

        # Part A: Adopt existing active session instead of opening a duplicate
        acquired_events = []
        orch = SniperAndOrchestrator(
            on_acquired=lambda sess, tier, ka: acquired_events.append((sess, tier, ka)),
            ledger_path=self._ledger,
        )
        orch.account_adapter.query_live = lambda timeout_s=15.0: AccountSnapshot(
            tier="PRO+",
            cu_balance=420.0,
            active_sessions=1,
            sessions=[{"name": "existing-g4-777", "accelerator": "G4", "raw": ""}],
            eligible_gpus=["H100", "G4", "A100"],
            source="colab_cli",
        )
        new_calls = []
        orch._run_subprocess = lambda argv, **kw: (
            new_calls.append(list(argv)) or subprocess.CompletedProcess(argv, 0, "", "")
        )
        orch.start_sniper(SniperConfig(candidates=["H100", "G4"], strategy="conservative", poll_interval_s=0.05))
        if orch._thread is not None:
            orch._thread.join(timeout=3.0)
        st = orch.status()
        self.assertEqual(st["state"], "ACQUIRED")
        self.assertEqual(st["acquired_session"], "existing-g4-777")
        self.assertEqual(st["acquired_tier"], "G4")
        self.assertEqual(new_calls, [])  # Never called `colab new`!
        self.assertEqual(acquired_events, [("existing-g4-777", "G4", True)])

        # Part B: Per-tier cooldown after consecutive failures + immediate keepalive trigger on Hub
        hub = StudioTelemetryHub(job_name="ka-immediate", probe_colab=False, ledger_path=self._ledger)
        hub.keepalive.pulse_once = lambda execute_cli=True: hub.keepalive.status()
        hub.sniper.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()
        tried_tiers = []

        def _fake_sub(argv, **kw):
            if argv[:2] == ["colab", "new"]:
                tier = argv[argv.index("--gpu") + 1]
                tried_tiers.append(tier)
                if tier == "H100":
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 capacity unavailable")
                if tier == "G4":
                    # Round 1 hits 429 so A100 isn't failed yet; Round 2 hits 503; Round 3 still 503
                    if tried_tiers.count("G4") == 1:
                        return subprocess.CompletedProcess(argv, 1, "", "HTTP 429 Too Many Requests")
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 capacity unavailable")
                if tier == "A100":
                    # Round 2 fails once; Round 3 succeeds (while H100 is in cooldown!)
                    if tried_tiers.count("A100") >= 2:
                        return subprocess.CompletedProcess(argv, 0, "Session READY", "")
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 capacity unavailable")
            return subprocess.CompletedProcess(argv, 0, "", "")

        hub.sniper._run_subprocess = _fake_sub
        try:
            hub.sniper.start_sniper(
                SniperConfig(
                    candidates=["H100", "G4", "A100"],
                    strategy="conservative",
                    poll_interval_s=0.05,
                    jitter_ratio=0.0,
                    cooldown_fail_threshold=2,
                    cooldown_rounds=2,
                    max_rounds=5,
                )
            )
            if hub.sniper._thread is not None:
                hub.sniper._thread.join(timeout=5.0)
            self.assertEqual(hub.sniper.status()["state"], "ACQUIRED")
            self.assertEqual(hub.sniper.status()["acquired_tier"], "A100")
            # H100 failed twice (rounds 1 & 2) -> entered cooldown for round 3, so H100 was skipped in round 3!
            self.assertEqual(tried_tiers.count("H100"), 2)
            self.assertEqual(tried_tiers.count("A100"), 2)
            # Keep-alive was triggered immediately by callback WITHOUT calling hub.snapshot()!
            self.assertTrue(hub.keepalive.status()["enabled"])
            self.assertEqual(hub.keepalive.status()["target_session"], hub.sniper.status()["acquired_session"])
        finally:
            hub.keepalive.stop()
            hub.sniper.stop_sniper()

        recs, _ = read_ledger(self._ledger)
        self.assertTrue(any(r["outcome"] == "success" and r["requested_tier"] == "A100" for r in recs))
        self.assertTrue(any(r["outcome"] == "unavailable" and r["requested_tier"] == "H100" for r in recs))

    def test_02_strict_target_downgrade_rejection_and_idle_autostop(self) -> None:
        from colab_studio.ledger import read_ledger

        orch = SniperAndOrchestrator(ledger_path=self._ledger, is_session_busy_fn=lambda: False)
        orch.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()
        stop_calls = []
        attempt_idx = {"n": 0}

        def _fake_sub(argv, **kw):
            if argv[:2] == ["colab", "new"]:
                attempt_idx["n"] += 1
                return subprocess.CompletedProcess(argv, 0, "Session READY", "")
            if argv[:2] == ["colab", "exec"]:
                # Attempt 1 silently downgraded to T4 (15GB); Attempt 2 gives real G4 (96GB)
                if attempt_idx["n"] == 1:
                    return subprocess.CompletedProcess(argv, 0, "Tesla T4, 15360\n", "")
                return subprocess.CompletedProcess(argv, 0, "NVIDIA RTX PRO 6000 Blackwell, 98304\n", "")
            if argv[:2] == ["colab", "stop"]:
                stop_calls.append(argv[argv.index("-s") + 1])
                return subprocess.CompletedProcess(argv, 0, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        orch._run_subprocess = _fake_sub
        try:
            orch.start_sniper(
                SniperConfig(
                    candidates=["G4"],
                    min_vram_gb=80.0,
                    strategy="strict_target",
                    poll_interval_s=0.05,
                    jitter_ratio=0.0,
                    max_rounds=3,
                    idle_auto_stop_min=0.003,  # ~0.18s idle triggers auto-stop hook!
                )
            )
            acquired_sess = None
            for _ in range(80):
                st = orch.status()
                if st["state"] == "ACQUIRED":
                    acquired_sess = st["acquired_session"]
                    break
                time.sleep(0.02)
            self.assertIsNotNone(acquired_sess)
            # First downgraded session must already have been stopped
            self.assertEqual(len(stop_calls), 1)

            # Wait briefly for idle_auto_stop_min hook to release the idle G4 session
            for _ in range(80):
                if len(stop_calls) >= 2:
                    break
                time.sleep(0.02)
            self.assertIn(acquired_sess, stop_calls)
            self.assertEqual(orch.status()["state"], "STOPPED")
        finally:
            orch.stop_sniper()

        recs, _ = read_ledger(self._ledger)
        outcomes = [r["outcome"] for r in recs]
        self.assertIn("downgraded_rejected", outcomes)
        self.assertIn("success", outcomes)
        rej = next(r for r in recs if r["outcome"] == "downgraded_rejected")
        self.assertEqual(rej["requested_tier"], "G4")
        self.assertEqual(rej["allocated_tier"], "T4")

    def test_03_hedged_burst_concurrency_cap_double_win_late_release_and_stop(self) -> None:
        from colab_studio.ledger import read_ledger

        # 1. Hard cap <= 2 cannot be bypassed
        cfg_cap = SniperConfig(candidates=["H100", "G4", "A100", "L4"], strategy="hedged_burst", hedged_concurrency=9)
        self.assertEqual(cfg_cap.hedged_concurrency, 2)

        # 2. Double-win + late arrival: H100 wins immediately, G4 finishes 0.15s later -> G4 MUST be stopped & logged hedged_released
        orch = SniperAndOrchestrator(ledger_path=self._ledger)
        orch.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()
        late_release_gate = threading.Event()
        stopped_sessions = []
        created_sessions = {}
        active_inflight = {"cur": 0, "max": 0}
        inflight_lock = threading.Lock()

        def _fake_double_win(argv, **kw):
            if argv[:2] == ["colab", "new"]:
                tier = argv[argv.index("--gpu") + 1]
                sess = argv[argv.index("-s") + 1]
                with inflight_lock:
                    created_sessions[tier] = sess
                    active_inflight["cur"] += 1
                    active_inflight["max"] = max(active_inflight["max"], active_inflight["cur"])
                try:
                    if tier == "G4":
                        late_release_gate.wait(timeout=2.0)
                    return subprocess.CompletedProcess(argv, 0, "Session READY", "")
                finally:
                    with inflight_lock:
                        active_inflight["cur"] -= 1
            if argv[:2] == ["colab", "stop"]:
                stopped_sessions.append(argv[argv.index("-s") + 1])
                return subprocess.CompletedProcess(argv, 0, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        orch._run_subprocess = _fake_double_win
        try:
            orch.start_sniper(
                SniperConfig(
                    candidates=["H100", "G4", "A100"],
                    strategy="hedged_burst",
                    hedged_concurrency=4,  # clamped to 2
                    poll_interval_s=0.05,
                    max_rounds=2,
                )
            )
            for _ in range(80):
                if orch.status()["state"] == "ACQUIRED":
                    break
                time.sleep(0.02)
            self.assertEqual(orch.status()["state"], "ACQUIRED")
            self.assertEqual(orch.status()["acquired_tier"], "H100")
            # Now release the late-arriving G4 worker!
            late_release_gate.set()
            for _ in range(80):
                if created_sessions.get("G4") in stopped_sessions:
                    break
                time.sleep(0.02)
            self.assertLessEqual(active_inflight["max"], 2)
            self.assertIn(created_sessions["G4"], stopped_sessions)
            self.assertNotIn(created_sessions["H100"], stopped_sessions)
        finally:
            late_release_gate.set()
            orch.stop_sniper()

        recs, _ = read_ledger(self._ledger)
        self.assertTrue(any(r["outcome"] == "success" and r["requested_tier"] == "H100" for r in recs))
        self.assertTrue(any(r["outcome"] == "hedged_released" and r["requested_tier"] == "G4" for r in recs))

        # 3. stop_sniper() called while BOTH hedged branches are in flight -> BOTH new sessions released!
        orch2 = SniperAndOrchestrator(ledger_path=self._ledger)
        orch2.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()
        both_started = threading.Barrier(3, timeout=3.0)
        unblock_workers = threading.Event()
        stopped2 = []
        created2 = []

        def _fake_post_stop(argv, **kw):
            if argv[:2] == ["colab", "new"]:
                sess = argv[argv.index("-s") + 1]
                created2.append(sess)
                both_started.wait()
                unblock_workers.wait(timeout=3.0)
                return subprocess.CompletedProcess(argv, 0, "Session READY", "")
            if argv[:2] == ["colab", "stop"]:
                stopped2.append(argv[argv.index("-s") + 1])
                return subprocess.CompletedProcess(argv, 0, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        orch2._run_subprocess = _fake_post_stop
        orch2.start_sniper(SniperConfig(candidates=["H100", "G4"], strategy="hedged_burst", poll_interval_s=0.05))
        both_started.wait()
        # Trigger stop_sniper on a helper thread so we unblock workers immediately after _stop_ev is set
        stop_th = threading.Thread(target=orch2.stop_sniper, kwargs={"release_session": False})
        stop_th.start()
        for _ in range(50):
            if orch2._stop_ev.is_set():
                break
            time.sleep(0.01)
        unblock_workers.set()
        stop_th.join(timeout=3.0)
        self.assertEqual(orch2.status()["state"], "STOPPED")
        self.assertEqual(set(stopped2), set(created2))
        self.assertEqual(len(stopped2), 2)
        recs_stop, _ = read_ledger(self._ledger)
        stop_evs = [r for r in recs_stop if r.get("session_id") in set(created2)]
        self.assertEqual(len(stop_evs), 2)
        self.assertTrue(all(r["outcome"] == "cancelled" for r in stop_evs))

    def test_04_hedged_429_downgrade_event_wait_interrupt_max_rounds_zero_and_time_aware(self) -> None:
        import datetime as _dt
        from colab_studio.ledger import read_ledger, record_allocation_event

        # 1. Hedged burst 429 -> immediate persistent downgrade to conservative
        orch = SniperAndOrchestrator(ledger_path=self._ledger)
        orch.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()
        round_calls = {"n": 0}

        def _fake_429(argv, **kw):
            if argv[:2] == ["colab", "new"]:
                round_calls["n"] += 1
                if round_calls["n"] <= 2:
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 429 Too Many Requests")
                return subprocess.CompletedProcess(argv, 0, "Session READY", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        orch._run_subprocess = _fake_429
        try:
            orch.start_sniper(
                SniperConfig(
                    candidates=["H100", "G4"],
                    strategy="hedged_burst",
                    poll_interval_s=0.05,
                    jitter_ratio=0.0,
                    max_rounds=4,
                )
            )
            if orch._thread is not None:
                orch._thread.join(timeout=5.0)
            st = orch.status()
            self.assertEqual(st["state"], "ACQUIRED")
            self.assertEqual(st["strategy"], "conservative")
            self.assertEqual(st["strategy_downgraded_from"], "hedged_burst")
            self.assertIn("429", st["strategy_downgrade_reason"])
        finally:
            orch.stop_sniper()

        recs, _ = read_ledger(self._ledger)
        self.assertTrue(any(r["outcome"] == "rate_limited_429" and r["strategy"] == "hedged_burst" for r in recs))
        self.assertTrue(any(r["outcome"] == "success" and r["strategy"] == "conservative" for r in recs))

        # 2. max_rounds=0 infinite mode + time_aware automatic transition to cold-regime long sleep + instant Event.wait interrupt
        inf_ledger = self._root / "inf_time_aware.jsonl"
        orch_inf = SniperAndOrchestrator(ledger_path=inf_ledger)
        orch_inf.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()
        calls_inf = {"n": 0}
        entered_wait = threading.Event()

        def _fake_unavail(argv, **kw):
            calls_inf["n"] += 1
            if calls_inf["n"] >= 3:
                entered_wait.set()
            return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 capacity unavailable")

        orch_inf._run_subprocess = _fake_unavail
        orch_inf.start_sniper(
            SniperConfig(
                candidates=["H100"],
                strategy="time_aware",
                poll_interval_s=0.05,
                jitter_ratio=0.0,
                max_rounds=0,
                min_samples=3,
                ledger_path=inf_ledger,
            )
        )
        self.assertTrue(entered_wait.wait(timeout=3.0))
        # After 3 unavailable attempts in current hour, time_aware enters cold regime (~300s wait)
        for _ in range(40):
            if orch_inf.status()["time_regime"] == "cold":
                break
            time.sleep(0.02)
        self.assertGreaterEqual(orch_inf.status()["current_round"], 3)
        self.assertEqual(orch_inf.status()["time_regime"], "cold")
        self.assertGreaterEqual(orch_inf.status()["last_poll_interval_s"], 180.0)
        # stop_sniper() MUST wake Event.wait(300s) immediately (< 0.8s)!
        t0 = time.monotonic()
        orch_inf.stop_sniper()
        self.assertLess(time.monotonic() - t0, 0.8)
        self.assertEqual(orch_inf.status()["state"], "STOPPED")

        # 3. time_aware pacing: cold window -> >= 180s, golden window -> 30-45s, insufficient -> fallback
        # Pin records strictly inside the current UTC hour (avoid top-of-hour boundary flakiness!)
        now_utc = _dt.datetime.now(_dt.timezone.utc)
        hour_mid = now_utc.replace(minute=0, second=10, microsecond=0)
        ta_ledger_cold = self._root / "ta_cold.jsonl"
        for i in range(4):
            record_allocation_event(
                requested_tier="H100",
                outcome="unavailable",
                ts_utc=hour_mid + _dt.timedelta(seconds=i),
                ledger_path=ta_ledger_cold,
            )
        orch_ta = SniperAndOrchestrator(ledger_path=ta_ledger_cold)
        cfg_ta = SniperConfig(
            candidates=["H100"],
            strategy="time_aware",
            poll_interval_s=60.0,
            jitter_ratio=0.0,
            min_samples=3,
            ledger_path=ta_ledger_cold,
        )
        wait_cold, reg_cold = orch_ta._compute_round_wait_s(cfg_ta, "time_aware", ["H100"])
        self.assertEqual(reg_cold, "cold")
        self.assertGreaterEqual(wait_cold, 180.0)
        self.assertLessEqual(wait_cold, 480.0)

        ta_ledger_gold = self._root / "ta_gold.jsonl"
        for i in range(4):
            record_allocation_event(
                requested_tier="G4",
                allocated_tier="G4",
                outcome="success",
                ts_utc=hour_mid + _dt.timedelta(seconds=i),
                ledger_path=ta_ledger_gold,
            )
        cfg_gold = SniperConfig(
            candidates=["G4"],
            strategy="time_aware",
            poll_interval_s=90.0,
            jitter_ratio=0.0,
            min_samples=3,
            ledger_path=ta_ledger_gold,
        )
        wait_gold, reg_gold = orch_ta._compute_round_wait_s(cfg_gold, "time_aware", ["G4"])
        self.assertEqual(reg_gold, "golden")
        self.assertGreaterEqual(wait_gold, 30.0)
        self.assertLessEqual(wait_gold, 45.0)

        ta_ledger_empty = self._root / "ta_empty.jsonl"
        cfg_empty = SniperConfig(
            candidates=["G4"],
            strategy="time_aware",
            poll_interval_s=55.0,
            jitter_ratio=0.0,
            min_samples=3,
            ledger_path=ta_ledger_empty,
        )
        wait_fb, reg_fb = orch_ta._compute_round_wait_s(cfg_empty, "time_aware", ["G4"])
        self.assertEqual(reg_fb, "insufficient_data")
        self.assertEqual(wait_fb, 55.0)

    def test_05_log_monitor_and_submit_write_to_ledger(self) -> None:
        from colab_studio.cli import main as cli_main
        from colab_studio.ledger import read_ledger

        # 1. External --log monitoring records allocation events with source='log_monitor'
        mon_ledger = self._root / "mon_ledger.jsonl"
        hub = StudioTelemetryHub(job_name="ext-mon", probe_colab=False, ledger_path=mon_ledger)
        for ln in (
            "[audit-orch 2026-12-07 11:14:38] [Phase2:G4] Alloc round 38/40 | balance=940.65 CU | active=0",
            "[audit-orch 2026-12-07 11:14:38] $ colab new --gpu G4 -s s2a-g4-up-70878",
            "[audit-orch 2026-12-07 11:16:13] Allocated G4 session 's2a-g4-up-70878' successfully.",
        ):
            hub.feed_line(ln)
        # Re-feeding same lines must be idempotent (no duplicate)
        for ln in (
            "[audit-orch 2026-12-07 11:14:38] [Phase2:G4] Alloc round 38/40 | balance=940.65 CU | active=0",
            "[audit-orch 2026-12-07 11:14:38] $ colab new --gpu G4 -s s2a-g4-up-70878",
            "[audit-orch 2026-12-07 11:16:13] Allocated G4 session 's2a-g4-up-70878' successfully.",
        ):
            hub.feed_line(ln)
        recs_mon, _ = read_ledger(mon_ledger)
        self.assertEqual(len(recs_mon), 1)
        self.assertEqual(recs_mon[0]["source"], "log_monitor")
        self.assertEqual(recs_mon[0]["requested_tier"], "G4")
        self.assertEqual(recs_mon[0]["outcome"], "success")

        # 2. Mocked `colab-studio submit` records attempts with source='submit'
        sub_calls = {"n": 0}

        def _fake_submit_run(argv, **kw):
            if argv[:2] == ["colab", "run"]:
                sub_calls["n"] += 1
                if sub_calls["n"] == 1:
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 capacity unavailable")
                return subprocess.CompletedProcess(argv, 0, "done\n", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with unittest.mock.patch("colab_studio.cli.subprocess.run", side_effect=_fake_submit_run):
            with unittest.mock.patch(
                "colab_studio.cli.ColabAccountAdapter.query_live",
                return_value=self._empty_account(),
            ):
                rc = cli_main([
                    "submit",
                    "--accelerators", "H100,G4",
                    "--max-rounds", "1",
                    "--interval", "0.05",
                    "--", "train.py",
                ])
        self.assertEqual(rc, 0)
        recs_sub, _ = read_ledger(self._ledger)
        self.assertEqual(len(recs_sub), 2)
        self.assertEqual([r["source"] for r in recs_sub], ["submit", "submit"])
        self.assertEqual([r["outcome"] for r in recs_sub], ["unavailable", "success"])
        self.assertEqual([r["requested_tier"] for r in recs_sub], ["H100", "G4"])


class TestCliHttpMcpUiIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._root = Path(self._tmpdir.name)
        self._ledger = self._root / "allocation_history.jsonl"
        self._env_patch = unittest.mock.patch.dict(
            os.environ,
            {
                "COLAB_STUDIO_REGISTRY": str(self._root / "jobs.json"),
                "COLAB_STUDIO_LEDGER": str(self._ledger),
            },
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_01_cli_import_record_stats_and_sniper_flags(self) -> None:
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from colab_studio.cli import main as cli_main

        log_path = self._root / "sample_orch.log"
        log_path.write_text(
            "\n".join([
                "[audit-orch 2026-12-07 05:08:09] [Phase2:H100] Alloc round 1/40 | balance=940.65 CU | active=0",
                "[audit-orch 2026-12-07 05:08:09] $ colab new --gpu H100 -s s2a-h100-10001",
                "[audit-orch 2026-12-07 05:11:23] H100 unavailable in round 1: capacity unavailable",
                "[audit-orch 2026-12-07 11:14:38] [Phase2:G4] Alloc round 1/40 | balance=940.65 CU | active=0",
                "[audit-orch 2026-12-07 11:14:38] $ colab new --gpu G4 -s s2a-g4-10002",
                "[audit-orch 2026-12-07 11:16:13] Allocated G4 session 's2a-g4-10002' successfully.",
            ]) + "\n",
            encoding="utf-8",
        )

        # 1. import-log #1 & #2 (idempotent)
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = cli_main([
                "import-log", str(log_path),
                "--ledger", str(self._ledger),
                "--source-tz", "America/Los_Angeles",
                "--format", "json",
            ])
        self.assertEqual(rc1, 0)
        res1 = json.loads(buf1.getvalue())
        self.assertEqual(res1["written"], 2)
        self.assertEqual(res1["skipped_duplicate"], 0)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main([
                "import-log", str(log_path),
                "--ledger", str(self._ledger),
                "--source-tz", "America/Los_Angeles",
                "--format", "json",
            ])
        self.assertEqual(rc2, 0)
        res2 = json.loads(buf2.getvalue())
        self.assertEqual(res2["written"], 0)
        self.assertEqual(res2["skipped_duplicate"], 2)

        # 2. record
        buf_rec = io.StringIO()
        with redirect_stdout(buf_rec):
            rc_rec = cli_main([
                "record",
                "--tier", "G4",
                "--allocated-tier", "G4",
                "--outcome", "success",
                "--strategy", "time_aware",
                "--ts", "2026-12-07T19:20:00Z",
                "--duration", "42.5",
                "--ledger", str(self._ledger),
                "--format", "json",
            ])
        self.assertEqual(rc_rec, 0)
        rec_out = json.loads(buf_rec.getvalue())
        self.assertEqual(rec_out["written"], 1)
        self.assertEqual(rec_out["event"]["source"], "manual")

        # 3. stats (markdown & json)
        buf_st = io.StringIO()
        with redirect_stdout(buf_st):
            rc_st = cli_main([
                "stats",
                "--ledger", str(self._ledger),
                "--tz", "America/New_York",
                "--tier", "G4",
                "--format", "json",
            ])
        self.assertEqual(rc_st, 0)
        st_json = json.loads(buf_st.getvalue())
        self.assertEqual(st_json["timezone"], "America/New_York")
        self.assertEqual(st_json["summary"]["attempts"], 2)
        self.assertEqual(st_json["summary"]["success"], 2)

        buf_md = io.StringIO()
        with redirect_stdout(buf_md):
            rc_md = cli_main(["stats", "--ledger", str(self._ledger), "--tz", "America/New_York"])
        self.assertEqual(rc_md, 0)
        self.assertIn("America/New_York", buf_md.getvalue())

        # 4. Invalid timezone / missing file -> non-zero exit code with clear stderr
        buf_err = io.StringIO()
        with redirect_stderr(buf_err):
            rc_bad_tz = cli_main(["stats", "--ledger", str(self._ledger), "--tz", "Mars/Olympus"])
        self.assertNotEqual(rc_bad_tz, 0)
        self.assertIn("Mars/Olympus", buf_err.getvalue())

        buf_err2 = io.StringIO()
        with redirect_stderr(buf_err2):
            rc_miss = cli_main(["import-log", str(self._root / "missing.log"), "--ledger", str(self._ledger)])
        self.assertNotEqual(rc_miss, 0)

        # 5. sniper dry-run with strategy & --max-rounds 0
        buf_sn = io.StringIO()
        with redirect_stdout(buf_sn):
            rc_sn = cli_main([
                "sniper",
                "--accelerators", "G4,A100",
                "--strategy", "strict_target",
                "--tz", "America/New_York",
                "--max-rounds", "0",
                "--ledger", str(self._ledger),
                "--dry-run",
            ])
        self.assertEqual(rc_sn, 0)
        sn_out = json.loads(buf_sn.getvalue())
        self.assertEqual(sn_out["state"], "ACQUIRED")
        self.assertEqual(sn_out["strategy"], "strict_target")
        self.assertEqual(sn_out["max_rounds"], 0)

    def test_02_http_mcp_validation_analytics_and_ui_rendering(self) -> None:
        from colab_studio.ledger import record_allocation_event

        record_allocation_event(
            requested_tier="G4",
            allocated_tier="G4",
            outcome="success",
            strategy="time_aware",
            ts_utc="2026-12-07T08:10:00Z",
            duration_sec=32.0,
            ledger_path=self._ledger,
        )

        # 1. HTTP /api/analytics & /api/action boundary validation
        hub = StudioTelemetryHub(job_name="http-strat-test", probe_colab=False, ledger_path=self._ledger)
        hub.keepalive.pulse_once = lambda execute_cli=True: hub.keepalive.status()
        srv = create_http_server(hub, host="127.0.0.1", port=0, refresh_s=2)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"http://127.0.0.1:{port}/api/analytics?tz=America/New_York&tier=G4", timeout=5) as r:
                self.assertEqual(r.status, 200)
                an = json.loads(r.read().decode("utf-8"))
                self.assertEqual(an["timezone"], "America/New_York")
                self.assertEqual(an["summary"]["success"], 1)

            # Invalid timezone on GET /api/analytics -> HTTP 400
            with self.assertRaises(urllib.error.HTTPError) as ctx_tz:
                opener.open(f"http://127.0.0.1:{port}/api/analytics?tz=Mars/Olympus", timeout=5)
            self.assertEqual(ctx_tz.exception.code, 400)
            ctx_tz.exception.close()

            # Bad start_sniper payloads -> HTTP 400
            bad_payloads = [
                {"action": "start_sniper", "strategy": "multi_account_spoof"},
                {"action": "start_sniper", "timezone": "Mars/Olympus"},
                {"action": "start_sniper", "max_rounds": -1},
                {"action": "start_sniper", "max_rounds": True},
                {"action": "start_sniper", "min_vram_gb": True},
                {"action": "start_sniper", "candidates": []},
                {"action": "configure_analytics", "timezone": "Mars/Olympus"},
            ]
            for body in bad_payloads:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/action",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                    opener.open(req, timeout=5)
                self.assertEqual(ctx_bad.exception.code, 400, f"Expected 400 for {body}")
                ctx_bad.exception.close()

            # Valid start_sniper with hedged_burst + dry_run clamps concurrency <= 2
            req_ok = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/action",
                data=json.dumps({
                    "action": "start_sniper",
                    "strategy": "hedged_burst",
                    "hedged_concurrency": 10,
                    "max_rounds": 0,
                    "timezone": "America/New_York",
                    "candidates": ["H100", "G4"],
                    "dry_run": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_ok, timeout=5) as r_ok:
                self.assertEqual(r_ok.status, 200)
                st_ok = json.loads(r_ok.read().decode("utf-8"))
                self.assertEqual(st_ok["sniper"]["hedged_concurrency"], 2)
                self.assertEqual(st_ok["sniper"]["max_rounds"], 0)
        finally:
            hub.sniper.stop_sniper()
            hub.keepalive.stop()
            srv.shutdown()
            srv.server_close()

        # 2. MCP `get_allocation_analytics` & invalid param JSON-RPC -32602
        mcp = ColabStudioMcpServer(data_dir=self._root / "mcp_data")
        mcp.hub.probe_colab = False
        tools = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
        tool_names = {t["name"] for t in tools}
        self.assertIn("get_allocation_analytics", tool_names)

        res_an = mcp.handle_rpc({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "get_allocation_analytics",
                "arguments": {"timezone": "America/New_York", "tier": "G4", "format": "markdown"},
            },
        })
        self.assertEqual(res_an["result"]["structuredContent"]["summary"]["success"], 1)
        self.assertIn("America/New_York", res_an["result"]["content"][0]["text"])

        res_bad_tz = mcp.handle_rpc({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "get_allocation_analytics",
                "arguments": {"timezone": "Mars/Olympus"},
            },
        })
        self.assertEqual(res_bad_tz["error"]["code"], -32602)

        res_bad_strat = mcp.handle_rpc({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "manage_sniper_and_keepalive",
                "arguments": {"action": "start_sniper", "strategy": "not_a_strategy"},
            },
        })
        self.assertEqual(res_bad_strat["error"]["code"], -32602)

        # 3. Rendered HTML contains 「抢卡规律」 Tab, 4 strategies, hedged_burst warning, zero external CDN
        html = render_studio_html(hub.snapshot(), live_http=False)
        self.assertIn("tab-analytics", html)
        self.assertIn("抢卡规律", html)
        for s_name in ("conservative", "time_aware", "strict_target", "hedged_burst"):
            self.assertIn(s_name, html)
        self.assertIn("中风险", html)
        self.assertIn("429", html)
        self.assertNotIn("<script src=", html)
        self.assertNotIn('<link rel="stylesheet"', html)


class TestReviewHardeningRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._root = Path(self._tmpdir.name)
        self._ledger = self._root / "allocation_history.jsonl"
        self._env_patch = unittest.mock.patch.dict(
            os.environ,
            {
                "COLAB_STUDIO_REGISTRY": str(self._root / "jobs.json"),
                "COLAB_STUDIO_LEDGER": str(self._ledger),
            },
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmpdir.cleanup()

    @staticmethod
    def _empty_account():
        from colab_studio.account import AccountSnapshot
        return AccountSnapshot(
            tier="PRO+",
            cu_balance=500.0,
            active_sessions=0,
            sessions=[],
            eligible_gpus=["H100", "G4", "A100", "L4", "T4"],
            source="colab_cli",
        )

    def test_01_p0_stop_and_restart_blocks_old_thread_resurrection(self) -> None:
        from colab_studio.ledger import read_ledger

        orch = SniperAndOrchestrator(ledger_path=self._ledger)
        orch.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()

        run1_entered = threading.Event()
        run1_release = threading.Event()
        stopped_sessions = []
        sess_by_call = []

        def _fake_sub(argv, **kw):
            if argv[:2] == ["colab", "new"]:
                sess = argv[argv.index("-s") + 1]
                sess_by_call.append(sess)
                if len(sess_by_call) == 1:
                    # Run #1 hangs inside colab new while user stops and restarts Run #2
                    run1_entered.set()
                    run1_release.wait(timeout=4.0)
                    return subprocess.CompletedProcess(argv, 0, "Session READY", "")
                # Run #2 succeeds quickly
                return subprocess.CompletedProcess(argv, 0, "Session READY", "")
            if argv[:2] == ["colab", "stop"]:
                stopped_sessions.append(argv[argv.index("-s") + 1])
                return subprocess.CompletedProcess(argv, 0, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        orch._run_subprocess = _fake_sub
        try:
            # Start Run #1
            orch.start_sniper(SniperConfig(candidates=["H100"], strategy="conservative", poll_interval_s=0.05))
            self.assertTrue(run1_entered.wait(timeout=2.0))
            run1_thread = orch._thread

            # Stop Run #1 (while Run #1 is still blocked inside colab new)
            stop_th = threading.Thread(target=orch.stop_sniper, kwargs={"release_session": False})
            stop_th.start()
            # Wait briefly so stop_sniper sets Run #1's Event and marks STOPPED before join times out?
            # Even better: simulate immediate restart right after stop_sniper sets state=STOPPED!
            for _ in range(50):
                if orch.status()["state"] == "STOPPED":
                    break
                time.sleep(0.01)

            # Start Run #2 immediately (mints a NEW Event, NEVER clears Run #1's Event!)
            orch.start_sniper(SniperConfig(candidates=["G4"], strategy="conservative", poll_interval_s=0.05))
            run2_thread = orch._thread
            if run2_thread is not None:
                run2_thread.join(timeout=3.0)
            st_run2 = orch.status()
            self.assertEqual(st_run2["state"], "ACQUIRED")
            self.assertEqual(st_run2["acquired_tier"], "G4")
            run2_sess = st_run2["acquired_session"]

            # Now unblock lingering Run #1 thread so it returns rc=0 late!
            run1_release.set()
            if run1_thread is not None:
                run1_thread.join(timeout=3.0)
            stop_th.join(timeout=3.0)

            # Run #1 MUST NOT overwrite Run #2's session, and MUST have stopped its own stale session!
            self.assertEqual(orch.status()["state"], "ACQUIRED")
            self.assertEqual(orch.status()["acquired_session"], run2_sess)
            self.assertIn(sess_by_call[0], stopped_sessions)
            self.assertNotIn(run2_sess, stopped_sessions)
            # Run #1 did NOT spin up additional rounds after restart
            self.assertEqual(len(sess_by_call), 2)
        finally:
            run1_release.set()
            orch.stop_sniper()

        recs, _ = read_ledger(self._ledger)
        self.assertTrue(any(r["session_id"] == sess_by_call[0] and r["outcome"] == "cancelled" for r in recs))
        self.assertTrue(any(r["session_id"] == run2_sess and r["outcome"] == "success" for r in recs))

    def test_02_p1_1_strict_target_fail_closed_and_session_name_isolation(self) -> None:
        from colab_studio.ledger import read_ledger

        # 1. account._parse_sessions_output must NOT be spoofed by session names like `studio-h100-...`
        parsed_t4 = ColabAccountAdapter._parse_sessions_output(
            "[studio-h100-99999] gpu-t4-s-abc | Hardware: T4 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(parsed_t4[0]["accelerator"], "T4")

        parsed_cpu = ColabAccountAdapter._parse_sessions_output(
            "[studio-h100-88888] cpu-s-xyz | Hardware: CPU | Shape: High-RAM | Variant: CPU\n"
        )
        self.assertEqual(parsed_cpu[0]["accelerator"], "CPU")

        parsed_no_hw = ColabAccountAdapter._parse_sessions_output(
            "[studio-h100-77777] unknown-runtime-id\n"
        )
        self.assertIsNone(parsed_no_hw[0]["accelerator"])

        # 2. strict_target fail-closed when nvidia-smi & sessions cannot verify real GPU (even if stdout mentions session name `studio-h100-...`)
        orch = SniperAndOrchestrator(ledger_path=self._ledger)
        orch.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()
        stopped = []

        def _fake_unverified(argv, **kw):
            if argv[:2] == ["colab", "new"]:
                sess = argv[argv.index("-s") + 1]
                return subprocess.CompletedProcess(argv, 0, f"Created session {sess} READY", "")
            if argv[:2] == ["colab", "exec"]:
                return subprocess.CompletedProcess(argv, 1, "", "nvidia-smi: command not found")
            if argv[:2] == ["colab", "stop"]:
                stopped.append(argv[argv.index("-s") + 1])
                return subprocess.CompletedProcess(argv, 0, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        orch._run_subprocess = _fake_unverified
        # Speed up the 1.5s retry wait in test by mocking _probe_nvidia_smi_once? Actually test real _verify_allocated_hardware
        # with an event whose wait is instant, OR verify directly:
        fast_ev = threading.Event()
        orig_wait = fast_ev.wait
        fast_ev.wait = lambda timeout=None: orig_wait(0.01)  # type: ignore[assignment]
        t_v, v_v = orch._verify_allocated_hardware(
            "studio-h100-55555", "H100", "Created session studio-h100-55555 READY", {}, run_ev=fast_ev
        )
        self.assertIsNone(t_v)
        self.assertIsNone(v_v)

        # Also test full strict_target loop rejects unverified session, stops it, and logs downgraded_rejected
        orch._verify_allocated_hardware = lambda s, rt, out, env, run_ev=None: (None, None)
        orch.start_sniper(
            SniperConfig(candidates=["H100"], min_vram_gb=80.0, strategy="strict_target", poll_interval_s=0.05, max_rounds=1)
        )
        if orch._thread is not None:
            orch._thread.join(timeout=3.0)
        self.assertEqual(orch.status()["state"], "STOPPED")
        self.assertEqual(len(stopped), 1)
        recs, _ = read_ledger(self._ledger)
        self.assertEqual(recs[-1]["outcome"], "downgraded_rejected")

        # 3. Measured VRAM floor check in _is_hardware_acceptable_strict (e.g. reported 15GB < 80*0.85 -> rejected!)
        self.assertFalse(orch._is_hardware_acceptable_strict("G4", 15.0, ["G4"], 80.0))
        self.assertTrue(orch._is_hardware_acceptable_strict("L4", 22.03, ["L4"], 24.0))
        self.assertFalse(orch._is_hardware_acceptable_strict(None, 96.0, ["G4"], 80.0))

    def test_03_p1_2_local_iana_dst_import_idempotency(self) -> None:
        from colab_studio.ledger import import_log_file, parse_timestamp_to_utc, read_ledger

        log_dst = self._root / "dst_span.log"
        log_dst.write_text(
            "\n".join([
                # Winter (PST = UTC-8): 2026-01-15 10:00:00 -> 2026-01-15T18:00:00Z
                "[audit-orch 2026-01-15 10:00:00] Allocated G4 session 'dst-winter-1' successfully.",
                # Summer (PDT = UTC-7): 2026-07-15 10:00:00 -> 2026-07-15T17:00:00Z
                "[audit-orch 2026-07-15 10:00:00] Allocated G4 session 'dst-summer-2' successfully.",
            ]) + "\n",
            encoding="utf-8",
        )
        with unittest.mock.patch.dict(os.environ, {"TZ": "America/Los_Angeles"}):
            r1 = import_log_file(log_dst, ledger_path=self._ledger)
            self.assertEqual(r1["source_tz"], "America/Los_Angeles")
            self.assertEqual(r1["written"], 2)
            # Re-import must be 100% idempotent
            r2 = import_log_file(log_dst, ledger_path=self._ledger)
            self.assertEqual(r2["written"], 0)
            self.assertEqual(r2["skipped_duplicate"], 2)

            recs, _ = read_ledger(self._ledger)
            self.assertEqual(recs[0]["ts_utc"], "2026-01-15T18:00:00Z")
            self.assertEqual(recs[1]["ts_utc"], "2026-07-15T17:00:00Z")

        # When detect_local_iana_zone() returns None, fallback still uses date-specific dt.astimezone()
        with unittest.mock.patch("colab_studio.ledger.detect_local_iana_zone", return_value=None):
            dt_u = parse_timestamp_to_utc("2026-07-15 10:00:00")
            self.assertIsNotNone(dt_u.tzinfo)

    def test_04_p1_3_hedged_serial_tail_429_downgrade_and_p2_2_timeout_cleanup(self) -> None:
        from colab_studio.ledger import read_ledger

        orch = SniperAndOrchestrator(ledger_path=self._ledger)
        orch.account_adapter.query_live = lambda timeout_s=15.0: self._empty_account()
        calls = []
        stopped = []

        def _fake_tail_429(argv, **kw):
            if argv[:2] == ["colab", "new"]:
                tier = argv[argv.index("--gpu") + 1]
                calls.append(tier)
                if len(calls) <= 2:
                    # Top-2 burst (H100, G4) unavailable
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 capacity unavailable")
                if len(calls) == 3:
                    # Serial tail (A100) hits HTTP 429 -> must downgrade hedged_burst -> conservative!
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 429 Too Many Requests")
                # Round 2 single-lane conservative: H100 times out (P2-2 triggers stop!), then G4 succeeds
                if tier == "H100":
                    raise subprocess.TimeoutExpired(argv, 180)
                return subprocess.CompletedProcess(argv, 0, "Session READY", "")
            if argv[:2] == ["colab", "stop"]:
                stopped.append(argv[argv.index("-s") + 1])
                return subprocess.CompletedProcess(argv, 0, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        orch._run_subprocess = _fake_tail_429
        try:
            orch.start_sniper(
                SniperConfig(
                    candidates=["H100", "G4", "A100"],
                    strategy="hedged_burst",
                    poll_interval_s=0.05,
                    jitter_ratio=0.0,
                    max_rounds=3,
                )
            )
            if orch._thread is not None:
                orch._thread.join(timeout=4.0)
            st = orch.status()
            self.assertEqual(st["state"], "ACQUIRED")
            self.assertEqual(st["acquired_tier"], "G4")
            self.assertEqual(st["strategy"], "conservative")
            self.assertEqual(st["strategy_downgraded_from"], "hedged_burst")
            # P2-2: TimeoutExpired on H100 sent best-effort `colab stop`
            self.assertEqual(len(stopped), 1)
        finally:
            orch.stop_sniper()

        recs, _ = read_ledger(self._ledger)
        self.assertTrue(any(r["requested_tier"] == "A100" and r["outcome"] == "rate_limited_429" and r["strategy"] == "hedged_burst" for r in recs))
        self.assertTrue(any(r["requested_tier"] == "G4" and r["outcome"] == "success" and r["strategy"] == "conservative" for r in recs))

    def test_05_p1_4_hedged_released_denominator_and_window_mutex(self) -> None:
        import datetime as _dt
        from colab_studio.ledger import analyze_allocation_history, record_allocation_event

        # NY 10:00 EST (2026-01-08 15:00Z): 2 success, 1 unavailable, 1 rate_limited_429 (25.0%),
        # plus 2 hedged_released and 1 cancelled (both excluded from attempts denominator!)
        rows = [
            ("2026-01-08T15:01:00Z", "G4", "success"),
            ("2026-01-08T15:02:00Z", "G4", "success"),
            ("2026-01-08T15:03:00Z", "G4", "unavailable"),
            ("2026-01-08T15:04:00Z", "G4", "rate_limited_429"),
            ("2026-01-08T15:05:00Z", "G4", "hedged_released"),
            ("2026-01-08T15:06:00Z", "G4", "hedged_released"),
            ("2026-01-08T15:07:00Z", "G4", "cancelled"),
        ]
        for ts, tier, out in rows:
            record_allocation_event(
                requested_tier=tier,
                allocated_tier=tier if out in ("success", "hedged_released") else None,
                outcome=out,
                strategy="hedged_burst",
                ts_utc=ts,
                ledger_path=self._ledger,
            )
        rep = analyze_allocation_history(
            ledger_path=self._ledger,
            timezone_name="America/New_York",
            min_samples=3,
            now_utc=_dt.datetime(2026, 1, 8, 15, 30, tzinfo=_dt.timezone.utc),
        )
        self.assertEqual(rep["summary"]["attempts"], 4)
        self.assertEqual(rep["summary"]["hedged_released"], 2)
        self.assertEqual(rep["summary"]["cancelled"], 1)
        self.assertEqual(rep["summary"]["success_rate_pct"], 50.0)
        self.assertEqual(rep["summary"]["rate_limit_429_pct"], 25.0)
        # 25.0% 429 rate -> strictly in avoid_windows, MUST NOT appear in recommended_windows or best_hours
        self.assertEqual([w["hour"] for w in rep["avoid_windows"]], [10])
        self.assertEqual(rep["recommended_windows"], [])
        self.assertEqual(rep["by_tier"][0]["best_hours"], [])

    def test_06_p1_5_skip_unknown_cpu_session_and_p1_6_dry_run_isolation(self) -> None:
        from colab_studio.account import AccountSnapshot

        # P1-5: Unknown/CPU active session must NOT be mis-adopted as G4
        orch = SniperAndOrchestrator(ledger_path=self._ledger)
        orch.account_adapter.query_live = lambda timeout_s=15.0: AccountSnapshot(
            tier="PRO+",
            cu_balance=400.0,
            active_sessions=1,
            sessions=[{"name": "mystery-cpu-sess", "accelerator": None, "raw": ""}],
            eligible_gpus=["G4", "A100"],
            source="colab_cli",
        )
        new_called = []
        orch._run_subprocess = lambda argv, **kw: (
            new_called.append(list(argv)) or subprocess.CompletedProcess(argv, 0, "Session READY", "")
        )
        orch.start_sniper(SniperConfig(candidates=["G4", "A100"], min_vram_gb=24.0, strategy="conservative", poll_interval_s=0.05))
        if orch._thread is not None:
            orch._thread.join(timeout=3.0)
        self.assertEqual(orch.status()["state"], "ACQUIRED")
        self.assertNotEqual(orch.status()["acquired_session"], "mystery-cpu-sess")
        self.assertEqual(len(new_called), 1)
        self.assertIn("G4", new_called[0])

        # P1-6: dry_run=True must NOT start idle_auto_stop watcher or invoke real colab CLI
        hub = StudioTelemetryHub(job_name="dry-iso", probe_colab=False, ledger_path=self._ledger)
        try:
            with unittest.mock.patch("subprocess.run", side_effect=AssertionError("real subprocess.run called in dry_run!")):
                hub.sniper.start_sniper(
                    SniperConfig(
                        candidates=["G4"],
                        strategy="strict_target",
                        auto_keepalive=True,
                        idle_auto_stop_min=0.001,
                    ),
                    dry_run=True,
                )
                if hub.sniper._thread is not None:
                    hub.sniper._thread.join(timeout=3.0)
                time.sleep(0.05)
                self.assertEqual(hub.sniper.status()["state"], "ACQUIRED")
                self.assertIsNone(hub.sniper._idle_watch_thread)
                self.assertTrue(hub.keepalive.status()["enabled"])
                self.assertFalse(hub.keepalive._execute_cli)
        finally:
            hub.keepalive.stop()
            hub.sniper.stop_sniper()

    def test_07_p2_regex_infinity_rounds_validation_escape_and_cache(self) -> None:
        from colab_studio.collector import render_brief_report, render_markdown_report
        from colab_studio.ledger import parse_log_allocation_events, record_allocation_event
        from colab_studio.server import dispatch_studio_action

        # P2-3: parse new sniper log format with `1/∞ [time_aware]:`
        evs = parse_log_allocation_events([
            "[sniper 2026-12-08T05:00:00Z] Round 1/∞ [time_aware]: 尝试申请 G4 (96.0GB) -> studio-g4-12345",
            "[sniper 2026-12-08T05:00:45Z] Allocated G4 session 'studio-g4-12345' successfully!",
        ])
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0]["round"], 1)
        self.assertEqual(evs[0]["session_id"], "studio-g4-12345")
        self.assertEqual(evs[0]["duration_sec"], 45.0)

        # P2-4: alloc_max_rounds == 0 renders as `∞`, never `/0`
        snap_inf = {
            "job_name": "inf-test",
            "active_profiles": ["colab"],
            "gpu": {"allocation_state": "QUEUING", "has_gpu": False, "requested_tier": "H100", "alloc_round": 7, "alloc_max_rounds": 0},
            "account": {"tier": "PRO+", "cu_balance": 500.0, "active_sessions": 0},
            "runtime": {"status": "RUNNING", "heartbeat_health": "LIVE"},
            "keepalive": {"enabled": False},
        }
        md_full = render_markdown_report(snap_inf)
        md_brief = render_brief_report(snap_inf)
        self.assertIn("7/∞", md_full)
        self.assertNotIn("7/0", md_full)
        self.assertIn("7/∞", md_brief)
        self.assertNotIn("7/0", md_brief)

        # P2-5: empty action & empty filtered candidates rejected with ValueError
        hub = StudioTelemetryHub(job_name="p2-val", probe_colab=False, ledger_path=self._ledger)
        with self.assertRaises(ValueError):
            dispatch_studio_action(hub, "", {})
        with self.assertRaises(ValueError):
            dispatch_studio_action(hub, "start_sniper", {"candidates": ["T4"], "min_vram_gb": 80})

        # P2-5: hover_cards.js escapes single quotes and backslashes
        hc_js = (REPO_ROOT / "colab_studio" / "ui" / "hover_cards.js").read_text(encoding="utf-8")
        self.assertIn("&#39;", hc_js)
        self.assertIn("&#92;", hc_js)

        # P2-6: get_analytics caches repeated reads and invalidates when ledger changes
        a1 = hub.get_analytics()
        a2 = hub.get_analytics()
        self.assertIs(a1, a2)
        record_allocation_event(requested_tier="G4", allocated_tier="G4", outcome="success", ledger_path=self._ledger)
        a3 = hub.get_analytics()
        self.assertIsNot(a1, a3)
        self.assertEqual(a3["summary"]["success"], 1)


if __name__ == "__main__":
    unittest.main()
