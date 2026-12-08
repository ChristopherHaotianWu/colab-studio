#!/usr/bin/env python3
"""
Colab Studio Unified Command-Line Interface (`colab-studio`).

Subcommands:
  - `catalog` : Print modular profiles & 33+ metric definitions (JSON or Markdown)
  - `demo`    : Launch instant simulated GPU/Training/RL stream at :8765 (no GPU needed!)
  - `run`     : Zero-code wrapper around ANY command + live Web Observatory
  - `serve`   : Attach live Web Observatory (:8765) to an existing log / Colab session
  - `watch`   : Live terminal dashboard (ANSI + ASCII sparklines + diagnostics)
  - `once`    : Single structured Markdown or JSON snapshot (+ `--brief` / `--export-html`)
  - `status`  : Agent-friendly low-token summary with local job auto-discovery (`--auto` / `--find`)
  - `sniper`  : Background auto-queue GPU polling with 429 backoff & 4m Keep-Alive
  - `submit`  : Multi-tier fault-tolerant job submitter with `--drop-on-oom` escalation
  - `bundle`  : Compile portable single-file `dist/colab_studio_single.py`
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

from .account import ColabAccountAdapter, build_subprocess_env
from .bundler import build_single_file_bundle
from .catalog import ACCELERATOR_SPECS, load_custom_catalog, render_catalog_output
from .collector import (
    StudioTelemetryHub,
    build_brief_snapshot,
    render_brief_report,
    render_markdown_report,
)
from .demo import DemoWorkloadSimulator
from .discovery import register_job, resolve_target_job, unregister_job
from .ledger import (
    DEFAULT_ANALYTICS_TZ,
    DEFAULT_MIN_SAMPLES,
    VALID_OUTCOMES,
    VALID_SOURCES,
    VALID_STRATEGIES,
    analyze_allocation_history,
    import_log_file,
    record_allocation_event,
    render_analytics_markdown,
)
from .orchestrator import (
    SNIPER_STRATEGIES,
    SniperConfig,
    classify_failure,
    drop_tiers_up_to_vram,
    filter_and_order_candidates,
    parse_tier_profiles,
)
from .server import create_http_server
from .ui.renderer import render_studio_html


def _add_common_obs_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--name", default=None, help="Display name for this job")
    p.add_argument("--log", type=Path, default=None, help="Log file to tail incrementally")
    p.add_argument("--auto", action="store_true", help="Auto-discover active local job/log from registry & processes")
    p.add_argument("--find", default=None, help="Find active local job/log by keyword, job name, PID, or conversation ID")
    p.add_argument("--status-json", type=Path, default=None, help="Optional status.json to merge")
    p.add_argument("--bridge-json", type=Path, default=None, help="Optional agy-colab-panel bridge.json path to sync")
    p.add_argument("--live-dir", type=Path, default=None, help="Optional directory to persist status.json & STATUS.md")
    p.add_argument("--ledger", type=Path, default=None, help="Optional allocation_history.jsonl path override")
    p.add_argument("--custom-catalog", type=Path, default=None, help="Optional JSON file defining custom metrics")
    p.add_argument("--profile", default="auto", help="Profiles: auto,all,colab,hardware,training,inference,rl")
    p.add_argument("--metrics", default="", help="Optional comma-separated metric keys to pin")
    p.add_argument("--proxy", default=None, help="Optional HTTP/HTTPS/SOCKS5 proxy URL")
    p.add_argument("--no-colab", action="store_true", help="Disable live `colab` CLI account/session polling")
    p.add_argument("--probe-gpu", action="store_true", help="Run lightweight piggyback `nvidia-smi` on active Colab session")
    p.add_argument("--probe-local-hw", action="store_true", help="Poll local machine `nvidia-smi`")
    p.add_argument("--colab-interval", type=float, default=25.0, help="Seconds between Colab CLI checks")


def _apply_discovery_to_args(args: argparse.Namespace, *, default_auto: bool = False) -> bool:
    if getattr(args, "log", None):
        return True
    query = getattr(args, "find", None)
    want_auto = bool(getattr(args, "auto", False) or default_auto)
    if not query and not want_auto:
        return True
    hit = resolve_target_job(query=query)
    if hit and hit.get("log_path"):
        args.log = Path(hit["log_path"])
        if not getattr(args, "name", None):
            args.name = hit.get("job_name") or args.log.stem
        return True
    if query:
        print(f"[colab-studio] No matching local job/log found for query: {query}", file=sys.stderr)
        return False
    return True


def _build_hub_from_args(args: argparse.Namespace, default_name: str = "colab-studio") -> StudioTelemetryHub:
    job_name = args.name or (args.log.stem if getattr(args, "log", None) else default_name)
    pinned = [m.strip() for m in getattr(args, "metrics", "").split(",") if m.strip()]
    return StudioTelemetryHub(
        job_name=job_name,
        log_path=getattr(args, "log", None),
        status_json_path=getattr(args, "status_json", None),
        bridge_path=getattr(args, "bridge_json", None),
        live_dir=getattr(args, "live_dir", None),
        profile_arg=getattr(args, "profile", "auto"),
        selected_metrics=pinned,
        custom_catalog=load_custom_catalog(getattr(args, "custom_catalog", None)),
        probe_colab=not getattr(args, "no_colab", False),
        probe_remote_gpu=getattr(args, "probe_gpu", False),
        probe_local_hw=getattr(args, "probe_local_hw", False),
        colab_poll_interval_s=getattr(args, "colab_interval", 25.0),
        proxy_url=getattr(args, "proxy", None),
        ledger_path=getattr(args, "ledger", None),
    )


def _cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: specify a command after `--`, e.g.: colab-studio run -- python3 train.py", file=sys.stderr)
        return 2

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    job_name = args.name or Path(cmd[0]).stem
    if not args.log:
        args.log = log_dir / f"{job_name}_{ts}.log"

    hub = _build_hub_from_args(args, default_name=job_name)
    hub.attach_command(" ".join(cmd))
    register_job(
        job_name=job_name,
        log_path=args.log,
        mode="run",
        command=" ".join(cmd),
        host=None if args.no_web else args.host,
        port=None if args.no_web else args.port,
    )

    srv = None
    srv_started = False
    try:
        if not args.no_web:
            srv = create_http_server(hub, host=args.host, port=args.port, refresh_s=args.refresh)
            srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_th.start()
            srv_started = True
            print(f"[colab-studio] Live Observatory running at http://{args.host}:{args.port}/ | log={args.log}", flush=True)

        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        except FileNotFoundError:
            print(f"[colab-studio] Error: command not found: {cmd[0]}", file=sys.stderr, flush=True)
            hub.mark_command_exited(127)
            return 127

        with args.log.open("a", encoding="utf-8") as lf:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    lf.write(line)
                    lf.flush()
                    hub.feed_line(line)
            except KeyboardInterrupt:
                proc.terminate()
        rc = proc.wait()
        hub.mark_command_exited(rc)

        if srv and args.keep_web:
            print(f"[colab-studio] Process exited (rc={rc}); keeping Observatory open at http://{args.host}:{args.port}/ (Ctrl+C to exit)", flush=True)
            try:
                while True:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                pass
        return rc
    finally:
        unregister_job()
        if srv:
            if srv_started:
                srv.shutdown()
            srv.server_close()


def _cmd_submit(args: argparse.Namespace) -> int:
    """Multi-tier resilient Colab job submitter with `--drop-on-oom` automatic VRAM escalation."""
    raw_cmd = list(args.cmd)
    if raw_cmd and raw_cmd[0] == "--":
        raw_cmd = raw_cmd[1:]
    # `colab run` takes `<script.py> [args...]` directly rather than `python3 <script.py>`
    if len(raw_cmd) >= 2 and Path(raw_cmd[0]).name in ("python", "python3") and raw_cmd[1].endswith(".py"):
        raw_cmd = raw_cmd[1:]
    if not raw_cmd and not args.dry_run:
        print("Error: specify remote script/args after `--` (or pass `--dry-run`).", file=sys.stderr)
        return 2

    requested = [x.strip().upper() for x in args.accelerators.split(",") if x.strip()]
    candidates = filter_and_order_candidates(requested, min_vram_gb=args.min_vram)
    tier_profiles = parse_tier_profiles(args.tier_args or [])
    env = build_subprocess_env(args.proxy)
    acct_adapter = ColabAccountAdapter(proxy_url=args.proxy)

    if not candidates:
        print("Error: no accelerator candidates match `--min-vram`.", file=sys.stderr)
        return 2

    print(
        f"[colab-studio submit] Prioritized tiers: {' -> '.join(candidates)} "
        f"(min_vram={args.min_vram}GB, min_balance={args.min_balance} CU, drop_on_oom={args.drop_on_oom})",
        flush=True,
    )

    if args.dry_run:
        for tier in candidates:
            extra = tier_profiles.get(tier, [])
            print(f"  [dry-run plan] {tier} ({ACCELERATOR_SPECS[tier]['vram_gb']}GB): extra_args={extra} cmd={raw_cmd}", flush=True)
        return 0

    stop_ev = threading.Event()
    ledger_path = getattr(args, "ledger", None)
    submit_strategy = getattr(args, "strategy", "conservative")
    rnd = 0
    while True:
        if args.max_rounds > 0 and rnd >= args.max_rounds:
            break
        rnd += 1
        if args.min_balance > 0:
            acct = acct_adapter.query_live()
            if acct.cu_balance is not None and acct.cu_balance < args.min_balance:
                print(
                    f"[colab-studio submit] CU balance {acct.cu_balance:.2f} below safety floor {args.min_balance:.2f}; aborting.",
                    file=sys.stderr,
                    flush=True,
                )
                return 1
        rounds_lbl = "∞" if args.max_rounds == 0 else str(args.max_rounds)
        for tier in list(candidates):
            if tier not in candidates:
                continue
            spec = ACCELERATOR_SPECS[tier]
            kind = spec["kind"]
            accel_args = [] if kind == "CPU" else (["--tpu", tier] if kind == "TPU" else ["--gpu", tier])
            sess = f"{args.session_prefix}-{tier.lower()}-{int(time.time()) % 100000}"
            extra = tier_profiles.get(tier, [])
            colab_argv: List[str] = [
                "colab", "run", *accel_args, "-s", sess,
                "--timeout", str(args.timeout),
                "--env", f"COLAB_ACCELERATOR={tier}",
                "--env", f"COLAB_VRAM_GB={int(spec['vram_gb'])}",
            ] + raw_cmd + extra
            print(f"[colab-studio submit] Round {rnd}/{rounds_lbl}: Trying {tier} -> {' '.join(colab_argv)}", flush=True)
            t0 = time.monotonic()
            try:
                proc = subprocess.run(colab_argv, capture_output=True, text=True, env=env, timeout=args.timeout)
                dur = round(time.monotonic() - t0, 3)
                combined = f"{proc.stdout}\n{proc.stderr}"
                sys.stdout.write(proc.stdout or "")
                if proc.returncode == 0:
                    try:
                        record_allocation_event(
                            requested_tier=tier,
                            allocated_tier=tier,
                            allocated_vram_gb=float(spec["vram_gb"]),
                            outcome="success",
                            source="submit",
                            strategy=submit_strategy,
                            duration_sec=dur,
                            round_num=rnd,
                            session_id=sess,
                            note="submit succeeded",
                            ledger_path=ledger_path,
                        )
                    except Exception:
                        pass
                    print(f"[colab-studio submit] SUCCESS on {tier} ({sess})!", flush=True)
                    return 0
                session_ready = "Creating session" in combined and "READY" in combined.upper()
                outcome = classify_failure(
                    combined,
                    session_was_ready=session_ready,
                    exit_code=proc.returncode,
                    drop_on_oom=args.drop_on_oom,
                )
                ledger_out = (
                    "rate_limited_429"
                    if outcome == "rate_limit_backoff"
                    else ("unavailable" if outcome == "capacity_retry" else "error")
                )
                snippet = combined.strip().splitlines()[-1][:160] if combined.strip() else f"rc={proc.returncode}"
                try:
                    record_allocation_event(
                        requested_tier=tier,
                        allocated_tier=tier if session_ready else None,
                        allocated_vram_gb=float(spec["vram_gb"]) if session_ready else None,
                        outcome=ledger_out,
                        source="submit",
                        strategy=submit_strategy,
                        duration_sec=dur,
                        round_num=rnd,
                        session_id=sess,
                        note=f"{outcome}: {snippet}",
                        ledger_path=ledger_path,
                    )
                except Exception:
                    pass
                if outcome == "oom_escalate":
                    candidates, dropped = drop_tiers_up_to_vram(candidates, tier)
                    print(f"[colab-studio submit] OOM on {tier}; dropped <=VRAM tiers {dropped} -> remaining {candidates}", flush=True)
                    if not candidates:
                        return 1
                    continue
                if outcome == "entitlement_drop":
                    candidates.remove(tier)
                    print(f"[colab-studio submit] Plan ineligible for {tier}; remaining {candidates}", flush=True)
                    continue
                if outcome in ("auth_fatal", "script_failed"):
                    sys.stderr.write(proc.stderr or "")
                    return proc.returncode or 1
            except subprocess.TimeoutExpired:
                try:
                    record_allocation_event(
                        requested_tier=tier,
                        outcome="unavailable",
                        source="submit",
                        strategy=submit_strategy,
                        duration_sec=round(time.monotonic() - t0, 3),
                        round_num=rnd,
                        session_id=sess,
                        note=f"submit timeout ({args.timeout}s)",
                        ledger_path=ledger_path,
                    )
                except Exception:
                    pass
            finally:
                subprocess.run(["colab", "stop", "-s", sess], capture_output=True, text=True, env=env)
        try:
            stop_ev.wait(args.interval)
        except KeyboardInterrupt:
            return 130
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="colab-studio",
        description="Universal Colab & GPU Compute Orchestrator, Dual-State Keep-Alive & Telemetry Diagnostics Studio",
    )
    sub = ap.add_subparsers(dest="subcmd")

    # 1. catalog
    p_cat = sub.add_parser("catalog", help="List modular scenario profiles & 33+ standardized metrics")
    p_cat.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_cat.add_argument("--custom-catalog", type=Path, default=None)

    # 2. demo
    p_demo = sub.add_parser("demo", help="Run instant simulated GPU/Training/RL live stream (no GPU required!)")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8765)
    p_demo.add_argument("--tick", type=float, default=1.5, help="Seconds between simulated metric ticks")
    p_demo.add_argument("--export-only", type=Path, default=None, help="Export seeded demo HTML snapshot and exit")

    # 3. serve
    p_serve = sub.add_parser("serve", help="Start live Web Observatory (:8765) attached to a log / Colab session")
    _add_common_obs_args(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--refresh", type=int, default=4)

    # 4. watch
    p_watch = sub.add_parser("watch", help="Live terminal dashboard (ASCII sparklines + cross-metric diagnostics)")
    _add_common_obs_args(p_watch)
    p_watch.add_argument("--interval", type=int, default=8)

    # 5. once
    p_once = sub.add_parser("once", help="Emit single Markdown or JSON snapshot (+ `--brief` / `--export-html`)")
    _add_common_obs_args(p_once)
    p_once.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_once.add_argument("--brief", action="store_true", help="Emit low-token (~150-250 tokens) Agent summary")
    p_once.add_argument("--all-metrics", action="store_true", help="Include unknown kv metrics in brief output")
    p_once.add_argument("--section", choices=["logs", "metrics", "diagnostics"], default=None, help="Drill-down section")
    p_once.add_argument("--tail", type=int, default=0, help="Include last N log lines")
    p_once.add_argument("--export-html", type=Path, default=None)

    # 5b. status (ergonomic low-token Agent summary + auto-discovery)
    p_status = sub.add_parser("status", help="Low-token Agent status summary with auto-discovery")
    _add_common_obs_args(p_status)
    p_status.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_status.add_argument("--full", action="store_true", help="Emit full report instead of low-token brief summary")
    p_status.add_argument("--all-metrics", action="store_true", help="Include unknown kv metrics")
    p_status.add_argument("--section", choices=["logs", "metrics", "diagnostics"], default=None, help="Drill-down section")
    p_status.add_argument("--tail", type=int, default=0, help="Include last N log lines")

    # 6. run
    p_run = sub.add_parser("run", help="Wrap ANY command with zero code changes + live Web Observatory")
    _add_common_obs_args(p_run)
    p_run.add_argument("--host", default="127.0.0.1")
    p_run.add_argument("--port", type=int, default=8765)
    p_run.add_argument("--refresh", type=int, default=4)
    p_run.add_argument("--log-dir", default=".colab_studio")
    p_run.add_argument("--no-web", action="store_true")
    p_run.add_argument("--keep-web", action="store_true", help="Keep Web Observatory alive after command finishes")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    # 7. sniper
    p_sniper = sub.add_parser("sniper", help="Auto-queue for prioritized Colab GPUs + 4-min Keep-Alive")
    p_sniper.add_argument("--accelerators", default="H100,G4,A100,L4,T4")
    p_sniper.add_argument("--strategy", choices=list(SNIPER_STRATEGIES), default="conservative")
    p_sniper.add_argument("--tz", "--timezone", dest="timezone", default=DEFAULT_ANALYTICS_TZ)
    p_sniper.add_argument("--min-vram", type=float, default=24.0)
    p_sniper.add_argument("--interval", type=float, default=45.0)
    p_sniper.add_argument("--max-rounds", type=int, default=40, help="Max rounds (0 = infinite overnight waiting)")
    p_sniper.add_argument("--min-balance", type=float, default=50.0)
    p_sniper.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    p_sniper.add_argument("--idle-auto-stop", type=float, default=None, help="Optional idle auto-stop minutes")
    p_sniper.add_argument("--no-adopt", action="store_true", help="Do not adopt existing active Colab sessions")
    p_sniper.add_argument("--ledger", type=Path, default=None, help="Optional allocation_history.jsonl override")
    p_sniper.add_argument("--dry-run", action="store_true")
    p_sniper.add_argument("--proxy", default=None)

    # 8. submit
    p_sub = sub.add_parser("submit", help="Submit resilient multi-tier Colab job with `--drop-on-oom` escalation")
    p_sub.add_argument("--accelerators", default="H100,G4,A100,L4,T4")
    p_sub.add_argument("--strategy", choices=list(SNIPER_STRATEGIES), default="conservative")
    p_sub.add_argument("--min-vram", type=float, default=0.0)
    p_sub.add_argument("--min-balance", type=float, default=50.0)
    p_sub.add_argument("--drop-on-oom", dest="drop_on_oom", action="store_true", default=True)
    p_sub.add_argument("--no-drop-on-oom", dest="drop_on_oom", action="store_false")
    p_sub.add_argument("--tier-args", action="append", default=[], help="Per-tier args, e.g. A100:'--bs 64'")
    p_sub.add_argument("--max-rounds", type=int, default=20, help="Max rounds (0 = infinite)")
    p_sub.add_argument("--interval", type=float, default=45.0)
    p_sub.add_argument("--timeout", type=float, default=3600.0)
    p_sub.add_argument("--session-prefix", default="studio")
    p_sub.add_argument("--ledger", type=Path, default=None, help="Optional allocation_history.jsonl override")
    p_sub.add_argument("--proxy", default=None)
    p_sub.add_argument("--dry-run", action="store_true")
    p_sub.add_argument("cmd", nargs=argparse.REMAINDER)

    # 9. stats (allocation history & IANA timezone analytics)
    p_stats = sub.add_parser("stats", help="Analyze GPU allocation history & optimal time windows")
    p_stats.add_argument("--ledger", type=Path, default=None, help="Path to allocation_history.jsonl")
    p_stats.add_argument("--tz", "--timezone", dest="timezone", default=DEFAULT_ANALYTICS_TZ)
    p_stats.add_argument("--tier", default=None, help="Filter by requested GPU tier (e.g. G4, H100)")
    p_stats.add_argument("--strategy", default=None, help="Filter by strategy")
    p_stats.add_argument("--days", type=int, default=None, help="Optional lookback window in days")
    p_stats.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    p_stats.add_argument("--format", choices=["markdown", "json"], default="markdown")

    # 10. import-log (idempotent external orchestrator log importer)
    p_imp = sub.add_parser("import-log", help="Idempotently import allocation events from an orchestrator log")
    p_imp.add_argument("log_path", type=Path, help="Path to orchestrator/submit/sniper log file")
    p_imp.add_argument("--ledger", type=Path, default=None, help="Path to allocation_history.jsonl")
    p_imp.add_argument("--source-tz", default=None, help="IANA timezone for naive log timestamps (default: system local)")
    p_imp.add_argument("--source-tag", default=None, help="Optional source tag for deterministic dedup key")
    p_imp.add_argument("--strategy", choices=list(VALID_STRATEGIES), default="external")
    p_imp.add_argument("--format", choices=["text", "json"], default="text")

    # 11. record (manual/script 1-line allocation event recorder)
    p_rec = sub.add_parser("record", help="Append one structured allocation event to local JSONL ledger")
    p_rec.add_argument("--tier", required=True, help="Requested GPU/TPU tier (e.g. G4, H100, A100)")
    p_rec.add_argument("--outcome", required=True, choices=list(VALID_OUTCOMES))
    p_rec.add_argument("--allocated-tier", default=None)
    p_rec.add_argument("--allocated-vram", type=float, default=None)
    p_rec.add_argument("--source", choices=list(VALID_SOURCES), default="manual")
    p_rec.add_argument("--strategy", choices=list(VALID_STRATEGIES), default="external")
    p_rec.add_argument("--ts", default=None, help="Optional event timestamp (ISO-8601 or YYYY-MM-DD HH:MM:SS)")
    p_rec.add_argument("--source-tz", default=None, help="IANA timezone if --ts is naive")
    p_rec.add_argument("--duration", type=float, default=None, help="Attempt duration in seconds")
    p_rec.add_argument("--round", dest="round_num", type=int, default=None)
    p_rec.add_argument("--session", default=None)
    p_rec.add_argument("--note", default="")
    p_rec.add_argument("--ledger", type=Path, default=None)
    p_rec.add_argument("--format", choices=["text", "json"], default="text")

    # 12. bundle
    p_bun = sub.add_parser("bundle", help="Compile portable zero-dependency single-file script")
    p_bun.add_argument("--output", type=Path, default=Path("dist/colab_studio_single.py"))

    args = ap.parse_args(argv)
    if not args.subcmd:
        ap.print_help()
        return 0

    if args.subcmd == "catalog":
        custom = load_custom_catalog(args.custom_catalog)
        print(render_catalog_output(args.format, custom))
        return 0

    if args.subcmd == "bundle":
        out = build_single_file_bundle(args.output)
        print(f"[colab-studio] Single-file portable script generated -> {out} ({out.stat().st_size // 1024} KB)", flush=True)
        return 0

    if args.subcmd == "demo":
        hub = StudioTelemetryHub(job_name="demo-sft-grpo-a100", profile_arg="all", probe_colab=False, record_ledger=False)
        sim = DemoWorkloadSimulator(hub, tick_interval_s=args.tick)
        sim.populate_initial_history(steps=40)
        if args.export_only:
            args.export_only.parent.mkdir(parents=True, exist_ok=True)
            args.export_only.write_text(render_studio_html(hub.snapshot(), live_http=False), encoding="utf-8")
            print(f"[colab-studio] Exported interactive demo snapshot -> {args.export_only}", flush=True)
            return 0
        sim.start_background()
        srv = create_http_server(hub, host=args.host, port=args.port, refresh_s=2)
        print(f"[colab-studio] Interactive Live Demo running at http://{args.host}:{args.port}/ (Ctrl+C to exit)", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            sim.stop()
            srv.server_close()
        return 0

    if args.subcmd == "run":
        return _cmd_run(args)

    if args.subcmd == "submit":
        if args.max_rounds < 0:
            print("Error: --max-rounds must be >= 0 (0 = infinite).", file=sys.stderr)
            return 2
        return _cmd_submit(args)

    if args.subcmd == "stats":
        try:
            report = analyze_allocation_history(
                ledger_path=args.ledger,
                timezone_name=args.timezone,
                tier=args.tier,
                strategy=args.strategy,
                days=args.days,
                min_samples=args.min_samples,
            )
        except (ValueError, OSError) as exc:
            print(f"[colab-studio stats] Error: {exc}", file=sys.stderr)
            return 2
        if args.format == "json":
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(render_analytics_markdown(report))
        return 0

    if args.subcmd == "import-log":
        try:
            res = import_log_file(
                args.log_path,
                ledger_path=args.ledger,
                source_tz=args.source_tz,
                source_tag=args.source_tag,
                strategy=args.strategy,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[colab-studio import-log] Error: {exc}", file=sys.stderr)
            return 2
        if args.format == "json":
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(
                f"[colab-studio import-log] log={res['log_path']} | source_tz={res['source_tz']} | "
                f"parsed={res['parsed']} written={res['written']} skipped_duplicate={res['skipped_duplicate']} "
                f"-> {res['ledger_path']}"
            )
        return 0

    if args.subcmd == "record":
        try:
            res = record_allocation_event(
                requested_tier=args.tier,
                outcome=args.outcome,
                allocated_tier=args.allocated_tier,
                allocated_vram_gb=args.allocated_vram,
                source=args.source,
                strategy=args.strategy,
                ts_utc=args.ts,
                source_tz=args.source_tz,
                duration_sec=args.duration,
                round_num=args.round_num,
                session_id=args.session,
                note=args.note,
                ledger_path=args.ledger,
            )
        except (ValueError, OSError) as exc:
            print(f"[colab-studio record] Error: {exc}", file=sys.stderr)
            return 2
        if args.format == "json":
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            ev = res["event"]
            print(
                f"[colab-studio record] event_id={ev['event_id']} ts_utc={ev['ts_utc']} "
                f"tier={ev['requested_tier']} outcome={ev['outcome']} written={res['written']} -> {res['ledger_path']}"
            )
        return 0

    if args.subcmd == "sniper":
        try:
            cfg = SniperConfig(
                candidates=[x.strip().upper() for x in args.accelerators.split(",") if x.strip()],
                min_vram_gb=args.min_vram,
                poll_interval_s=args.interval,
                max_rounds=args.max_rounds,
                min_cu_balance=args.min_balance,
                auto_keepalive=not args.dry_run,
                strategy=args.strategy,
                timezone=args.timezone,
                min_samples=args.min_samples,
                idle_auto_stop_min=args.idle_auto_stop,
                adopt_existing_session=not args.no_adopt,
                ledger_path=args.ledger,
            )
        except ValueError as exc:
            print(f"[colab-studio sniper] Error: {exc}", file=sys.stderr)
            return 2
        hub = StudioTelemetryHub(
            job_name="colab-sniper",
            probe_colab=not args.dry_run,
            proxy_url=args.proxy,
            ledger_path=args.ledger,
        )
        wait_ev = threading.Event()
        hub.sniper.start_sniper(cfg, dry_run=args.dry_run)
        try:
            while hub.sniper.status()["state"] == "QUEUING":
                wait_ev.wait(0.1 if args.dry_run else 1.5)
        except KeyboardInterrupt:
            hub.sniper.stop_sniper(release_session=False)
        finally:
            hub.keepalive.stop()
        st = hub.sniper.status()
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0 if st["state"] == "ACQUIRED" else 1

    if not _apply_discovery_to_args(args, default_auto=(args.subcmd == "status")):
        return 1

    hub = _build_hub_from_args(args)
    if args.subcmd in ("once", "status"):
        tail_n = max(0, int(getattr(args, "tail", 0) or 0))
        snap = hub.snapshot(force_colab=not args.no_colab, log_tail_limit=max(80, tail_n))
        if getattr(args, "export_html", None):
            args.export_html.parent.mkdir(parents=True, exist_ok=True)
            args.export_html.write_text(
                render_studio_html(snap, live_http=False, custom_catalog=hub.custom_catalog),
                encoding="utf-8",
            )
            print(f"[colab-studio] Exported HTML -> {args.export_html}", file=sys.stderr, flush=True)
        use_brief = (
            (args.subcmd == "status" and not bool(args.full))
            or (args.subcmd == "once" and (bool(getattr(args, "brief", False)) or bool(getattr(args, "section", None))))
        )
        if use_brief:
            if args.format == "json":
                payload = build_brief_snapshot(
                    snap,
                    all_metrics=bool(args.all_metrics),
                    section=args.section,
                    tail=tail_n,
                    custom_catalog=hub.custom_catalog,
                )
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(render_brief_report(
                    snap,
                    all_metrics=bool(args.all_metrics),
                    section=args.section,
                    tail=tail_n,
                    custom_catalog=hub.custom_catalog,
                ))
        else:
            if args.format == "json":
                out_snap = dict(snap)
                if tail_n > 0:
                    out_snap["log_tail"] = list(snap.get("log_tail") or [])[-tail_n:]
                print(json.dumps(out_snap, ensure_ascii=False, indent=2))
            else:
                md_out = render_markdown_report(snap)
                if tail_n > 0:
                    tail_lines = list(snap.get("log_tail") or [])[-tail_n:]
                    tail_block = "\n".join(tail_lines) if tail_lines else "(暂无日志行)"
                    md_out += f"\n\n### 最近日志 (`tail={len(tail_lines)}`)\n```text\n{tail_block}\n```"
                print(md_out)
        return 0

    if args.subcmd == "watch":
        try:
            while True:
                snap = hub.snapshot()
                sys.stdout.write("\033[2J\033[H")
                sys.stdout.write(render_markdown_report(snap) + "\n")
                sys.stdout.write(f"\n[colab-studio] Refreshing every {args.interval}s (Ctrl+C to exit)\n")
                sys.stdout.flush()
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0

    if args.subcmd == "serve":
        register_job(
            job_name=hub.job_name,
            log_path=args.log,
            mode="serve",
            host=args.host,
            port=args.port,
        )
        srv = create_http_server(hub, host=args.host, port=args.port, refresh_s=args.refresh)
        print(f"[colab-studio] Live Observatory running at http://{args.host}:{args.port}/ (Ctrl+C to exit)", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            unregister_job()
            srv.server_close()
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
