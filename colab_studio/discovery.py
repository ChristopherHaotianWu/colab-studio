"""
Local Job Registry & Zero-Config Auto-Discovery (`--auto` / `--find`).

Maintains a lightweight registry at `~/.cache/colab-studio/jobs.json` when
`colab-studio run` or `colab-studio serve` is active, and combines it with
live OS process scanning (and optional Antigravity conversation ID lookup)
so Agents can locate the right log/job in one call without burning tokens.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .account import atomic_write_json, now_iso

_RE_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_RE_LOG_FLAG = re.compile(r"--log(?:=|\s+)([^\s'\"]+\.log)\b")
_RE_TEE_LOG = re.compile(r"\btee\s+(?:-a\s+)?([^\s'\"]+\.log)\b")
_RE_ANY_LOG = re.compile(r"(?:^|[\s'\"=])([/~]?[^\s'\"=]+\.log)\b")


def default_registry_path() -> Path:
    override = os.environ.get("COLAB_STUDIO_REGISTRY", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "colab-studio" / "jobs.json"


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def load_registry(registry_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = registry_path or default_registry_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        jobs = data.get("jobs") if isinstance(data, dict) else None
        if isinstance(jobs, list):
            return [j for j in jobs if isinstance(j, dict)]
    except Exception:
        pass
    return []


def register_job(
    *,
    job_name: str,
    log_path: Optional[Path] = None,
    mode: str = "run",
    command: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    pid: Optional[int] = None,
    registry_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Record an active `colab-studio run/serve` job in `~/.cache/colab-studio/jobs.json`."""
    path = registry_path or default_registry_path()
    proc_pid = int(pid if pid is not None else os.getpid())
    resolved_log = str(log_path.expanduser().resolve()) if log_path else None
    stamp = now_iso()

    entry: Dict[str, Any] = {
        "job_id": f"{job_name}:{proc_pid}",
        "job_name": job_name,
        "pid": proc_pid,
        "mode": mode,
        "log_path": resolved_log,
        "command": command,
        "host": host,
        "port": port,
        "cwd": os.getcwd(),
        "started_at": stamp,
        "updated_at": stamp,
    }

    existing = load_registry(path)
    kept: List[Dict[str, Any]] = []
    for item in existing:
        item_pid = int(item.get("pid") or 0)
        if item_pid == proc_pid:
            continue
        if item_pid > 0 and is_pid_alive(item_pid):
            kept.append(item)
    kept.append(entry)

    try:
        atomic_write_json(path, {"version": 1, "updated_at": stamp, "jobs": kept})
    except Exception:
        return None
    return entry


def unregister_job(pid: Optional[int] = None, registry_path: Optional[Path] = None) -> None:
    """Remove a finished job entry from the registry."""
    path = registry_path or default_registry_path()
    if not path.exists():
        return
    proc_pid = int(pid if pid is not None else os.getpid())
    existing = load_registry(path)
    kept = [j for j in existing if int(j.get("pid") or 0) != proc_pid]
    try:
        atomic_write_json(path, {"version": 1, "updated_at": now_iso(), "jobs": kept})
    except Exception:
        pass


def _extract_log_path_from_cmd(cmd: str) -> Optional[str]:
    for pat in (_RE_LOG_FLAG, _RE_TEE_LOG, _RE_ANY_LOG):
        m = pat.search(cmd)
        if m:
            raw = m.group(1).strip().strip("'\"")
            if raw:
                return str(Path(raw).expanduser())
    return None


def parse_process_lines(lines: Sequence[str], self_pid: Optional[int] = None) -> List[Dict[str, Any]]:
    """Extract candidate log-writing jobs from `ps -eo pid=,command=` output lines."""
    cur_pid = os.getpid() if self_pid is None else self_pid
    found: List[Dict[str, Any]] = []
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        parts = ln.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid == cur_pid:
            continue
        cmd = parts[1].strip()
        log_str = _extract_log_path_from_cmd(cmd)
        if not log_str:
            continue
        lp = Path(log_str)
        found.append({
            "job_id": f"{lp.stem}:{pid}",
            "job_name": lp.stem,
            "pid": pid,
            "mode": "process",
            "log_path": str(lp),
            "command": cmd[:240],
            "alive": True,
            "source": "process",
        })
    return found


def scan_running_processes(timeout_s: float = 3.0) -> List[Dict[str, Any]]:
    try:
        r = subprocess.run(
            ["ps", "-eo", "pid=,command="],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if r.returncode != 0:
            return []
        return parse_process_lines(r.stdout.splitlines())
    except Exception:
        return []


def _discover_from_conversation_id(
    conv_id: str,
    brain_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Best-effort lookup of `.log` paths referenced in a conversation transcript tail."""
    if not _RE_UUID.match(conv_id.strip()):
        return []
    root = brain_root or (Path.home() / ".gemini" / "antigravity" / "brain")
    transcript = root / conv_id.strip() / ".system_generated" / "logs" / "transcript.jsonl"
    if not transcript.exists():
        return []
    try:
        size = transcript.stat().st_size
        with transcript.open("rb") as fh:
            if size > 65536:
                fh.seek(size - 65536)
            tail_text = fh.read().decode("utf-8", errors="replace")
    except Exception:
        return []

    seen: set[str] = set()
    hits: List[Dict[str, Any]] = []
    for pat in (_RE_TEE_LOG, _RE_LOG_FLAG):
        for m in reversed(list(pat.finditer(tail_text))):
            cand = m.group(1).strip().strip("'\"")
            if not cand or cand in seen:
                continue
            seen.add(cand)
            lp = Path(cand).expanduser()
            if lp.exists():
                hits.append({
                    "job_id": f"{lp.stem}:{conv_id[:8]}",
                    "job_name": lp.stem,
                    "pid": None,
                    "mode": "conversation",
                    "log_path": str(lp),
                    "command": f"conversation:{conv_id}",
                    "alive": True,
                    "source": "conversation",
                })
    return hits


def _matches_query(job: Dict[str, Any], query: str) -> bool:
    q = query.strip().lower()
    if not q:
        return True
    haystack = " ".join(
        str(job.get(k) or "")
        for k in ("job_id", "job_name", "log_path", "command", "cwd", "pid", "conversation_id")
    ).lower()
    return q in haystack


def discover_jobs(
    query: Optional[str] = None,
    *,
    registry_path: Optional[Path] = None,
    process_lines: Optional[Sequence[str]] = None,
    brain_root: Optional[Path] = None,
    include_missing_logs: bool = False,
) -> List[Dict[str, Any]]:
    """
    Discover active local jobs by combining:
      1. `~/.cache/colab-studio/jobs.json` registry entries
      2. Running process command lines (`--log` / `tee` / `.log`)
      3. Optional conversation UUID transcript lookup when `query` is a UUID
    """
    candidates: List[Dict[str, Any]] = []

    for item in load_registry(registry_path):
        rec = dict(item)
        pid = int(rec.get("pid") or 0)
        rec["alive"] = is_pid_alive(pid) if pid > 0 else False
        rec["source"] = "registry"
        candidates.append(rec)

    proc_jobs = (
        parse_process_lines(process_lines)
        if process_lines is not None
        else scan_running_processes()
    )
    candidates.extend(proc_jobs)

    if query and _RE_UUID.match(query.strip()):
        candidates.extend(_discover_from_conversation_id(query.strip(), brain_root=brain_root))

    # Deduplicate by resolved log_path (preferring registry + alive entries)
    by_key: Dict[str, Dict[str, Any]] = {}
    for rec in candidates:
        raw_lp = rec.get("log_path")
        if not raw_lp:
            continue
        lp = Path(str(raw_lp)).expanduser()
        exists = lp.exists()
        if not exists and not include_missing_logs:
            continue
        key = str(lp.resolve()) if exists else str(lp)
        mtime = lp.stat().st_mtime if exists else 0.0
        rec["log_path"] = key
        rec["mtime"] = mtime
        prev = by_key.get(key)
        if prev is None:
            if rec.get("source") == "conversation":
                rec["conversation_id"] = rec.get("command")
            by_key[key] = rec
        else:
            if rec.get("source") == "conversation":
                prev["conversation_id"] = rec.get("command")
            prev_rank = (1 if prev.get("alive") else 0, 1 if prev.get("source") == "registry" else 0)
            cur_rank = (1 if rec.get("alive") else 0, 1 if rec.get("source") == "registry" else 0)
            if cur_rank > prev_rank:
                if prev.get("conversation_id"):
                    rec["conversation_id"] = prev["conversation_id"]
                by_key[key] = rec

    results = list(by_key.values())
    if query:
        filtered = [r for r in results if _matches_query(r, query)]
        # If query is a UUID and conversation lookup matched a log, keep it even if UUID isn't in filename
        if not filtered and _RE_UUID.match(query.strip()):
            filtered = [r for r in results if r.get("source") == "conversation"]
        results = filtered

    results.sort(
        key=lambda r: (
            1 if r.get("alive") else 0,
            1 if r.get("source") == "registry" else 0,
            float(r.get("mtime") or 0.0),
        ),
        reverse=True,
    )
    return results


def resolve_target_job(
    query: Optional[str] = None,
    *,
    registry_path: Optional[Path] = None,
    process_lines: Optional[Sequence[str]] = None,
    brain_root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    jobs = discover_jobs(
        query=query,
        registry_path=registry_path,
        process_lines=process_lines,
        brain_root=brain_root,
    )
    return jobs[0] if jobs else None
