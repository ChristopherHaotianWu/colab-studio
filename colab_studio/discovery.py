"""
Local Job Registry & Zero-Config Auto-Discovery (`--auto` / `--find`).

Maintains a lightweight registry at `~/.cache/colab-studio/jobs.json` when
`colab-studio run` or `colab-studio serve` is active (protected by `fcntl.flock`),
and combines it with live OS process scanning (and optional Antigravity
conversation ID / 8+ hex prefix lookup) so Agents can locate the right log/job
in one call without burning tokens.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from .account import atomic_write_json, now_iso

_RE_CONV_QUERY = re.compile(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f-]{0,28})?$", re.I)

# Support optional single/double quotes around paths (including spaces) and avoid eating JSON `\n` escapes
_QPATH = r"""(?:"([^"\r\n]+?\.log)"|'([^'\r\n]+?\.log)'|([^\s'"\\|;&<>]+\.log))"""
_RE_LOG_FLAG = re.compile(rf"--log(?:=|\s+){_QPATH}")
_RE_TEE_LOG = re.compile(rf"\btee\s+(?:-[a-zA-Z]+\s+)*{_QPATH}")
_RE_REDIR_LOG = re.compile(rf"(?:&>|>>|>)\s*{_QPATH}")
_RE_ANY_LOG = re.compile(rf"(?:^|[\s=]){_QPATH}")

_SYSTEM_LOG_PREFIXES = (
    "/var/log/",
    "/private/var/log/",
    "/library/logs/",
    "/system/library/",
    "/usr/share/",
)
_WORKLOAD_CMD_HINTS = ("python", "colab", "bash", "zsh", "sh ", "/sh ", "tee ")
_MAX_TRANSCRIPT_SCAN_BYTES = 1024 * 1024  # 1 MiB reverse scan cap
_TRANSCRIPT_CHUNK_BYTES = 64 * 1024


def default_registry_path() -> Path:
    override = os.environ.get("COLAB_STUDIO_REGISTRY", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "colab-studio" / "jobs.json"


def _safe_int_pid(val: Any) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return 0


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


def _is_system_log_path(path_str: str) -> bool:
    low = path_str.strip().lower()
    return any(low.startswith(pref) for pref in _SYSTEM_LOG_PREFIXES)


def _match_path_group(m: re.Match) -> Optional[str]:  # type: ignore[type-arg]
    for idx in (1, 2, 3):
        val = m.group(idx)
        if val:
            cleaned = val.strip()
            if cleaned and not _is_system_log_path(cleaned):
                return cleaned
    return None


@contextlib.contextmanager
def _registry_lock(registry_path: Path) -> Iterator[None]:
    lock_path = registry_path.with_name(f".{registry_path.name}.lock")
    fh = None
    try:
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        fh = lock_path.open("a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if fh is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass


def load_registry(registry_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = registry_path or default_registry_path()
    try:
        if not path.exists():
            return []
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
    proc_pid = _safe_int_pid(pid if pid is not None else os.getpid())
    resolved_log: Optional[str] = None
    if log_path is not None:
        try:
            resolved_log = str(log_path.expanduser().resolve())
        except OSError:
            resolved_log = str(log_path.expanduser())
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

    try:
        with _registry_lock(path):
            existing = load_registry(path)
            kept: List[Dict[str, Any]] = []
            for item in existing:
                item_pid = _safe_int_pid(item.get("pid"))
                if item_pid == proc_pid:
                    continue
                if item_pid > 0 and is_pid_alive(item_pid):
                    kept.append(item)
            kept.append(entry)
            atomic_write_json(path, {"version": 1, "updated_at": stamp, "jobs": kept})
    except Exception:
        return None
    return entry


def unregister_job(pid: Optional[int] = None, registry_path: Optional[Path] = None) -> None:
    """Remove a finished job entry (and prune dead entries) from the registry."""
    path = registry_path or default_registry_path()
    try:
        if not path.exists():
            return
    except OSError:
        return
    proc_pid = _safe_int_pid(pid if pid is not None else os.getpid())
    try:
        with _registry_lock(path):
            existing = load_registry(path)
            kept = []
            for item in existing:
                item_pid = _safe_int_pid(item.get("pid"))
                if item_pid == proc_pid:
                    continue
                if item_pid > 0 and is_pid_alive(item_pid):
                    kept.append(item)
            atomic_write_json(path, {"version": 1, "updated_at": now_iso(), "jobs": kept})
    except Exception:
        pass


def _extract_log_path_from_cmd(cmd: str) -> Optional[str]:
    for pat in (_RE_LOG_FLAG, _RE_TEE_LOG, _RE_REDIR_LOG):
        m = pat.search(cmd)
        if m:
            hit = _match_path_group(m)
            if hit:
                return str(Path(hit).expanduser())
    # Fallback `_RE_ANY_LOG` only for workload/shell/python/colab processes
    low = cmd.lower()
    if any(tok in low for tok in _WORKLOAD_CMD_HINTS):
        m = _RE_ANY_LOG.search(cmd)
        if m:
            hit = _match_path_group(m)
            if hit:
                return str(Path(hit).expanduser())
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
        pid = _safe_int_pid(parts[0])
        if pid <= 0 or pid == cur_pid:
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
            "command": cmd[:2048],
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


def _find_conversation_dirs(conv_query: str, brain_root: Path) -> List[Path]:
    q = conv_query.strip().lower()
    if not _RE_CONV_QUERY.match(q):
        return []
    try:
        if not brain_root.exists() or not brain_root.is_dir():
            return []
    except OSError:
        return []

    exact = brain_root / q
    matches: List[Path] = []
    try:
        if exact.exists() and exact.is_dir():
            return [exact]
        for child in brain_root.iterdir():
            try:
                if child.is_dir() and child.name.lower().startswith(q):
                    matches.append(child)
            except OSError:
                continue
    except OSError:
        return []

    def _mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    matches.sort(key=_mtime, reverse=True)
    return matches


def _discover_from_conversation_id(
    conv_query: str,
    brain_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Reverse-chunk lookup (up to 1 MiB) of `.log` paths referenced in a conversation transcript."""
    root = brain_root or (Path.home() / ".gemini" / "antigravity" / "brain")
    conv_dirs = _find_conversation_dirs(conv_query, root)
    if not conv_dirs:
        return []

    seen: Set[str] = set()
    hits: List[Dict[str, Any]] = []
    for cdir in conv_dirs:
        conv_id = cdir.name
        transcript = cdir / ".system_generated" / "logs" / "transcript.jsonl"
        try:
            if not transcript.exists():
                continue
            size = transcript.stat().st_size
        except OSError:
            continue

        scanned = 0
        pos = size
        carry = ""
        try:
            with transcript.open("rb") as fh:
                while pos > 0 and scanned < _MAX_TRANSCRIPT_SCAN_BYTES:
                    step = min(_TRANSCRIPT_CHUNK_BYTES, pos, _MAX_TRANSCRIPT_SCAN_BYTES - scanned)
                    pos -= step
                    scanned += step
                    fh.seek(pos)
                    chunk = fh.read(step).decode("utf-8", errors="replace")
                    window = chunk + carry
                    carry = chunk[:512]

                    for pat in (_RE_TEE_LOG, _RE_LOG_FLAG, _RE_REDIR_LOG):
                        for m in reversed(list(pat.finditer(window))):
                            cand = _match_path_group(m)
                            if not cand or cand in seen:
                                continue
                            seen.add(cand)
                            lp = Path(cand).expanduser()
                            try:
                                exists = lp.exists()
                            except OSError:
                                exists = False
                            if exists:
                                hits.append({
                                    "job_id": f"{lp.stem}:{conv_id[:8]}",
                                    "job_name": lp.stem,
                                    "pid": None,
                                    "mode": "conversation",
                                    "log_path": str(lp),
                                    "command": f"conversation:{conv_id}",
                                    "conversation_id": conv_id,
                                    "alive": False,
                                    "source": "conversation",
                                })
                    if hits:
                        break
        except OSError:
            continue
        if hits:
            break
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
    include_dead: bool = False,
) -> List[Dict[str, Any]]:
    """
    Discover local jobs by combining:
      1. `~/.cache/colab-studio/jobs.json` registry entries (live by default)
      2. Running process command lines (`--log` / `tee` / shell redirection / `.log`)
      3. Optional conversation UUID / 8+ hex prefix transcript lookup
    """
    candidates: List[Dict[str, Any]] = []

    for item in load_registry(registry_path):
        rec = dict(item)
        pid = _safe_int_pid(rec.get("pid"))
        rec["pid"] = pid if pid > 0 else None
        alive = is_pid_alive(pid) if pid > 0 else False
        rec["alive"] = alive
        rec["source"] = "registry"
        if alive or include_dead:
            candidates.append(rec)

    proc_jobs = (
        parse_process_lines(process_lines)
        if process_lines is not None
        else scan_running_processes()
    )
    candidates.extend(proc_jobs)

    if query and _RE_CONV_QUERY.match(query.strip()):
        candidates.extend(_discover_from_conversation_id(query.strip(), brain_root=brain_root))

    # Deduplicate by resolved log_path (preserving conversation_id & promoting alive=True on merge)
    by_key: Dict[str, Dict[str, Any]] = {}
    for rec in candidates:
        raw_lp = rec.get("log_path")
        if not raw_lp:
            continue
        lp = Path(str(raw_lp)).expanduser()
        try:
            exists = lp.exists()
        except OSError:
            exists = False
        if not exists and not include_missing_logs:
            continue
        try:
            key = str(lp.resolve()) if exists else str(lp)
            mtime = lp.stat().st_mtime if exists else 0.0
        except OSError:
            key = str(lp)
            mtime = 0.0
        rec["log_path"] = key
        rec["mtime"] = mtime
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = rec
        else:
            if rec.get("conversation_id") and not prev.get("conversation_id"):
                prev["conversation_id"] = rec["conversation_id"]
            if rec.get("alive"):
                prev["alive"] = True
            prev_rank = (1 if prev.get("alive") else 0, 1 if prev.get("source") == "registry" else 0)
            cur_rank = (1 if rec.get("alive") else 0, 1 if rec.get("source") == "registry" else 0)
            if cur_rank > prev_rank:
                if prev.get("conversation_id") and not rec.get("conversation_id"):
                    rec["conversation_id"] = prev["conversation_id"]
                if prev.get("alive"):
                    rec["alive"] = True
                by_key[key] = rec

    results = list(by_key.values())
    if query:
        results = [r for r in results if _matches_query(r, query)]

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
