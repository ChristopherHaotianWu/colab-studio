"""
Persistent Local Allocation Ledger (`allocation_history.jsonl`), Log Importer & Timezone Analytics.

Zero third-party dependencies (Python 3.9+ stdlib only, using `zoneinfo` & `fcntl.flock`):
  - Default path: `~/.gemini/antigravity/plugin_data/colab-studio/allocation_history.jsonl`
    (overridable via `COLAB_STUDIO_LEDGER` env var or `--ledger` CLI option).
  - Append-only UTF-8 JSONL with sibling `.lock` + `fcntl.flock` concurrency protection.
  - Deterministic idempotent `event_id` deduplication for `import-log`, unique `event_id`
    for real-time events (`sniper` / `submit` / `log_monitor` / `manual`).
  - Strict aware-UTC storage (`ts_utc` ending in `"Z"`) and IANA `zoneinfo` analytics
    (default `America/New_York`, full DST support, cold-start & low-sample protection).
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import itertools
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from .catalog import ACCELERATOR_SPECS

LEDGER_SCHEMA_VERSION = 1
DEFAULT_ANALYTICS_TZ = "America/New_York"
DEFAULT_MIN_SAMPLES = 3

VALID_SOURCES = ("sniper", "submit", "log_monitor", "import_log", "manual")
VALID_STRATEGIES = ("conservative", "time_aware", "strict_target", "hedged_burst", "external")
VALID_OUTCOMES = (
    "success",
    "unavailable",
    "rate_limited_429",
    "downgraded_rejected",
    "hedged_released",
    "error",
    "cancelled",
)

_EVENT_SEQ = itertools.count(1)
_EVENT_SEQ_LOCK = threading.Lock()

# Regex helpers for external log parsing (`orchestrator_phase2_upgrade.log`, `colab_submit.py`, `sniper`)
_RE_LOG_TS_BRACKET = re.compile(
    r"\[(?:audit-orch|colab-submit|sniper|colab-studio)[^\]]*?\s+"
    r"(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\]",
    re.I,
)
_RE_ISO_TS_ANY = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\b"
)
_RE_ALLOC_ROUND_LOG = re.compile(
    r"(?:\[[^\]]*?:([A-Za-z0-9_]+)\]\s+)?(?:Alloc\s+round|Round)\s+(\d+)(?:/(\d+))?",
    re.I,
)
_RE_COLAB_NEW_CMD = re.compile(
    r"colab\s+(?:new|run)\b.*?(?:--gpu|--tpu)\s+([A-Za-z0-9_]+).*?(?:-s|--session)\s+([A-Za-z0-9_.-]+)",
    re.I,
)
_RE_COLAB_NEW_CMD_ALT = re.compile(
    r"colab\s+(?:new|run)\b.*?(?:-s|--session)\s+([A-Za-z0-9_.-]+).*?(?:--gpu|--tpu)\s+([A-Za-z0-9_]+)",
    re.I,
)
_RE_SNIPER_TRY = re.compile(
    r"Round\s+(\d+)(?:/(?:\d+|∞))?(?:\s*\[[^\]]+\])?:\s*(?:尝试申请|Trying)\s+(?:GPU:|TPU:)?([A-Za-z0-9_]+).*?->\s*([A-Za-z0-9_.-]+)",
    re.I,
)
_RE_ALLOC_SUCCESS = re.compile(
    r"Allocated\s+([A-Za-z0-9_]+)\s+session\s+['\"]([^'\"]+)['\"]",
    re.I,
)
_RE_SUBMIT_SUCCESS = re.compile(
    r"SUCCESS\s+on\s+(?:GPU:|TPU:)?([A-Za-z0-9_]+)(?:\([^)]*\))?(?:\s+\(([^)]+)\))?",
    re.I,
)
_RE_UNAVAIL_ROUND = re.compile(
    r"\b([A-Za-z0-9_]+)\s+unavailable\s+in\s+round\s+(\d+)(?::\s*(.*))?$",
    re.I,
)
_RE_BACKEND_ALLOC_FAIL = re.compile(
    r"Backend\s+returned\s+HTTP\s*(\d{3})\s+while\s+allocating\s+([A-Za-z0-9_]+)",
    re.I,
)
_RE_SNIPER_NO_CAP = re.compile(
    r"\b(H100|G4|A100|L4|T4|V6E1|V5E1|CPU)\s+暂无产能\s*\(([^)]*)\)",
    re.I,
)
_RE_429_HINT = re.compile(r"(HTTP\s*429|Too Many Requests|rate[\s_-]*limit|429\s*限流)", re.I)
_RE_DOWNGRADED_HINT = re.compile(r"(downgraded_rejected|静默降级|降级释放)", re.I)
_RE_HEDGED_REL_HINT = re.compile(r"(hedged_released|并行胜出.*释放|释放冗余会话)", re.I)
_RE_TIMEOUT_TIER = re.compile(
    r"(?:申请\s+|allocating\s+)(H100|G4|A100|L4|T4|V6E1|V5E1|CPU)\s+(?:超时|timed?\s*out)",
    re.I,
)
_KNOWN_TIERS = set(ACCELERATOR_SPECS.keys())


def default_ledger_path() -> Path:
    override = os.environ.get("COLAB_STUDIO_LEDGER", "").strip()
    if override:
        return Path(override).expanduser()
    return (
        Path.home()
        / ".gemini"
        / "antigravity"
        / "plugin_data"
        / "colab-studio"
        / "allocation_history.jsonl"
    )


def detect_local_iana_zone() -> Optional[ZoneInfo]:
    """Detect real system IANA timezone (DST-aware) from TZ env, /etc/localtime, or /etc/timezone."""
    tz_env = os.environ.get("TZ", "").strip()
    if tz_env:
        cand = tz_env[1:].strip() if tz_env.startswith(":") else tz_env
        if cand:
            try:
                return ZoneInfo(cand)
            except (ZoneInfoNotFoundError, KeyError, ValueError):
                pass

    try:
        real_lt = os.path.realpath("/etc/localtime")
        marker = "zoneinfo/"
        idx = real_lt.find(marker)
        if idx >= 0:
            iana_name = real_lt[idx + len(marker):].strip("/")
            if iana_name:
                return ZoneInfo(iana_name)
    except (OSError, ZoneInfoNotFoundError, KeyError, ValueError):
        pass

    try:
        etc_tz = Path("/etc/timezone")
        if etc_tz.exists():
            iana_name = etc_tz.read_text(encoding="utf-8", errors="ignore").strip()
            if iana_name:
                return ZoneInfo(iana_name)
    except (OSError, ZoneInfoNotFoundError, KeyError, ValueError):
        pass

    return None


def get_local_tzinfo() -> datetime.tzinfo:
    iana = detect_local_iana_zone()
    if iana is not None:
        return iana
    tz = datetime.datetime.now().astimezone().tzinfo
    return tz if tz is not None else datetime.timezone.utc


def resolve_timezone(tz_name: Optional[Union[str, datetime.tzinfo]]) -> datetime.tzinfo:
    """Resolve an IANA timezone name (or `None`/`local`) into an aware `tzinfo`."""
    if tz_name is None:
        return get_local_tzinfo()
    if isinstance(tz_name, datetime.tzinfo):
        return tz_name
    cleaned = str(tz_name).strip()
    if not cleaned or cleaned.lower() == "local":
        return get_local_tzinfo()
    if cleaned.upper() in ("UTC", "Z"):
        return datetime.timezone.utc
    try:
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid or unavailable IANA timezone: {cleaned!r}") from exc


def _attach_source_tz_to_naive(
    naive_dt: datetime.datetime,
    source_tz: Optional[Union[str, datetime.tzinfo]],
) -> datetime.datetime:
    """Attach source_tz to a naive datetime without losing historical DST rules for local time."""
    if source_tz is None or (isinstance(source_tz, str) and source_tz.strip().lower() in ("", "local")):
        iana = detect_local_iana_zone()
        if iana is not None:
            return naive_dt.replace(tzinfo=iana)
        # Fallback: let Python/OS compute local DST offset for THIS specific date, not today's fixed offset
        return naive_dt.astimezone()
    tz = resolve_timezone(source_tz)
    return naive_dt.replace(tzinfo=tz)


def parse_timestamp_to_utc(
    raw_ts: Optional[Union[str, datetime.datetime]],
    source_tz: Optional[Union[str, datetime.tzinfo]] = None,
) -> datetime.datetime:
    """
    Parse a timestamp into an aware UTC `datetime`.
    - Naive timestamps receive `source_tz` (default: real system IANA timezone / date-aware local DST)
      before UTC conversion.
    - Aware timestamps preserve their embedded offset and convert to UTC.
    - Supports Python 3.9 `fromisoformat` including trailing `Z` and compact `±HHMM` offsets.
    """
    if raw_ts is None:
        return datetime.datetime.now(datetime.timezone.utc)
    if isinstance(raw_ts, datetime.datetime):
        if raw_ts.tzinfo is None:
            return _attach_source_tz_to_naive(raw_ts, source_tz).astimezone(datetime.timezone.utc)
        return raw_ts.astimezone(datetime.timezone.utc)

    text = str(raw_ts).strip()
    if not text:
        raise ValueError("Empty timestamp string")
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    else:
        # Normalize compact offsets like +0800 / -0500 to +08:00 / -05:00 for Python 3.9
        m_off = re.search(r"([+-]\d{2})(\d{2})$", text)
        if m_off:
            text = text[: m_off.start()] + f"{m_off.group(1)}:{m_off.group(2)}"

    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Unparseable timestamp: {raw_ts!r}") from exc

    if dt.tzinfo is None:
        dt = _attach_source_tz_to_naive(dt, source_tz)
    return dt.astimezone(datetime.timezone.utc)


def format_utc_iso(dt: datetime.datetime) -> str:
    """Format an aware datetime as canonical UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`)."""
    if dt.tzinfo is None:
        raise ValueError("Naive datetime cannot be formatted directly as ts_utc; attach timezone first")
    utc_dt = dt.astimezone(datetime.timezone.utc).replace(microsecond=0)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_import_event_id(
    source_tag: str,
    ts_utc: str,
    requested_tier: str,
    outcome: str,
    round_num: Optional[int],
    session_id: Optional[str],
) -> str:
    """Deterministic 24-char lowercase hex event_id for idempotent log imports."""
    raw = f"import|{source_tag}|{ts_utc}|{requested_tier}|{outcome}|{round_num}|{session_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def make_realtime_event_id(
    source: str,
    ts_utc: str,
    requested_tier: str,
    outcome: str,
    session_id: Optional[str] = None,
) -> str:
    """Unique 24-char lowercase hex event_id for real-time events (safe for same-second bursts)."""
    with _EVENT_SEQ_LOCK:
        seq = next(_EVENT_SEQ)
    entropy = secrets.token_hex(8)
    raw = f"rt|{source}|{ts_utc}|{time.time_ns()}|{seq}|{entropy}|{requested_tier}|{outcome}|{session_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _normalize_tier(raw: Optional[str]) -> str:
    t = str(raw or "").strip().upper()
    if t.startswith(("GPU:", "TPU:")):
        t = t.split(":", 1)[1].strip()
    return t or "UNKNOWN"


def build_allocation_event(
    *,
    requested_tier: str,
    outcome: str,
    source: str = "sniper",
    strategy: str = "conservative",
    ts_utc: Optional[Union[str, datetime.datetime]] = None,
    source_tz: Optional[Union[str, datetime.tzinfo]] = None,
    allocated_tier: Optional[str] = None,
    allocated_vram_gb: Optional[float] = None,
    duration_sec: Optional[float] = None,
    round_num: Optional[int] = None,
    session_id: Optional[str] = None,
    note: str = "",
    event_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build and validate a schema v1 allocation ledger event."""
    if source not in VALID_SOURCES:
        raise ValueError(f"Invalid source {source!r}; expected one of {VALID_SOURCES}")
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Invalid strategy {strategy!r}; expected one of {VALID_STRATEGIES}")
    if outcome not in VALID_OUTCOMES:
        raise ValueError(f"Invalid outcome {outcome!r}; expected one of {VALID_OUTCOMES}")

    req_tier = _normalize_tier(requested_tier)
    alloc_tier = _normalize_tier(allocated_tier) if allocated_tier else None
    if alloc_tier == "UNKNOWN":
        alloc_tier = None

    vram_val: Optional[float]
    if allocated_vram_gb is not None:
        vram_val = round(float(allocated_vram_gb), 2)
    elif alloc_tier and alloc_tier in ACCELERATOR_SPECS:
        vram_val = float(ACCELERATOR_SPECS[alloc_tier]["vram_gb"])
    else:
        vram_val = None

    dt_utc = parse_timestamp_to_utc(ts_utc, source_tz=source_tz)
    ts_str = format_utc_iso(dt_utc)

    dur_val: Optional[float] = None
    if duration_sec is not None:
        dur_val = round(max(0.0, float(duration_sec)), 3)

    rnd_val: Optional[int] = int(round_num) if round_num is not None else None
    sess_val: Optional[str] = str(session_id).strip() if session_id else None
    note_val = str(note or "").strip()[:240]

    eid = event_id or make_realtime_event_id(source, ts_str, req_tier, outcome, sess_val)
    eid = str(eid).strip().lower()
    if len(eid) != 24 or any(c not in "0123456789abcdef" for c in eid):
        raise ValueError(f"Invalid event_id {eid!r}; expected 24-char lowercase hex")

    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "event_id": eid,
        "ts_utc": ts_str,
        "source": source,
        "strategy": strategy,
        "requested_tier": req_tier,
        "allocated_tier": alloc_tier,
        "allocated_vram_gb": vram_val,
        "outcome": outcome,
        "duration_sec": dur_val,
        "round": rnd_val,
        "session_id": sess_val,
        "note": note_val,
    }


@contextlib.contextmanager
def _ledger_lock(ledger_path: Path) -> Iterator[None]:
    lock_path = ledger_path.with_name(f".{ledger_path.name}.lock")
    fh = None
    try:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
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


def _read_ledger_unlocked(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    if not path.exists():
        return [], 0
    records: List[Dict[str, Any]] = []
    corrupt = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                ln = raw.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    corrupt += 1
                    continue
                if not isinstance(obj, dict):
                    corrupt += 1
                    continue
                ts_raw = obj.get("ts_utc")
                if not isinstance(ts_raw, str) or not ts_raw.strip():
                    corrupt += 1
                    continue
                # Verify ts_utc is aware UTC ISO-8601
                try:
                    dt = parse_timestamp_to_utc(ts_raw)
                except ValueError:
                    corrupt += 1
                    continue
                # Ensure stored ts_utc was aware (must have Z or offset)
                if not (ts_raw.endswith(("Z", "z")) or re.search(r"[+-]\d{2}:?\d{2}$", ts_raw)):
                    corrupt += 1
                    continue
                rec = dict(obj)
                rec["_dt_utc"] = dt
                records.append(rec)
    except OSError:
        return [], corrupt
    return records, corrupt


def read_ledger(ledger_path: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], int]:
    """Read all valid records from the JSONL ledger, tolerating empty/corrupt lines."""
    path = ledger_path or default_ledger_path()
    if not path.exists():
        return [], 0
    with _ledger_lock(path):
        raw_recs, corrupt = _read_ledger_unlocked(path)
    cleaned: List[Dict[str, Any]] = []
    for r in raw_recs:
        c = dict(r)
        c.pop("_dt_utc", None)
        cleaned.append(c)
    return cleaned, corrupt


def append_events(
    events: Sequence[Dict[str, Any]],
    ledger_path: Optional[Path] = None,
    *,
    dedup: bool = True,
) -> Dict[str, Any]:
    """Concurrently-safe append of allocation events with optional `event_id` deduplication."""
    path = ledger_path or default_ledger_path()
    written = 0
    skipped = 0
    corrupt_existing = 0

    with _ledger_lock(path):
        seen_ids: Set[str] = set()
        if dedup and path.exists():
            existing, corrupt_existing = _read_ledger_unlocked(path)
            for item in existing:
                eid = item.get("event_id")
                if isinstance(eid, str) and eid:
                    seen_ids.add(eid)

        to_write: List[Dict[str, Any]] = []
        for ev in events:
            eid = str(ev.get("event_id") or "")
            if dedup and eid and eid in seen_ids:
                skipped += 1
                continue
            if eid:
                seen_ids.add(eid)
            to_write.append(ev)

        if to_write:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                for ev in to_write:
                    fh.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            written = len(to_write)

    return {
        "ledger_path": str(path),
        "written": written,
        "skipped_duplicate": skipped,
        "corrupt_existing": corrupt_existing,
    }


def record_allocation_event(
    *,
    requested_tier: str,
    outcome: str,
    source: str = "sniper",
    strategy: str = "conservative",
    ts_utc: Optional[Union[str, datetime.datetime]] = None,
    source_tz: Optional[Union[str, datetime.tzinfo]] = None,
    allocated_tier: Optional[str] = None,
    allocated_vram_gb: Optional[float] = None,
    duration_sec: Optional[float] = None,
    round_num: Optional[int] = None,
    session_id: Optional[str] = None,
    note: str = "",
    event_id: Optional[str] = None,
    ledger_path: Optional[Path] = None,
    dedup: bool = False,
) -> Dict[str, Any]:
    """Create a schema v1 event and append it atomically under lock."""
    ev = build_allocation_event(
        requested_tier=requested_tier,
        outcome=outcome,
        source=source,
        strategy=strategy,
        ts_utc=ts_utc,
        source_tz=source_tz,
        allocated_tier=allocated_tier,
        allocated_vram_gb=allocated_vram_gb,
        duration_sec=duration_sec,
        round_num=round_num,
        session_id=session_id,
        note=note,
        event_id=event_id,
    )
    res = append_events([ev], ledger_path=ledger_path, dedup=dedup)
    return {"event": ev, **res}


def _extract_line_timestamp(
    line: str,
    source_tz: Optional[Union[str, datetime.tzinfo]],
) -> Optional[datetime.datetime]:
    m = _RE_LOG_TS_BRACKET.search(line)
    raw = m.group(1) if m else None
    if not raw:
        m2 = _RE_ISO_TS_ANY.search(line)
        raw = m2.group(1) if m2 else None
    if not raw:
        return None
    try:
        return parse_timestamp_to_utc(raw, source_tz=source_tz)
    except ValueError:
        return None


def parse_log_allocation_events(
    lines: Sequence[str],
    *,
    source_tag: str = "external.log",
    source_tz: Optional[Union[str, datetime.tzinfo]] = None,
    source: str = "import_log",
    strategy: str = "external",
) -> List[Dict[str, Any]]:
    """
    Parse GPU allocation attempts & outcomes from orchestrator/submit/sniper logs.

    Compatible with:
      - `run_phase2_upgrade_suite.py` (`orchestrator_phase2_upgrade.log`)
      - `scripts/colab_submit.py` & `colab-studio submit`
      - `colab-studio sniper` logs
    """
    tz_for_parse: Optional[Union[str, datetime.tzinfo]]
    if source_tz is None or (isinstance(source_tz, str) and source_tz.strip().lower() in ("", "local")):
        tz_for_parse = detect_local_iana_zone()  # None -> per-timestamp OS DST fallback in parse_timestamp_to_utc
    else:
        tz_for_parse = resolve_timezone(source_tz)
    events: List[Dict[str, Any]] = []
    # Track most recent pending attempt per tier (and latest overall) to compute duration_sec & session_id
    pending_by_tier: Dict[str, Dict[str, Any]] = {}
    last_pending: Optional[Dict[str, Any]] = None
    last_dt: Optional[datetime.datetime] = None

    def _set_pending(
        tier: str,
        dt: Optional[datetime.datetime],
        rnd: Optional[int] = None,
        sess: Optional[str] = None,
    ) -> None:
        nonlocal last_pending
        t = _normalize_tier(tier)
        prev = pending_by_tier.get(t)
        # Keep earliest start_dt if this is a retry of the exact same round & session
        if (
            prev is not None
            and (rnd is None or prev.get("round") == rnd)
            and (sess is None or prev.get("session_id") in (None, sess))
        ):
            if rnd is not None:
                prev["round"] = rnd
            if sess:
                prev["session_id"] = sess
            if prev.get("start_dt") is None and dt is not None:
                prev["start_dt"] = dt
            last_pending = prev
            return
        entry = {
            "tier": t,
            "start_dt": dt,
            "round": rnd,
            "session_id": sess,
        }
        pending_by_tier[t] = entry
        last_pending = entry

    def _emit(
        *,
        tier: str,
        outcome: str,
        dt: Optional[datetime.datetime],
        rnd: Optional[int] = None,
        sess: Optional[str] = None,
        alloc_tier: Optional[str] = None,
        note: str = "",
    ) -> None:
        nonlocal last_pending
        t = _normalize_tier(tier)
        pend = pending_by_tier.pop(t, None)
        if pend is None and last_pending is not None and last_pending.get("tier") == t:
            pend = last_pending
        if last_pending is pend:
            last_pending = None

        eff_dt = dt or (pend.get("start_dt") if pend else None) or last_dt or datetime.datetime.now(datetime.timezone.utc)
        eff_round = rnd if rnd is not None else (pend.get("round") if pend else None)
        eff_sess = sess or (pend.get("session_id") if pend else None)

        dur: Optional[float] = None
        if pend and pend.get("start_dt") is not None and dt is not None:
            delta = (dt - pend["start_dt"]).total_seconds()
            if 0.0 <= delta <= 7200.0:
                dur = round(delta, 3)

        ts_str = format_utc_iso(eff_dt)
        eid = (
            make_import_event_id(source_tag, ts_str, t, outcome, eff_round, eff_sess)
            if source == "import_log"
            else make_realtime_event_id(source, ts_str, t, outcome, eff_sess)
        )
        events.append(
            build_allocation_event(
                requested_tier=t,
                outcome=outcome,
                source=source,
                strategy=strategy,
                ts_utc=eff_dt,
                allocated_tier=alloc_tier,
                duration_sec=dur,
                round_num=eff_round,
                session_id=eff_sess,
                note=note,
                event_id=eid,
            )
        )

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        dt = _extract_line_timestamp(line, tz_for_parse)
        if dt is not None:
            last_dt = dt

        # 1. Start-of-attempt markers
        m_sn_try = _RE_SNIPER_TRY.search(line)
        if m_sn_try:
            _set_pending(m_sn_try.group(2), dt, rnd=int(m_sn_try.group(1)), sess=m_sn_try.group(3))
            continue

        m_cmd = _RE_COLAB_NEW_CMD.search(line)
        if m_cmd:
            _set_pending(m_cmd.group(1), dt, sess=m_cmd.group(2))
            continue

        m_cmd_alt = _RE_COLAB_NEW_CMD_ALT.search(line)
        if m_cmd_alt:
            _set_pending(m_cmd_alt.group(2), dt, sess=m_cmd_alt.group(1))
            continue

        m_rnd = _RE_ALLOC_ROUND_LOG.search(line)
        if m_rnd and "unavailable in round" not in line.lower():
            tier_hint = m_rnd.group(1)
            rnd_num = int(m_rnd.group(2))
            if tier_hint:
                _set_pending(tier_hint, dt, rnd=rnd_num)
            elif last_pending is not None:
                last_pending["round"] = rnd_num
            continue

        # 2. Outcome: Allocated success
        m_ok = _RE_ALLOC_SUCCESS.search(line)
        if m_ok:
            tier_ok = _normalize_tier(m_ok.group(1))
            sess_ok = m_ok.group(2).strip()
            _emit(
                tier=tier_ok,
                outcome="success",
                dt=dt,
                sess=sess_ok,
                alloc_tier=tier_ok,
                note=line.strip()[:200],
            )
            continue

        m_sub_ok = _RE_SUBMIT_SUCCESS.search(line)
        if m_sub_ok:
            tier_ok = _normalize_tier(m_sub_ok.group(1))
            sess_ok = m_sub_ok.group(2).strip() if m_sub_ok.group(2) else None
            _emit(
                tier=tier_ok,
                outcome="success",
                dt=dt,
                sess=sess_ok,
                alloc_tier=tier_ok,
                note=line.strip()[:200],
            )
            continue

        # 3. Outcome: `<TIER> unavailable in round N: ...`
        m_unav = _RE_UNAVAIL_ROUND.search(line)
        if m_unav:
            tier_u = _normalize_tier(m_unav.group(1))
            if tier_u in _KNOWN_TIERS:
                rnd_u = int(m_unav.group(2))
                detail = (m_unav.group(3) or "").strip()
                out_kind = "rate_limited_429" if _RE_429_HINT.search(detail) else "unavailable"
                _emit(
                    tier=tier_u,
                    outcome=out_kind,
                    dt=dt,
                    rnd=rnd_u,
                    note=detail[:200],
                )
                continue

        # 4. Outcome: `[colab] Backend returned HTTP 503/429 while allocating L4`
        m_http = _RE_BACKEND_ALLOC_FAIL.search(line)
        if m_http:
            code = int(m_http.group(1))
            tier_h = _normalize_tier(m_http.group(2))
            if tier_h in _KNOWN_TIERS:
                out_kind = "rate_limited_429" if code == 429 else ("unavailable" if code in (412, 500, 502, 503, 504) else "error")
                _emit(tier=tier_h, outcome=out_kind, dt=dt, note=line.strip()[:200])
                continue

        # 5. Outcome: Sniper Chinese log lines (`H100 暂无产能 (...)`, 429, timeout, downgraded, hedged)
        m_nocap = _RE_SNIPER_NO_CAP.search(line)
        if m_nocap:
            tier_nc = _normalize_tier(m_nocap.group(1))
            detail = m_nocap.group(2).strip()
            out_kind = "rate_limited_429" if _RE_429_HINT.search(detail) else "unavailable"
            _emit(tier=tier_nc, outcome=out_kind, dt=dt, note=detail[:200])
            continue

        m_to = _RE_TIMEOUT_TIER.search(line)
        if m_to:
            _emit(tier=_normalize_tier(m_to.group(1)), outcome="unavailable", dt=dt, note=line.strip()[:200])
            continue

        if _RE_DOWNGRADED_HINT.search(line) and last_pending is not None:
            _emit(tier=last_pending["tier"], outcome="downgraded_rejected", dt=dt, note=line.strip()[:200])
            continue

        if _RE_HEDGED_REL_HINT.search(line) and last_pending is not None:
            _emit(tier=last_pending["tier"], outcome="hedged_released", dt=dt, note=line.strip()[:200])
            continue

        if _RE_429_HINT.search(line) and last_pending is not None:
            _emit(tier=last_pending["tier"], outcome="rate_limited_429", dt=dt, note=line.strip()[:200])
            continue

    return events


def import_log_file(
    log_path: Path,
    *,
    ledger_path: Optional[Path] = None,
    source_tz: Optional[Union[str, datetime.tzinfo]] = None,
    source_tag: Optional[str] = None,
    strategy: str = "external",
) -> Dict[str, Any]:
    """Import allocation events from a log file into the local JSONL ledger idempotently."""
    lp = Path(log_path).expanduser()
    if not lp.exists() or not lp.is_file():
        raise FileNotFoundError(f"Log file not found: {lp}")
    # Validate explicit timezone upfront; keep None/local DST-aware
    is_local_default = source_tz is None or (isinstance(source_tz, str) and source_tz.strip().lower() in ("", "local"))
    tz_display = str(resolve_timezone(source_tz))
    tz_arg = None if is_local_default else resolve_timezone(source_tz)
    tag = (source_tag or lp.name).strip()
    lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
    parsed = parse_log_allocation_events(
        lines,
        source_tag=tag,
        source_tz=tz_arg,
        source="import_log",
        strategy=strategy,
    )
    res = append_events(parsed, ledger_path=ledger_path, dedup=True)
    return {
        "log_path": str(lp),
        "source_tag": tag,
        "source_tz": tz_display,
        "parsed": len(parsed),
        "written": res["written"],
        "skipped_duplicate": res["skipped_duplicate"],
        "corrupt_existing": res["corrupt_existing"],
        "ledger_path": res["ledger_path"],
    }


def _safe_pct(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round(100.0 * num / den, 1)


def _safe_avg(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def _new_bucket() -> Dict[str, Any]:
    return {
        "total": 0,
        "attempts": 0,
        "success": 0,
        "unavailable": 0,
        "rate_limited_429": 0,
        "downgraded_rejected": 0,
        "hedged_released": 0,
        "error": 0,
        "cancelled": 0,
        "_durations": [],
        "_success_durations": [],
    }


def _add_to_bucket(bucket: Dict[str, Any], rec: Dict[str, Any]) -> None:
    out = str(rec.get("outcome") or "error")
    bucket["total"] += 1
    if out in bucket:
        bucket[out] += 1
    else:
        bucket["error"] += 1
    # P1-4: Exclude both `cancelled` and `hedged_released` (surplus secondary winner) from attempts denominator
    if out not in ("cancelled", "hedged_released"):
        bucket["attempts"] += 1
    dur = rec.get("duration_sec")
    if isinstance(dur, (int, float)) and not isinstance(dur, bool) and dur >= 0:
        bucket["_durations"].append(float(dur))
        if out == "success":
            bucket["_success_durations"].append(float(dur))


def _finalize_bucket(bucket: Dict[str, Any], min_samples: int) -> Dict[str, Any]:
    att = bucket["attempts"]
    succ = bucket["success"]
    rl = bucket["rate_limited_429"]
    if att >= 10:
        conf = "high"
    elif att >= min_samples:
        conf = "medium"
    elif att > 0:
        conf = "low"
    else:
        conf = "none"
    return {
        "total": bucket["total"],
        "attempts": att,
        "success": succ,
        "unavailable": bucket["unavailable"],
        "rate_limited_429": rl,
        "downgraded_rejected": bucket["downgraded_rejected"],
        "hedged_released": bucket["hedged_released"],
        "error": bucket["error"],
        "cancelled": bucket["cancelled"],
        "success_rate_pct": _safe_pct(succ, att),
        "rate_limit_429_pct": _safe_pct(rl, att),
        "avg_duration_sec": _safe_avg(bucket["_durations"]),
        "avg_success_duration_sec": _safe_avg(bucket["_success_durations"]),
        "sufficient_samples": att >= min_samples,
        "confidence": conf,
    }


def analyze_allocation_history(
    *,
    ledger_path: Optional[Path] = None,
    records: Optional[Sequence[Dict[str, Any]]] = None,
    timezone_name: str = DEFAULT_ANALYTICS_TZ,
    tier: Optional[str] = None,
    strategy: Optional[str] = None,
    days: Optional[int] = None,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    now_utc: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """
    Aggregate local GPU allocation ledger by target IANA timezone (default America/New_York):
      - 24-hour success rate, 429 rate, average duration, and confidence flags
      - Weekday vs Weekend comparison
      - Per-tier & per-strategy comparisons
      - Top recommended windows (protected by `min_samples` against low-sample overfitting)
      - Real-time `current_hour_advice` for `time_aware` Sniper pacing
    """
    tz_label = str(timezone_name or DEFAULT_ANALYTICS_TZ).strip() or DEFAULT_ANALYTICS_TZ
    target_tz = resolve_timezone(tz_label)
    min_samp = max(1, int(min_samples))
    if days is not None and int(days) <= 0:
        raise ValueError("days must be a positive integer")

    tier_filter = _normalize_tier(tier) if tier else None
    strat_filter = str(strategy).strip().lower() if strategy else None
    if strat_filter and strat_filter not in VALID_STRATEGIES:
        raise ValueError(f"Invalid strategy filter {strat_filter!r}; expected one of {VALID_STRATEGIES}")

    now_dt = parse_timestamp_to_utc(now_utc) if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    cutoff_dt = (now_dt - datetime.timedelta(days=int(days))) if days is not None else None

    corrupt_lines = 0
    if records is not None:
        raw_records = list(records)
    else:
        raw_records, corrupt_lines = read_ledger(ledger_path)

    total_bucket = _new_bucket()
    hour_buckets = [_new_bucket() for _ in range(24)]
    weekday_bucket = _new_bucket()
    weekend_bucket = _new_bucket()
    tier_buckets: Dict[str, Dict[str, Any]] = {}
    tier_hour_buckets: Dict[str, List[Dict[str, Any]]] = {}
    strat_buckets: Dict[str, Dict[str, Any]] = {}

    first_dt: Optional[datetime.datetime] = None
    last_dt: Optional[datetime.datetime] = None

    for rec in raw_records:
        if not isinstance(rec, dict):
            continue
        ts_raw = rec.get("ts_utc")
        if not isinstance(ts_raw, str):
            continue
        try:
            dt_utc = parse_timestamp_to_utc(ts_raw)
        except ValueError:
            continue
        if cutoff_dt is not None and dt_utc < cutoff_dt:
            continue

        rec_tier = _normalize_tier(rec.get("requested_tier"))
        rec_strat = str(rec.get("strategy") or "external").strip().lower()
        if tier_filter and rec_tier != tier_filter:
            continue
        if strat_filter and rec_strat != strat_filter:
            continue

        local_dt = dt_utc.astimezone(target_tz)
        hr = local_dt.hour
        is_weekend = local_dt.weekday() >= 5

        if first_dt is None or dt_utc < first_dt:
            first_dt = dt_utc
        if last_dt is None or dt_utc > last_dt:
            last_dt = dt_utc

        _add_to_bucket(total_bucket, rec)
        _add_to_bucket(hour_buckets[hr], rec)
        _add_to_bucket(weekend_bucket if is_weekend else weekday_bucket, rec)

        tb = tier_buckets.setdefault(rec_tier, _new_bucket())
        _add_to_bucket(tb, rec)
        thb = tier_hour_buckets.setdefault(rec_tier, [_new_bucket() for _ in range(24)])
        _add_to_bucket(thb[hr], rec)

        sb = strat_buckets.setdefault(rec_strat, _new_bucket())
        _add_to_bucket(sb, rec)

    summary = _finalize_bucket(total_bucket, min_samp)
    summary["total_ledger_records"] = len(raw_records)
    summary["corrupt_lines"] = corrupt_lines
    summary["first_ts_utc"] = format_utc_iso(first_dt) if first_dt else None
    summary["last_ts_utc"] = format_utc_iso(last_dt) if last_dt else None

    hourly_out: List[Dict[str, Any]] = []
    for hr in range(24):
        fin = _finalize_bucket(hour_buckets[hr], min_samp)
        fin["hour"] = hr
        fin["label"] = f"{hr:02d}:00"
        hourly_out.append(fin)

    recommended_windows = [
        {
            "hour": h["hour"],
            "label": h["label"],
            "attempts": h["attempts"],
            "success": h["success"],
            "success_rate_pct": h["success_rate_pct"],
            "rate_limit_429_pct": h["rate_limit_429_pct"],
            "avg_duration_sec": h["avg_duration_sec"],
            "confidence": h["confidence"],
        }
        for h in hourly_out
        if h["sufficient_samples"]
        and h["success"] > 0
        and (h["rate_limit_429_pct"] or 0.0) < 25.0
    ]
    recommended_windows.sort(
        key=lambda x: (
            -(x["success_rate_pct"] or 0.0),
            x["rate_limit_429_pct"] or 0.0,
            -x["attempts"],
            x["hour"],
        )
    )
    recommended_windows = recommended_windows[:5]

    avoid_windows = [
        {
            "hour": h["hour"],
            "label": h["label"],
            "attempts": h["attempts"],
            "success": h["success"],
            "success_rate_pct": h["success_rate_pct"],
            "rate_limit_429_pct": h["rate_limit_429_pct"],
        }
        for h in hourly_out
        if h["sufficient_samples"]
        and ((h["rate_limit_429_pct"] or 0.0) >= 25.0 or (h["success_rate_pct"] or 0.0) == 0.0)
    ]
    avoid_windows.sort(
        key=lambda x: (
            -(x["rate_limit_429_pct"] or 0.0),
            x["success_rate_pct"] or 0.0,
            -x["attempts"],
            x["hour"],
        )
    )
    avoid_windows = avoid_windows[:5]

    by_tier: List[Dict[str, Any]] = []
    for t_name, tb in tier_buckets.items():
        fin = _finalize_bucket(tb, min_samp)
        fin["tier"] = t_name
        t_hours = []
        for hr, hb in enumerate(tier_hour_buckets.get(t_name, [])):
            hfin = _finalize_bucket(hb, min_samp)
            if hfin["sufficient_samples"] and hfin["success"] > 0 and (hfin["rate_limit_429_pct"] or 0.0) < 25.0:
                t_hours.append((-(hfin["success_rate_pct"] or 0.0), -hfin["attempts"], hr, hfin["success_rate_pct"]))
        t_hours.sort()
        fin["best_hours"] = [f"{hr:02d}:00 ({sr:.0f}%)" for _, _, hr, sr in t_hours[:3]]
        by_tier.append(fin)
    by_tier.sort(key=lambda x: (-x["attempts"], x["tier"]))

    by_strategy: List[Dict[str, Any]] = []
    for s_name, sb in strat_buckets.items():
        fin = _finalize_bucket(sb, min_samp)
        fin["strategy"] = s_name
        by_strategy.append(fin)
    by_strategy.sort(key=lambda x: (-x["attempts"], x["strategy"]))

    # Current-hour pacing recommendation for `time_aware` strategy
    cur_local = now_dt.astimezone(target_tz)
    cur_h = hourly_out[cur_local.hour]
    if not cur_h["sufficient_samples"]:
        regime = "insufficient_data"
        rec_poll_s: Optional[float] = None
    elif (cur_h["rate_limit_429_pct"] or 0.0) >= 25.0:
        regime = "rate_limited"
        rec_poll_s = 420.0  # 7 min gentle probe (within 3–8 min window)
    elif (cur_h["success_rate_pct"] or 0.0) >= 20.0:
        regime = "golden"
        rec_poll_s = 35.0  # 30–45s active probing
    else:
        regime = "cold"
        rec_poll_s = 300.0  # 5 min gentle probe (within 3–8 min window)

    current_hour_advice = {
        "hour": cur_local.hour,
        "label": cur_h["label"],
        "attempts": cur_h["attempts"],
        "success": cur_h["success"],
        "success_rate_pct": cur_h["success_rate_pct"],
        "rate_limit_429_pct": cur_h["rate_limit_429_pct"],
        "sufficient_samples": cur_h["sufficient_samples"],
        "regime": regime,
        "recommended_poll_interval_s": rec_poll_s,
    }

    cold_start_note: Optional[str] = None
    if summary["attempts"] == 0:
        cold_start_note = "账本暂无匹配记录（冷启动状态）；可通过 Sniper、submit 或 `colab-studio import-log` 积累数据。"
    elif not recommended_windows:
        cold_start_note = (
            f"尚无满足最小样本阈值 (min_samples={min_samp}) 且有成功记录的黄金时段，避免小样本误判。"
        )

    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "timezone": tz_label,
        "filters": {
            "tier": tier_filter,
            "strategy": strat_filter,
            "days": int(days) if days is not None else None,
            "min_samples": min_samp,
        },
        "ledger_path": str(ledger_path or default_ledger_path()),
        "summary": summary,
        "weekday_vs_weekend": {
            "weekday": _finalize_bucket(weekday_bucket, min_samp),
            "weekend": _finalize_bucket(weekend_bucket, min_samp),
        },
        "by_tier": by_tier,
        "by_strategy": by_strategy,
        "hourly": hourly_out,
        "recommended_windows": recommended_windows,
        "avoid_windows": avoid_windows,
        "current_hour_advice": current_hour_advice,
        "cold_start_note": cold_start_note,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val:.1f}%" if val is not None else "—"


def _fmt_dur(val: Optional[float]) -> str:
    return f"{val:.1f}s" if val is not None else "—"


def render_analytics_markdown(report: Dict[str, Any]) -> str:
    """Render concise, readable Markdown analytics for CLI `stats` & MCP `get_allocation_analytics`."""
    tz = report.get("timezone", DEFAULT_ANALYTICS_TZ)
    flt = report.get("filters") or {}
    s = report.get("summary") or {}

    flt_bits = [f"TZ=`{tz}`", f"min_samples={flt.get('min_samples', DEFAULT_MIN_SAMPLES)}"]
    if flt.get("tier"):
        flt_bits.append(f"tier=`{flt['tier']}`")
    if flt.get("strategy"):
        flt_bits.append(f"strategy=`{flt['strategy']}`")
    if flt.get("days"):
        flt_bits.append(f"last `{flt['days']}d`")

    lines = [
        f"## 📊 Colab 抢卡历史与时段规律 ({' · '.join(flt_bits)})",
        "",
        f"- **总计有效尝试**: `{s.get('attempts', 0)}` 次 | "
        f"**成功**: `{s.get('success', 0)}` ({_fmt_pct(s.get('success_rate_pct'))}) | "
        f"**429 限流**: `{s.get('rate_limited_429', 0)}` ({_fmt_pct(s.get('rate_limit_429_pct'))}) | "
        f"**平均耗时**: `{_fmt_dur(s.get('avg_duration_sec'))}`",
    ]
    if s.get("downgraded_rejected") or s.get("hedged_released"):
        lines.append(
            f"- **策略动作**: 降级拒收 `{s.get('downgraded_rejected', 0)}` · 并行释放 `{s.get('hedged_released', 0)}`"
        )
    if s.get("first_ts_utc") and s.get("last_ts_utc"):
        lines.append(f"- **样本跨度 (UTC)**: `{s['first_ts_utc']}` → `{s['last_ts_utc']}`")
    if s.get("corrupt_lines"):
        lines.append(f"- **已安全跳过损坏行**: `{s['corrupt_lines']}`")

    # Recommended windows
    recs = report.get("recommended_windows") or []
    lines.append("")
    if recs:
        rec_parts = [
            f"`{w['label']}` ({_fmt_pct(w['success_rate_pct'])}, {w['success']}/{w['attempts']})"
            for w in recs
        ]
        lines.append(f"### 🎯 Top 推荐抢卡窗口 (`{tz}`)")
        lines.append("- " + " · ".join(rec_parts))
    elif report.get("cold_start_note"):
        lines.append(f"> ℹ️ {report['cold_start_note']}")

    # Weekday vs Weekend
    ww = report.get("weekday_vs_weekend") or {}
    wd = ww.get("weekday") or {}
    we = ww.get("weekend") or {}
    if wd.get("attempts", 0) or we.get("attempts", 0):
        lines.extend([
            "",
            "### 📅 工作日 vs 周末",
            "| 分组 | 尝试 | 成功 | 成功率 | 429 率 | 平均耗时 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            f"| 工作日 (Mon–Fri) | {wd.get('attempts', 0)} | {wd.get('success', 0)} | {_fmt_pct(wd.get('success_rate_pct'))} | {_fmt_pct(wd.get('rate_limit_429_pct'))} | {_fmt_dur(wd.get('avg_duration_sec'))} |",
            f"| 周末 (Sat–Sun) | {we.get('attempts', 0)} | {we.get('success', 0)} | {_fmt_pct(we.get('success_rate_pct'))} | {_fmt_pct(we.get('rate_limit_429_pct'))} | {_fmt_dur(we.get('avg_duration_sec'))} |",
        ])

    # By Tier
    by_tier = report.get("by_tier") or []
    if by_tier:
        lines.extend([
            "",
            "### 🧩 按卡型对比",
            "| 卡型 | 尝试 | 成功 | 成功率 | 429 率 | 平均耗时 | 推荐时段 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ])
        for row in by_tier:
            bh = ", ".join(row.get("best_hours") or []) or "—"
            lines.append(
                f"| `{row['tier']}` | {row['attempts']} | {row['success']} | "
                f"{_fmt_pct(row.get('success_rate_pct'))} | {_fmt_pct(row.get('rate_limit_429_pct'))} | "
                f"{_fmt_dur(row.get('avg_duration_sec'))} | {bh} |"
            )

    # By Strategy
    by_strat = report.get("by_strategy") or []
    if by_strat:
        lines.extend([
            "",
            "### ♟️ 按策略对比",
            "| 策略 | 尝试 | 成功 | 成功率 | 429 率 | 降级拒收 | 并行释放 | 平均耗时 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in by_strat:
            lines.append(
                f"| `{row['strategy']}` | {row['attempts']} | {row['success']} | "
                f"{_fmt_pct(row.get('success_rate_pct'))} | {_fmt_pct(row.get('rate_limit_429_pct'))} | "
                f"{row.get('downgraded_rejected', 0)} | {row.get('hedged_released', 0)} | "
                f"{_fmt_dur(row.get('avg_duration_sec'))} |"
            )

    # 24h distribution (show active hours with compact bar)
    hourly = [h for h in (report.get("hourly") or []) if h.get("attempts", 0) > 0]
    if hourly:
        lines.extend([
            "",
            f"### 🕒 24 小时分布 (`{tz}`)",
            "| 小时 | 尝试 | 成功 | 成功率 | 429 率 | 耗时 | 置信度 | 分布 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ])
        for h in hourly:
            sr = h.get("success_rate_pct") or 0.0
            blocks = int(round(sr / 10.0))
            bar = "█" * blocks + "░" * (10 - blocks)
            lines.append(
                f"| `{h['label']}` | {h['attempts']} | {h['success']} | "
                f"{_fmt_pct(h.get('success_rate_pct'))} | {_fmt_pct(h.get('rate_limit_429_pct'))} | "
                f"{_fmt_dur(h.get('avg_duration_sec'))} | `{h['confidence']}` | `{bar}` |"
            )

    return "\n".join(lines)
