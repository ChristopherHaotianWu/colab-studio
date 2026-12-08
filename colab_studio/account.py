"""
Colab Account Quota, Proxy Resilience & `agy-colab-panel` Bridge Adapter.

Features:
  1. Queries Google Colab Compute Units (CU) balance, burn rate, subscription
     tier (`FREE` / `PRO` / `PRO+`), eligible accelerators, and active sessions
     via `colab` CLI or OAuth/bridge state.
  2. Environment-aware Zero-TUN proxy detection (HTTP/HTTPS/SOCKS5/WS) inspired
     by `cyscjl/agy-colab-panel`.
  3. Bidirectional `bridge.json` interoperability so `colab-studio` can read
     OAuth/queue/keepalive state from an existing `agy-colab-panel` installation
     and export unified live state back to `bridge.json`.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import UPSTREAM_ATTRIBUTION


@dataclasses.dataclass
class AccountSnapshot:
    tier: str = "UNKNOWN"  # FREE | PRO | PRO+ | UNKNOWN
    cu_balance: Optional[float] = None
    cu_burn_rate_per_hr: Optional[float] = None
    estimated_remaining_hours: Optional[float] = None
    active_sessions: int = 0
    sessions: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    eligible_gpus: List[str] = dataclasses.field(default_factory=list)
    eligible_tpus: List[str] = dataclasses.field(default_factory=list)
    ineligible_gpus: List[str] = dataclasses.field(default_factory=list)
    source: str = "none"  # colab_cli | bridge_json | log_inferred | demo
    proxy_mode: str = "direct"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def detect_proxy_config(explicit_proxy: Optional[str] = None) -> Dict[str, Any]:
    """Detect active HTTP/HTTPS/SOCKS5 proxy without requiring TUN drivers."""
    if explicit_proxy:
        return {"mode": "explicit", "proxy_url": explicit_proxy, "no_proxy": os.environ.get("NO_PROXY", "")}

    for env_key in ("COLAB_STUDIO_PROXY", "AGY_COLAB_PROXY", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(env_key, "").strip()
        if val:
            kind = "socks5" if val.lower().startswith("socks") else "http"
            return {"mode": f"env_{kind}", "env_key": env_key, "proxy_url": val, "no_proxy": os.environ.get("NO_PROXY", "")}

    return {"mode": "direct", "proxy_url": None, "no_proxy": ""}


def build_subprocess_env(explicit_proxy: Optional[str] = None) -> Dict[str, str]:
    env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    pinfo = detect_proxy_config(explicit_proxy)
    if pinfo.get("proxy_url"):
        env["HTTPS_PROXY"] = pinfo["proxy_url"]
        env["HTTP_PROXY"] = pinfo["proxy_url"]
        existing_np = env.get("NO_PROXY") or env.get("no_proxy") or ""
        np_items = [x.strip() for x in existing_np.split(",") if x.strip()]
        for local_host in ("127.0.0.1", "localhost"):
            if local_host not in np_items:
                np_items.append(local_host)
        env["NO_PROXY"] = ",".join(np_items)
    return env


def infer_subscription_tier(cu_balance: Optional[float], eligible_gpus: List[str]) -> str:
    upper = {g.upper() for g in eligible_gpus}
    if "H100" in upper or "G4" in upper or (cu_balance is not None and cu_balance >= 350.0):
        return "PRO+"
    if "A100" in upper or "L4" in upper or (cu_balance is not None and cu_balance > 0.0):
        return "PRO"
    if upper == {"T4"}:
        return "FREE"
    return "UNKNOWN"


def discover_agy_bridge_paths() -> List[Path]:
    """Locate existing `bridge.json` files from `agy-colab-panel` or plugin_data."""
    home = Path.home()
    candidates = [
        home / ".gemini" / "antigravity" / "plugin_data" / "colab-studio" / "bridge.json",
        home / ".gemini" / "antigravity" / "plugin_data" / "agy-colab-panel" / "bridge.json",
        home / ".gemini" / "config" / "plugins" / "agy-colab-panel" / "bridge.json",
    ]
    return [p for p in candidates if p.exists()]


def read_agy_bridge(bridge_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    targets = [bridge_path] if bridge_path else discover_agy_bridge_paths()
    for p in targets:
        if p and p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                continue
    return None


def write_agy_bridge(bridge_path: Path, studio_snapshot: Dict[str, Any]) -> None:
    """Export unified state in a schema backward-compatible with `agy-colab-panel` `bridge.json`."""
    acct = studio_snapshot.get("account") or {}
    gpu = studio_snapshot.get("gpu") or {}
    ka = studio_snapshot.get("keepalive") or {}
    sn = studio_snapshot.get("sniper") or {}
    payload = {
        "bridgeVersion": "1.1-colab-studio",
        "attribution": UPSTREAM_ATTRIBUTION,
        "updatedAt": studio_snapshot.get("updated_at") or now_iso(),
        # Backward-compatible keys expected by agy-colab-panel consumers
        "account": {
            "tier": acct.get("tier", "UNKNOWN"),
            "cuBalance": acct.get("cu_balance"),
            "burnRateHourly": acct.get("cu_burn_rate_per_hr"),
            "remainingHours": acct.get("estimated_remaining_hours"),
            "activeAssignments": acct.get("active_sessions", 0),
            "eligibleGpus": acct.get("eligible_gpus", []),
            "eligibleTpus": acct.get("eligible_tpus", []),
        },
        "runtime": {
            "hasGpu": gpu.get("has_gpu", False),
            "allocationState": gpu.get("allocation_state", "NO_GPU"),
            "sessionName": gpu.get("session_name"),
            "requestedTier": gpu.get("requested_tier"),
            "actualModel": gpu.get("actual_model"),
            "vramUsedGb": gpu.get("vram_used_gb"),
            "vramTotalGb": gpu.get("vram_total_gb"),
            "gpuUtilPct": gpu.get("gpu_util_pct"),
            "memUtilPct": gpu.get("mem_util_pct"),
            "powerW": gpu.get("power_w"),
            "tempC": gpu.get("temp_c"),
        },
        "keepAlive": ka,
        "sniper": sn,
        "diagnostics": studio_snapshot.get("diagnostics", []),
    }
    atomic_write_json(bridge_path, payload)


class ColabAccountAdapter:
    """Unified Colab account & session inspector supporting `colab` CLI and `bridge.json`."""

    def __init__(self, proxy_url: Optional[str] = None, bridge_path: Optional[Path] = None) -> None:
        self.proxy_url = proxy_url
        self.bridge_path = bridge_path

    def has_colab_cli(self) -> bool:
        env = build_subprocess_env(self.proxy_url)
        return shutil.which("colab", path=env.get("PATH")) is not None

    def query_live(self, timeout_s: float = 15.0) -> AccountSnapshot:
        pinfo = detect_proxy_config(self.proxy_url)
        snap = AccountSnapshot(proxy_mode=pinfo["mode"])

        # 1. Try `colab` CLI (`usage` + `sessions`) first if installed
        if self.has_colab_cli():
            env = build_subprocess_env(self.proxy_url)
            try:
                proc = subprocess.run(
                    ["colab", "--logtostderr", "usage"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=env,
                )
                combined = f"{proc.stderr}\n{proc.stdout}"
                if proc.returncode == 0:
                    m_json = re.search(r"Response Body:\s*(?:\)\]\}'\s*)?(\{[^\n]*\})", combined)
                    if m_json:
                        try:
                            data = json.loads(m_json.group(1))
                            snap.cu_balance = float(data["currentBalance"]) if data.get("currentBalance") is not None else None
                            snap.cu_burn_rate_per_hr = float(data["consumptionRateHourly"]) if data.get("consumptionRateHourly") is not None else None
                            snap.active_sessions = int(data.get("assignmentsCount") or 0)
                            snap.eligible_gpus = [str(x).upper() for x in data.get("eligibleGpus", [])]
                            snap.ineligible_gpus = [str(x).upper() for x in data.get("ineligibleGpus", [])]
                            snap.eligible_tpus = [str(x).upper() for x in data.get("eligibleTpus", [])]
                            snap.source = "colab_cli"
                        except Exception:
                            pass
                    if snap.cu_balance is None:
                        m_bal = re.search(r"(?:Current balance|balance)\s*[:=]\s*([0-9.]+)", combined, re.I)
                        m_rate = re.search(r"(?:Usage rate|rate)\s*[:=]\s*([0-9.]+)\s*/\s*hr", combined, re.I)
                        m_cnt = re.search(r"(?:Active assignments|active)\s*[:=]\s*(\d+)", combined, re.I)
                        if m_bal:
                            snap.cu_balance = float(m_bal.group(1))
                            snap.source = "colab_cli"
                        if m_rate:
                            snap.cu_burn_rate_per_hr = float(m_rate.group(1))
                        if m_cnt:
                            snap.active_sessions = int(m_cnt.group(1))
            except Exception:
                pass

            # Also check `colab sessions` for session IDs / accelerators
            try:
                s_proc = subprocess.run(
                    ["colab", "sessions"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=env,
                )
                if s_proc.returncode == 0 and s_proc.stdout.strip():
                    sessions = self._parse_sessions_output(s_proc.stdout)
                    if sessions:
                        snap.sessions = sessions
                        snap.active_sessions = max(snap.active_sessions, len(sessions))
                        snap.source = "colab_cli"
            except Exception:
                pass

        # 2. Fallback or enrich from `bridge.json` (`agy-colab-panel` compatibility)
        bridge = read_agy_bridge(self.bridge_path)
        if bridge:
            b_acct = bridge.get("account") or {}
            if snap.cu_balance is None and b_acct.get("cuBalance") is not None:
                snap.cu_balance = float(b_acct["cuBalance"])
                snap.source = "bridge_json"
            if snap.cu_burn_rate_per_hr is None and b_acct.get("burnRateHourly") is not None:
                snap.cu_burn_rate_per_hr = float(b_acct["burnRateHourly"])
            if not snap.eligible_gpus and b_acct.get("eligibleGpus"):
                snap.eligible_gpus = [str(x).upper() for x in b_acct["eligibleGpus"]]
            if snap.tier == "UNKNOWN" and b_acct.get("tier"):
                snap.tier = str(b_acct["tier"])

        if snap.tier == "UNKNOWN":
            snap.tier = infer_subscription_tier(snap.cu_balance, snap.eligible_gpus)
        if snap.cu_balance is not None and snap.cu_burn_rate_per_hr and snap.cu_burn_rate_per_hr > 0.05:
            snap.estimated_remaining_hours = round(snap.cu_balance / snap.cu_burn_rate_per_hr, 1)
        return snap

    @staticmethod
    def _parse_sessions_output(stdout: str) -> List[Dict[str, Any]]:
        sessions: List[Dict[str, Any]] = []
        for raw in stdout.splitlines():
            ln = raw.strip()
            low = ln.lower()
            if (
                not ln
                or low.startswith((
                    "no active", "no sessions", "name", "---", "===",
                    "session", "[colab]", "error:", "warning:", "usage:",
                ))
                or "no active sessions" in low
                or "no sessions found" in low
                or "error:" in low
            ):
                continue
            parts = ln.split()
            if parts:
                sess_name = parts[0].strip("[]")
                if not sess_name or sess_name.lower() in ("colab", "error", "warning"):
                    continue
                gpu_guess: Optional[str] = None
                # 1. Prefer explicit `Hardware: <ACCEL>` field so session names like `studio-h100-...` never spoof GPU tier
                m_hw = re.search(r"\bHardware\s*:\s*([A-Za-z0-9_-]+)", ln, re.I)
                if m_hw:
                    hw_tok = m_hw.group(1).strip().upper()
                    if hw_tok in ("H100", "G4", "A100", "L4", "T4", "V6E1", "V5E1"):
                        gpu_guess = hw_tok
                    elif hw_tok in ("CPU", "NONE", "N/A"):
                        gpu_guess = "CPU"
                else:
                    # 2. Strip the first column (session name) before scanning metadata columns
                    meta_rest = " ".join(parts[1:]).upper()
                    if meta_rest:
                        for tier in ("H100", "G4", "A100", "L4", "T4", "V6E1", "V5E1"):
                            if re.search(rf"\b{tier}\b", meta_rest):
                                gpu_guess = tier
                                break
                sessions.append({"name": sess_name, "accelerator": gpu_guess, "raw": ln})
        return sessions
