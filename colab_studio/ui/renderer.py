"""
Single-File Zero-CDN HTML Assembler for Colab Studio.

Reads the modular frontend assets (`template.html`, `styles.css`,
`hover_cards.js`, `charts.js`, `mcp_bridge.js`, `app.js`) and embeds the initial
telemetry snapshot + metric catalog into one self-contained HTML document that
satisfies Antigravity MCP App CSP (`default-src 'none'`), local `:8765` live
serving, and offline `.html` snapshot sharing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..catalog import ACCELERATOR_SPECS, METRIC_CATALOG, PROFILES

UI_DIR = Path(__file__).resolve().parent


def load_ui_assets() -> Dict[str, str]:
    return {
        "template": (UI_DIR / "template.html").read_text(encoding="utf-8"),
        "css": (UI_DIR / "styles.css").read_text(encoding="utf-8"),
        "js": "\n\n".join([
            (UI_DIR / "hover_cards.js").read_text(encoding="utf-8"),
            (UI_DIR / "charts.js").read_text(encoding="utf-8"),
            (UI_DIR / "mcp_bridge.js").read_text(encoding="utf-8"),
            (UI_DIR / "app.js").read_text(encoding="utf-8"),
        ]),
    }


def render_studio_html(
    snapshot: Dict[str, Any],
    live_http: bool = False,
    refresh_s: int = 4,
    custom_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
    preloaded_assets: Optional[Dict[str, str]] = None,
) -> str:
    assets = preloaded_assets or load_ui_assets()
    merged_metrics = dict(METRIC_CATALOG)
    if custom_catalog:
        merged_metrics.update(custom_catalog)

    catalog_payload = {
        "profiles": PROFILES,
        "accelerators": ACCELERATOR_SPECS,
        "metrics": merged_metrics,
    }
    # Escape `</script>` inside JSON to prevent premature script tag termination
    snap_json = json.dumps(snapshot, ensure_ascii=False).replace("</", "<\\/")
    cat_json = json.dumps(catalog_payload, ensure_ascii=False).replace("</", "<\\/")

    bootstrap = (
        f"window.STUDIO_LIVE_HTTP = { 'true' if live_http else 'false' };\n"
        f"window.STUDIO_REFRESH_S = { int(refresh_s) };\n"
        f"window.STUDIO_CATALOG = {cat_json};\n"
        f"window.INITIAL_SNAPSHOT = {snap_json};"
    )

    html = assets["template"]
    html = html.replace("/*__INLINE_CSS__*/", assets["css"])
    html = html.replace("/*__INLINE_BOOTSTRAP_DATA__*/", bootstrap)
    html = html.replace("/*__INLINE_JS__*/", assets["js"])
    return html
