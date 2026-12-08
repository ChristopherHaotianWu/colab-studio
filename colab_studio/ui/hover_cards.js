/* Dual-Layer Hover Educational Diagnostic Tooltip Controller */
(function () {
  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/\\/g, "&#92;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getMeta(key) {
    const cat = (window.STUDIO_CATALOG && window.STUDIO_CATALOG.metrics) || {};
    if (cat[key]) return cat[key];
    return {
      title: key + " (Custom Metric)",
      unit: "",
      value: "自动发现的自定义业务曲线 `" + key + "`。",
      healthy: "保持预期收敛或稳态波动。",
      anomaly: "结合同步时间轴上的 GPU 功耗与显存带宽排查尖刺。"
    };
  }

  function positionTip(ev) {
    const el = document.getElementById("hover-tip");
    if (!el || el.style.display === "none") return;
    const pad = 14;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const rect = el.getBoundingClientRect();
    let x = ev.clientX + pad;
    let y = ev.clientY + pad;
    if (x + rect.width > vw - 8) x = Math.max(8, ev.clientX - rect.width - pad);
    if (y + rect.height > vh - 8) y = Math.max(8, ev.clientY - rect.height - pad);
    el.style.left = x + "px";
    el.style.top = y + "px";
  }

  window.StudioTip = {
    esc: esc,
    getMeta: getMeta,
    move: positionTip,
    hide: function () {
      const el = document.getElementById("hover-tip");
      if (el) el.style.display = "none";
    },
    showMetric: function (ev, metricKey, liveBadge, statsLine) {
      const el = document.getElementById("hover-tip");
      if (!el) return;
      const m = getMeta(metricKey);
      el.innerHTML =
        '<div class="ht-title"><span>📊 ' + esc(m.title) + "</span>" +
        (liveBadge ? '<span class="ht-val">' + esc(liveBadge) + "</span>" : "") +
        "</div>" +
        (statsLine ? '<div style="font-family:var(--mono);font-size:11px;color:#94a3b8;margin-bottom:5px">' + esc(statsLine) + "</div>" : "") +
        '<div class="ht-row"><span class="ht-tag">💡 指标价值：</span>' + esc(m.value) + "</div>" +
        '<div class="ht-row"><span class="ht-tag">✅ 健康形态：</span>' + esc(m.healthy) + "</div>" +
        '<div class="ht-row"><span class="ht-tag">🛠️ 异常排障：</span>' + esc(m.anomaly) + "</div>";
      el.style.display = "block";
      positionTip(ev);
    },
    showCustom: function (ev, title, badge, body, extra) {
      const el = document.getElementById("hover-tip");
      if (!el) return;
      el.innerHTML =
        '<div class="ht-title"><span>' + esc(title) + "</span>" +
        (badge ? '<span class="ht-val">' + esc(badge) + "</span>" : "") +
        "</div>" +
        '<div class="ht-row">' + esc(body) + "</div>" +
        (extra ? '<div class="ht-row" style="color:#94a3b8">' + esc(extra) + "</div>" : "");
      el.style.display = "block";
      positionTip(ev);
    }
  };
})();
