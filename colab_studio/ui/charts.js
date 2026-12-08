/* High-DPI Canvas Chart Engine with Compute-Bubble Overlay & Time-Synced Crosshair */
(function () {
  const REGISTRY = [];
  let syncRatio = null; // Normalized [0, 1] x-position shared across all active charts

  function clearRegistry() {
    REGISTRY.length = 0;
  }

  function redrawAllSynced() {
    for (let i = 0; i < REGISTRY.length; i++) {
      REGISTRY[i].paint();
    }
  }

  function fmtNum(v) {
    if (v == null || Number.isNaN(v)) return "—";
    const abs = Math.abs(v);
    if (abs >= 1000) return v.toFixed(0);
    if (abs >= 10) return v.toFixed(1);
    if (abs >= 1) return v.toFixed(3);
    if (abs === 0) return "0";
    return v.toExponential(2);
  }

  /**
   * Draw an interactive single-series OR dual-series overlay chart.
   * opts: {
   *   canvasId, primaryKey, primaryPts: [{x, y, ts}], primaryColor,
   *   secondaryKey?, secondaryPts?: [{x, y, ts}], secondaryColor?,
   *   shadeGapAbove?: number (e.g. 22 -> shades Compute Bubble when primary - secondary > 22!),
   *   fixedRange?: [minY, maxY], thresholdY?: {value, label, color}, emptyText
   * }
   */
  function mountChart(opts) {
    const canvas = document.getElementById(opts.canvasId);
    if (!canvas) return;

    const pPts = opts.primaryPts || [];
    const sPts = opts.secondaryPts || [];

    function paint() {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(160, rect.width || 300);
      const h = Math.max(110, rect.height || 175);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      if (!pPts.length && !sPts.length) {
        ctx.fillStyle = "#64748b";
        ctx.font = "11.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(opts.emptyText || "等待实时遥测点...", w / 2, h / 2);
        ctx.restore();
        return;
      }

      const padL = 40, padR = 12, padT = 12, padB = 22;
      const cw = Math.max(40, w - padL - padR);
      const ch = Math.max(40, h - padT - padB);

      const allY = [];
      pPts.forEach(p => allY.push(p.y));
      sPts.forEach(p => allY.push(p.y));
      if (opts.thresholdY) allY.push(opts.thresholdY.value);

      let minY, maxY;
      if (opts.fixedRange) {
        minY = opts.fixedRange[0];
        maxY = opts.fixedRange[1];
      } else {
        minY = Math.min.apply(null, allY);
        maxY = Math.max.apply(null, allY);
        if (maxY - minY < 1e-6) {
          minY -= 1;
          maxY += 1;
        } else {
          const margin = (maxY - minY) * 0.1;
          minY -= margin;
          maxY += margin;
        }
      }

      const basePts = pPts.length >= sPts.length ? pPts : sPts;
      const n = basePts.length;
      const xOfIdx = (i, len) => padL + (len <= 1 ? cw / 2 : (i / (len - 1)) * cw);
      const yOfVal = (v) => padT + ch - ((v - minY) / Math.max(1e-9, maxY - minY)) * ch;

      // Grid lines
      ctx.strokeStyle = "rgba(148, 163, 184, 0.13)";
      ctx.lineWidth = 1;
      ctx.fillStyle = "#64748b";
      ctx.font = "10px monospace";
      ctx.textAlign = "right";
      for (let g = 0; g <= 3; g++) {
        const gy = padT + (g / 3) * ch;
        const gv = maxY - (g / 3) * (maxY - minY);
        ctx.beginPath();
        ctx.moveTo(padL, gy);
        ctx.lineTo(padL + cw, gy);
        ctx.stroke();
        ctx.fillText(fmtNum(gv), padL - 5, gy + 3);
      }

      // Optional warning threshold line (e.g. 82°C thermal wall)
      if (opts.thresholdY) {
        const ty = yOfVal(opts.thresholdY.value);
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = opts.thresholdY.color || "rgba(239, 68, 68, 0.7)";
        ctx.beginPath();
        ctx.moveTo(padL, ty);
        ctx.lineTo(padL + cw, ty);
        ctx.stroke();
        ctx.fillStyle = opts.thresholdY.color || "#ef4444";
        ctx.textAlign = "left";
        ctx.fillText(opts.thresholdY.label || "", padL + 4, Math.max(11, ty - 3));
        ctx.restore();
      }

      // Compute-Bubble Gap Shading when primary (GPU Util %) >> secondary (Power % TDP)
      if (opts.shadeGapAbove != null && pPts.length > 1 && sPts.length === pPts.length) {
        ctx.save();
        for (let i = 0; i < pPts.length - 1; i++) {
          const gap0 = pPts[i].y - sPts[i].y;
          const gap1 = pPts[i + 1].y - sPts[i + 1].y;
          if (gap0 > opts.shadeGapAbove || gap1 > opts.shadeGapAbove) {
            ctx.fillStyle = "rgba(239, 68, 68, 0.22)";
            ctx.beginPath();
            ctx.moveTo(xOfIdx(i, pPts.length), yOfVal(pPts[i].y));
            ctx.lineTo(xOfIdx(i + 1, pPts.length), yOfVal(pPts[i + 1].y));
            ctx.lineTo(xOfIdx(i + 1, pPts.length), yOfVal(sPts[i + 1].y));
            ctx.lineTo(xOfIdx(i, pPts.length), yOfVal(sPts[i].y));
            ctx.closePath();
            ctx.fill();
          }
        }
        ctx.restore();
      }

      function drawSeries(pts, color, fillAlpha) {
        if (!pts.length) return;
        if (fillAlpha && pts.length > 1) {
          ctx.save();
          ctx.fillStyle = color;
          ctx.globalAlpha = fillAlpha;
          ctx.beginPath();
          ctx.moveTo(xOfIdx(0, pts.length), padT + ch);
          for (let i = 0; i < pts.length; i++) {
            ctx.lineTo(xOfIdx(i, pts.length), yOfVal(pts[i].y));
          }
          ctx.lineTo(xOfIdx(pts.length - 1, pts.length), padT + ch);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < pts.length; i++) {
          const px = xOfIdx(i, pts.length);
          const py = yOfVal(pts[i].y);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      if (sPts.length) drawSeries(sPts, opts.secondaryColor || "#22c55e", 0.13);
      drawSeries(pPts, opts.primaryColor || "#38bdf8", sPts.length ? 0.0 : 0.14);

      // X-axis endpoints
      ctx.fillStyle = "#64748b";
      ctx.font = "10px monospace";
      ctx.textAlign = "left";
      ctx.fillText("#" + basePts[0].x, padL, h - 5);
      ctx.textAlign = "right";
      ctx.fillText("#" + basePts[n - 1].x, padL + cw, h - 5);

      // Time-Synced Multi-Chart Crosshair
      if (syncRatio != null && n > 0) {
        const idx = Math.max(0, Math.min(n - 1, Math.round(syncRatio * (n - 1))));
        const cx = xOfIdx(idx, n);
        ctx.save();
        ctx.strokeStyle = "rgba(248, 250, 252, 0.45)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(cx, padT);
        ctx.lineTo(cx, padT + ch);
        ctx.stroke();
        ctx.restore();

        if (pPts.length) {
          const pi = Math.min(pPts.length - 1, Math.round(syncRatio * (pPts.length - 1)));
          ctx.fillStyle = opts.primaryColor || "#38bdf8";
          ctx.beginPath();
          ctx.arc(xOfIdx(pi, pPts.length), yOfVal(pPts[pi].y), 4, 0, Math.PI * 2);
          ctx.fill();
        }
        if (sPts.length) {
          const si = Math.min(sPts.length - 1, Math.round(syncRatio * (sPts.length - 1)));
          ctx.fillStyle = opts.secondaryColor || "#22c55e";
          ctx.beginPath();
          ctx.arc(xOfIdx(si, sPts.length), yOfVal(sPts[si].y), 4, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.restore();
    }

    canvas.onmousemove = function (ev) {
      const basePts = pPts.length >= sPts.length ? pPts : sPts;
      if (!basePts.length) return;
      const rect = canvas.getBoundingClientRect();
      const padL = 40, padR = 12;
      const cw = Math.max(40, rect.width - padL - padR);
      const rel = Math.max(0, Math.min(1, (ev.clientX - rect.left - padL) / cw));
      syncRatio = rel;
      redrawAllSynced();

      const pi = pPts.length ? Math.min(pPts.length - 1, Math.round(rel * (pPts.length - 1))) : -1;
      const si = sPts.length ? Math.min(sPts.length - 1, Math.round(rel * (sPts.length - 1))) : -1;
      const pMeta = window.StudioTip.getMeta(opts.primaryKey);
      let badge = "";
      if (pi >= 0) badge = fmtNum(pPts[pi].y) + (pMeta.unit ? " " + pMeta.unit : "");
      if (si >= 0 && opts.secondaryKey) {
        const sMeta = window.StudioTip.getMeta(opts.secondaryKey);
        badge += " | " + fmtNum(sPts[si].y) + (sMeta.unit ? " " + sMeta.unit : "");
      }
      const ys = pPts.map(x => x.y);
      const stats = ys.length
        ? "step=#" + pPts[pi].x + " · min=" + fmtNum(Math.min.apply(null, ys)) +
          " · avg=" + fmtNum(ys.reduce((a, b) => a + b, 0) / ys.length) +
          " · max=" + fmtNum(Math.max.apply(null, ys)) +
          (si >= 0 && pi >= 0 && opts.shadeGapAbove != null ? " · 空洞=" + fmtNum(pPts[pi].y - sPts[si].y) + "%" : "")
        : "";
      window.StudioTip.showMetric(ev, opts.primaryKey, badge, stats);
    };

    canvas.onmouseleave = function () {
      syncRatio = null;
      redrawAllSynced();
      window.StudioTip.hide();
    };

    REGISTRY.push({ paint: paint });
    paint();
  }

  window.StudioCharts = {
    clear: clearRegistry,
    mount: mountChart,
    redrawAll: redrawAllSynced
  };
})();
