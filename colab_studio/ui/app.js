/* Main Dual-Mode UI Controller for Colab Studio (Aux Side-Pane + Full Observatory) */
(function () {
  const COLORS = ["#38bdf8", "#22c55e", "#f97316", "#a78bfa", "#f59e0b", "#ec4899", "#14b8a6", "#eab308"];
  const esc = window.StudioTip.esc;

  let SNAP = window.INITIAL_SNAPSHOT || {};
  const enabledProfiles = new Set(SNAP.active_profiles || ["colab", "hardware"]);
  const pinnedMetrics = new Set(SNAP.pinned_metrics || []);
  let activeBottomTab = "events"; // events | logs | cost
  let paused = false;
  let countdown = window.STUDIO_REFRESH_S || 4;
  let compactForced = window.innerWidth <= 560;

  if (compactForced) document.body.classList.add("compact-mode");

  function showToast(text) {
    let el = document.getElementById("toast-banner");
    if (!el) {
      el = document.createElement("div");
      el.id = "toast-banner";
      el.style.cssText = "position:fixed;bottom:18px;right:18px;z-index:1300;background:#0f172a;color:#38bdf8;border:1px solid #38bdf8;padding:8px 14px;border-radius:9px;font-size:12px;box-shadow:0 10px 25px rgba(0,0,0,0.5)";
      document.body.appendChild(el);
    }
    el.textContent = text;
    el.style.display = "block";
    setTimeout(function () { el.style.display = "none"; }, 3200);
  }

  function applyIncomingSnapshot(nextSnap) {
    if (!nextSnap || typeof nextSnap !== "object") return;
    SNAP = nextSnap;
    if (SNAP.auto_profile_mode && Array.isArray(SNAP.active_profiles)) {
      SNAP.active_profiles.forEach(function (p) { enabledProfiles.add(p); });
    }
    renderAll();
  }

  function toggleCompactMode() {
    compactForced = !document.body.classList.contains("compact-mode");
    document.body.classList.toggle("compact-mode", compactForced);
    document.getElementById("btn-layout").textContent = compactForced ? "⤢ 全屏工作台" : "◫ 紧凑边栏态";
    setTimeout(window.StudioCharts.redrawAll, 30);
  }

  function toggleProfile(pid) {
    if (enabledProfiles.has(pid) && enabledProfiles.size > 1) enabledProfiles.delete(pid);
    else enabledProfiles.add(pid);
    window.StudioBridge.invokeAction("configure_view", { profiles: Array.from(enabledProfiles) });
    renderAll();
  }

  function togglePinnedMetric(mk) {
    if (pinnedMetrics.has(mk)) pinnedMetrics.delete(mk);
    else pinnedMetrics.add(mk);
    window.StudioBridge.invokeAction("configure_view", { pinned_metrics: Array.from(pinnedMetrics) });
    renderAll();
  }

  async function onToggleKeepAlive() {
    const cur = (SNAP.keepalive && SNAP.keepalive.enabled) || false;
    const next = await window.StudioBridge.invokeAction("toggle_keepalive", { enable: !cur });
    if (next) applyIncomingSnapshot(next);
    else {
      SNAP.keepalive = Object.assign({}, SNAP.keepalive || {}, { enabled: !cur });
      renderAll();
    }
    showToast(!cur ? "已开启 4 分钟双态无感保活" : "已暂停后台保活");
  }

  async function onDiagnoseAlert(idx) {
    const al = (SNAP.diagnostics || [])[idx];
    if (!al) return;
    const g = SNAP.gpu || {};
    const r = SNAP.runtime || {};
    const prompt =
      "[Colab Studio 异常诊断请求]\n" +
      "- 诊断码: " + al.id + " (" + al.severity.toUpperCase() + ")\n" +
      "- 现象: " + al.title + "\n" +
      "- 详情: " + al.detail + "\n" +
      "- 当前硬件: " + (g.actual_model || g.requested_tier || "未知") +
      " | GPU Util=" + (g.gpu_util_pct ?? "—") + "%" +
      " | MemBW=" + (g.mem_util_pct ?? "—") + "%" +
      " | VRAM=" + (g.vram_used_gb ?? "—") + "/" + (g.vram_total_gb ?? "—") + "GB" +
      " | Power=" + (g.power_w ?? "—") + "W (" + (g.power_tdp_pct ?? "—") + "% TDP)" +
      " | Stage=" + (r.current_stage || r.status || "—") + "\n" +
      "请结合我当前项目代码定位该瓶颈根因并给出具体参数/代码修改建议。";
    const mode = await window.StudioBridge.askAgentToDiagnose(prompt);
    if (mode === "context_attached") showToast("已将异常上下文挂载到你的下一条 Antigravity 对话胶囊！");
    else if (mode === "message_sent") showToast("已发送诊断请求到当前 Antigravity 对话！");
    else showToast("已复制结构化异常诊断上下文到剪贴板，可直接粘贴发给 Agent！");
  }

  async function submitSniperForm() {
    const tiersRaw = document.getElementById("sn-tiers").value || "H100,G4,A100,L4,T4";
    const minVram = parseFloat(document.getElementById("sn-vram").value || "0");
    const interval = parseFloat(document.getElementById("sn-interval").value || "45");
    const minCu = parseFloat(document.getElementById("sn-mincu").value || "50");
    const dropOom = document.getElementById("sn-oom").checked;
    const dryRun = document.getElementById("sn-dry").checked;
    const candidates = tiersRaw.split(",").map(function (s) { return s.trim().toUpperCase(); }).filter(Boolean);

    const next = await window.StudioBridge.invokeAction("start_sniper", {
      candidates: candidates,
      min_vram_gb: minVram,
      poll_interval_s: interval,
      min_cu_balance: minCu,
      drop_on_oom: dropOom,
      dry_run: dryRun
    });
    if (next) applyIncomingSnapshot(next);
    showToast("Sniper 自动排队已启动: " + candidates.join(" -> "));
  }

  async function stopSniperNow(release) {
    const next = await window.StudioBridge.invokeAction("stop_sniper", { release_session: !!release });
    if (next) applyIncomingSnapshot(next);
    showToast(release ? "已停止队列并释放 Colab 会话" : "已停止 Sniper 排队");
  }

  function renderProfileChips() {
    const profs = (window.STUDIO_CATALOG && window.STUDIO_CATALOG.profiles) || {};
    document.getElementById("profile-chips").innerHTML = Object.keys(profs).map(function (pid) {
      const info = profs[pid];
      const on = enabledProfiles.has(pid);
      return (
        '<span class="chip ' + (on ? "on" : "") + '" ' +
        'onclick="StudioApp.toggleProfile(\'' + esc(pid) + '\')" ' +
        'onmouseenter="StudioTip.showCustom(event,\'场景模块：' + esc(info.label) + '\',\'--profile ' + esc(pid) + '\',\'' + esc(info.description) + '\')" ' +
        'onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">' +
        (on ? "✓ " : "") + esc(info.label) + "</span>"
      );
    }).join("");
  }

  function renderAlerts() {
    const alerts = SNAP.diagnostics || [];
    const btnLabel = window.StudioBridge.canMessageAgent() ? "🤖 让 Agent 分析" : "📋 复制诊断给 Agent";
    document.getElementById("alerts-box").innerHTML = alerts.map(function (al, idx) {
      const icon = al.severity === "critical" ? "🔴" : (al.severity === "warning" ? "🟡" : "🔵");
      return (
        '<div class="alert-card ' + esc(al.severity) + '">' +
          "<div>" +
            '<div class="alert-title">' + icon + " [" + esc(al.id) + "] " + esc(al.title) + "</div>" +
            '<div class="alert-detail">' + esc(al.detail) + "</div>" +
            '<div class="alert-action"><strong>建议动作：</strong>' + esc(al.action) + "</div>" +
          "</div>" +
          '<button class="primary" style="flex-shrink:0" onclick="StudioApp.diagnoseAlert(' + idx + ')">' + btnLabel + "</button>" +
        "</div>"
      );
    }).join("");
  }

  function renderKpis() {
    const g = SNAP.gpu || {};
    const a = SNAP.account || {};
    const r = SNAP.runtime || {};
    const ka = SNAP.keepalive || {};

    const stMap = {
      ALLOCATED_RUNNING: ["g", "有卡 · 运行中"],
      ALLOCATED_IDLE: ["b", "有卡 · 待命中"],
      QUEUING: ["y", "无卡 · Sniper 排队"],
      NO_GPU: ["n", "无卡 (CPU / 空闲)"],
      STOPPED: ["n", "已安全释放"],
      STALE_UNKNOWN: ["r", "心跳超时"],
      ERROR_ABORTED: ["r", "异常中止"]
    };
    const pair = stMap[g.allocation_state] || ["n", g.allocation_state || "UNKNOWN"];
    const vramStr = (g.vram_used_gb != null && g.vram_total_gb != null)
      ? g.vram_used_gb + " / " + g.vram_total_gb + " GB (" + (g.vram_alloc_pct ?? "—") + "%)"
      : (g.vram_total_gb != null ? g.vram_total_gb + " GB (标称)" : "—");
    const cuStr = a.cu_balance != null ? Number(a.cu_balance).toFixed(2) + " CU" : "CU —";
    const burnStr = a.cu_burn_rate_per_hr ? " (-" + Number(a.cu_burn_rate_per_hr).toFixed(2) + "/h" + (a.estimated_remaining_hours ? " · ~" + a.estimated_remaining_hours + "h" : "") + ")" : "";
    const pct = r.progress_pct != null ? Number(r.progress_pct) : 0;
    const etaStr = r.eta_s != null ? " · ETA " + Math.round(r.eta_s / 60) + "m" : "";
    const kaMode = ka.enabled ? ("4m保活开启 · 空闲回收 " + (ka.idle_remaining_min ?? 90) + "m") : "保活未开启 (点击顶栏开启)";

    document.getElementById("kpi-grid").innerHTML =
      // KPI 1: Allocation
      '<div class="card" onmouseenter="StudioTip.showCustom(event,\'1. 是否有卡 (GPU Allocation State)\',\'' + esc(g.allocation_state) + '\',\'绿灯=持有活跃 Colab GPU 会话；黄灯=Sniper 正在自动排队重试申请；灰灯=已安全释放确认 active=0；红灯=心跳超 240s 疑似卡死。\')" onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">' +
        '<div class="card-hdr"><span class="title-hover">1. 是否有卡 <span class="qmark">?</span></span><span class="pill">' + esc(g.allocation_state) + "</span></div>" +
        '<div class="kpi-val"><span class="dot ' + pair[0] + '"></span>' + esc(pair[1]) + "</div>" +
        '<div class="kpi-sub">' + (g.session_name ? "Session: " + esc(g.session_name) : (g.alloc_round ? "排队第 " + g.alloc_round + "/" + g.alloc_max_rounds + " 轮 (" + esc(g.requested_tier || "GPU") + ")" : "活跃会话: " + (a.active_sessions ?? 0))) + "</div>" +
      "</div>" +
      // KPI 2: Card & Cost
      '<div class="card" onmouseenter="StudioTip.showMetric(event,\'cu_balance\',\'' + esc(cuStr) + '\',\'套餐: ' + esc(a.tier || "UNKNOWN") + " | 显存: " + esc(vramStr) + '\')" onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">' +
        '<div class="card-hdr"><span class="title-hover">2. 什么卡 & 算力账本 <span class="qmark">?</span></span><span class="pill">' + esc((a.tier && a.tier !== "UNKNOWN" ? a.tier + " · " : "") + cuStr) + "</span></div>" +
        '<div class="kpi-val">' + esc(g.actual_model || g.requested_tier || "未分配显卡") + "</div>" +
        '<div class="kpi-sub">VRAM: ' + esc(vramStr) + esc(burnStr) + "</div>" +
      "</div>" +
      // KPI 3: Pipeline & Progress
      '<div class="card" onmouseenter="StudioTip.showCustom(event,\'3. 运行状态与阶段进度\',\'' + esc(r.status) + " (" + pct + '%)\',\'零侵入解析日志中的 Stage 流水线、step X/Y、epoch X/Y 与实时子任务进度并推算 ETA。\')" onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">' +
        '<div class="card-hdr"><span class="title-hover">3. 运行状态 <span class="qmark">?</span></span><span class="pill">' + esc(r.status) + " · " + pct + "%" + esc(etaStr) + "</span></div>" +
        '<div class="kpi-val" style="font-size:14.5px">' + esc(r.current_stage || r.status || "IDLE") + "</div>" +
        '<div class="kpi-sub">' + esc(r.current_task || SNAP.command || "等待任务流...") + "</div>" +
        '<div class="prog-track"><div class="prog-fill" style="width:' + Math.min(100, Math.max(0, pct)) + '%"></div></div>' +
      "</div>" +
      // KPI 4: Keep-Alive & Silicon Health
      '<div class="card" onmouseenter="StudioTip.showCustom(event,\'4. 双态无感保活 & 硬件健康\',\'心跳 ' + esc(r.heartbeat_health) + '\',\'融合 cyscjl/agy-colab-panel 4 分钟双态保活机制（空闲核静默续命、繁忙核只读探测不打断训练），同时监控温控降频与 ECC 双比特坏卡错误。\')" onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">' +
        '<div class="card-hdr"><span class="title-hover">4. 保活 & 硬件健康 <span class="qmark">?</span></span><span class="pill">' + esc(r.heartbeat_health || "UNKNOWN") + "</span></div>" +
        '<div class="kpi-val" style="font-size:14.5px">' + (r.heartbeat_age_s != null ? r.heartbeat_age_s + "s 前心跳" : "等待首次心跳") +
          (g.power_w != null ? " · " + g.power_w + "W" : "") + (g.temp_c != null ? " · " + g.temp_c + "°C" : "") + "</div>" +
        '<div class="kpi-sub">' + esc(kaMode) + " · ECC:" + (g.ecc_dbe ?? 0) + "</div>" +
      "</div>";
  }

  function renderHardwareSection() {
    const sec = document.getElementById("sec-hardware");
    if (!enabledProfiles.has("hardware")) {
      sec.style.display = "none";
      return;
    }
    sec.style.display = "block";
    const hw = SNAP.hw_series || [];
    const g = SNAP.gpu || {};

    document.getElementById("hw-meta-pill").textContent = hw.length
      ? hw.length + " 组硬件采样 · 鼠标划过任意曲线联动时间准星"
      : "等待 __GPU_TELEMETRY__ 或 --probe-gpu 硬件采样";

    const uPts = hw.filter(x => x.gpu_util_pct != null).map((x, i) => ({ x: x.idx || i + 1, y: Number(x.gpu_util_pct), ts: x.ts }));
    const pPts = hw.filter(x => x.power_tdp_pct != null).map((x, i) => ({ x: x.idx || i + 1, y: Number(x.power_tdp_pct), ts: x.ts }));
    const mPts = hw.filter(x => x.mem_util_pct != null).map((x, i) => ({ x: x.idx || i + 1, y: Number(x.mem_util_pct), ts: x.ts }));
    const vPts = hw.filter(x => x.vram_alloc_pct != null).map((x, i) => ({ x: x.idx || i + 1, y: Number(x.vram_alloc_pct), ts: x.ts }));
    const tPts = hw.filter(x => x.temp_c != null).map((x, i) => ({ x: x.idx || i + 1, y: Number(x.temp_c), ts: x.ts }));

    const bubbleNow = (g.gpu_util_pct != null && g.power_tdp_pct != null)
      ? Math.max(0, Math.round(g.gpu_util_pct - g.power_tdp_pct)) + "% 空洞"
      : "—";

    document.getElementById("hw-grid").innerHTML =
      // Overlay Card 1: Compute Bubble (GPU Util % vs Power % TDP)
      '<div class="card">' +
        '<div class="card-hdr">' +
          '<span class="title-hover" onmouseenter="StudioTip.showMetric(event,\'power_tdp_pct\',\'空洞: ' + esc(bubbleNow) + '\')" onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">真假负载叠加图 (Util% vs Power TDP%) <span class="qmark">?</span></span>' +
          '<span class="pill">' + (g.gpu_util_pct ?? "—") + "% / " + (g.power_tdp_pct ?? "—") + "% TDP</span>" +
        "</div>" +
        '<div class="legend-row">' +
          '<span class="legend-item"><span class="swatch" style="background:#38bdf8"></span>GPU Util %</span>' +
          '<span class="legend-item"><span class="swatch" style="background:#22c55e"></span>Power / TDP %</span>' +
          '<span class="legend-item"><span class="swatch" style="background:rgba(239,68,68,0.65);height:7px"></span>红色阴影=假忙算力空洞</span>' +
        "</div>" +
        '<canvas id="cv-hw-bubble" class="chart-canvas"></canvas>' +
      "</div>" +
      // Overlay Card 2: Memory Access BW % vs VRAM Allocated %
      '<div class="card">' +
        '<div class="card-hdr">' +
          '<span class="title-hover" onmouseenter="StudioTip.showMetric(event,\'mem_util_pct\',\'MemBW: ' + (g.mem_util_pct ?? "—") + '%\')" onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">访存带宽 BW% vs 显存容量 VRAM% <span class="qmark">?</span></span>' +
          '<span class="pill">BW ' + (g.mem_util_pct ?? "—") + "% · VRAM " + (g.vram_alloc_pct ?? "—") + "%</span>" +
        "</div>" +
        '<div class="legend-row">' +
          '<span class="legend-item"><span class="swatch" style="background:#a78bfa"></span>显存带宽 MemBW %</span>' +
          '<span class="legend-item"><span class="swatch" style="background:#f59e0b"></span>显存容量 VRAM %</span>' +
        "</div>" +
        '<canvas id="cv-hw-mem" class="chart-canvas"></canvas>' +
      "</div>" +
      // Card 3: Core Temperature & 82°C Thermal Wall
      '<div class="card">' +
        '<div class="card-hdr">' +
          '<span class="title-hover" onmouseenter="StudioTip.showMetric(event,\'temp_c\',\'' + (g.temp_c ?? "—") + ' °C\')" onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">核心温度 °C & 82°C 降频红线 <span class="qmark">?</span></span>' +
          '<span class="pill">' + (g.temp_c ?? "—") + "°C · " + (g.sm_clock_mhz ?? "—") + " MHz</span>" +
        "</div>" +
        '<div class="legend-row">' +
          '<span class="legend-item"><span class="swatch" style="background:#f97316"></span>Temp °C</span>' +
          '<span class="legend-item"><span class="swatch" style="background:#ef4444"></span>82°C 温控降频阈值</span>' +
        "</div>" +
        '<canvas id="cv-hw-temp" class="chart-canvas"></canvas>' +
      "</div>";

    window.StudioCharts.mount({
      canvasId: "cv-hw-bubble",
      primaryKey: "gpu_util_pct",
      primaryPts: uPts,
      primaryColor: "#38bdf8",
      secondaryKey: "power_tdp_pct",
      secondaryPts: pPts,
      secondaryColor: "#22c55e",
      shadeGapAbove: 24,
      fixedRange: [0, 105],
      emptyText: "启用 --probe-gpu / demo 或输出 __GPU_TELEMETRY__ 查看真假负载空洞图"
    });
    window.StudioCharts.mount({
      canvasId: "cv-hw-mem",
      primaryKey: "mem_util_pct",
      primaryPts: mPts,
      primaryColor: "#a78bfa",
      secondaryKey: "vram_alloc_pct",
      secondaryPts: vPts,
      secondaryColor: "#f59e0b",
      fixedRange: [0, 105],
      emptyText: "区分显存带宽瓶颈 (>80%) 与显存容量泄漏曲线"
    });
    window.StudioCharts.mount({
      canvasId: "cv-hw-temp",
      primaryKey: "temp_c",
      primaryPts: tPts,
      primaryColor: "#f97316",
      fixedRange: [30, 95],
      thresholdY: { value: 82, label: "82°C Thermal Wall", color: "rgba(239,68,68,0.8)" },
      emptyText: "监控长时间满载热稳态与降频拐点"
    });
  }

  function renderWorkloadMetricsSection() {
    const metrics = SNAP.metrics || {};
    const discovered = Object.keys(metrics);
    const profs = (window.STUDIO_CATALOG && window.STUDIO_CATALOG.profiles) || {};

    const candidateSet = new Set();
    ["training", "inference", "rl"].forEach(function (pid) {
      if (enabledProfiles.has(pid) && profs[pid]) {
        (profs[pid].metrics || []).forEach(function (mk) { candidateSet.add(mk); });
      }
    });
    discovered.forEach(function (mk) { candidateSet.add(mk); });
    const candidates = Array.from(candidateSet);

    let activeKeys = [];
    if (pinnedMetrics.size > 0) {
      activeKeys = Array.from(pinnedMetrics);
    } else {
      const withData = candidates.filter(function (k) { return metrics[k] && metrics[k].length > 0; });
      activeKeys = (withData.length > 0 ? withData : candidates).slice(0, 6);
    }

    document.getElementById("metric-count-pill").textContent =
      "已捕获 " + discovered.length + " 项曲线 · 当前展示 " + activeKeys.length + " 项 (点击胶囊自由增减)";

    document.getElementById("metric-chips").innerHTML = candidates.map(function (mk) {
      const pts = metrics[mk] || [];
      const on = activeKeys.indexOf(mk) >= 0;
      return (
        '<span class="chip ' + (on ? "on" : "") + '" ' +
        'onclick="StudioApp.toggleMetric(\'' + esc(mk) + '\')" ' +
        'onmouseenter="StudioTip.showMetric(event,\'' + esc(mk) + '\',\'' + (pts.length ? pts[pts.length - 1].y : "无数据") + '\')" ' +
        'onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">' +
        esc(mk) + (pts.length ? " (" + pts.length + ")" : "") + "</span>"
      );
    }).join("");

    document.getElementById("workload-grid").innerHTML = activeKeys.map(function (mk, idx) {
      const m = window.StudioTip.getMeta(mk);
      const pts = metrics[mk] || [];
      const lastTxt = pts.length ? pts[pts.length - 1].y + (m.unit ? " " + m.unit : "") : "等待数据";
      return (
        '<div class="card">' +
          '<div class="card-hdr">' +
            '<span class="title-hover" onmouseenter="StudioTip.showMetric(event,\'' + esc(mk) + '\',\'最新: ' + esc(lastTxt) + '\')" onmousemove="StudioTip.move(event)" onmouseleave="StudioTip.hide()">' +
              esc(m.title) + ' <span class="qmark">?</span>' +
            "</span>" +
            '<span class="pill">' + esc(lastTxt) + "</span>" +
          "</div>" +
          '<canvas id="cv-wk-' + idx + '" class="chart-canvas"></canvas>' +
        "</div>"
      );
    }).join("");

    activeKeys.forEach(function (mk, idx) {
      window.StudioCharts.mount({
        canvasId: "cv-wk-" + idx,
        primaryKey: mk,
        primaryPts: metrics[mk] || [],
        primaryColor: COLORS[idx % COLORS.length],
        emptyText: "日志输出 " + mk + "=... 或 __METRIC__ 后自动绘线"
      });
    });
  }

  function renderBottomTabs() {
    document.getElementById("tab-events").className = activeBottomTab === "events" ? "primary" : "";
    document.getElementById("tab-logs").className = activeBottomTab === "logs" ? "primary" : "";
    document.getElementById("tab-cost").className = activeBottomTab === "cost" ? "primary" : "";

    document.getElementById("pane-events").style.display = activeBottomTab === "events" ? "block" : "none";
    document.getElementById("pane-logs").style.display = activeBottomTab === "logs" ? "block" : "none";
    document.getElementById("pane-cost").style.display = activeBottomTab === "cost" ? "block" : "none";

    if (activeBottomTab === "events") {
      const evs = (SNAP.events || []).slice().reverse();
      document.getElementById("events-tbody").innerHTML = evs.map(function (e) {
        return "<tr><td style=\"font-family:var(--mono);white-space:nowrap;color:var(--fg-muted)\">" +
          esc(e.ts || "") + "</td><td><span class=\"pill\">" + esc(e.kind) + "</span></td><td>" +
          esc(e.message) + "</td></tr>";
      }).join("") || '<tr><td colspan="3" style="color:var(--fg-muted)">暂无阶段或会话事件</td></tr>';
    } else if (activeBottomTab === "logs") {
      const q = (document.getElementById("log-filter").value || "").toLowerCase();
      const lines = (SNAP.log_tail || []).filter(function (l) { return !q || l.toLowerCase().indexOf(q) >= 0; });
      document.getElementById("log-box").textContent = lines.join("\n") || "(暂无实时日志流)";
    } else if (activeBottomTab === "cost") {
      const cuPts = SNAP.cu_series || [];
      window.StudioCharts.mount({
        canvasId: "cv-cu-cost",
        primaryKey: "cu_balance",
        primaryPts: cuPts,
        primaryColor: "#22c55e",
        emptyText: "检测到 Colab 计算单元余额后自动绘制 CU 消耗曲线"
      });
    }
  }

  function renderSniperDrawerStatus() {
    const sn = SNAP.sniper || {};
    const logs = (sn.recent_logs || []).map(function (x) { return "[" + (x.ts || "") + "] " + x.message; }).join("\n");
    const box = document.getElementById("sniper-log-box");
    if (box) box.textContent = logs || "Sniper 待命中 — 配置优先级队列后点击启动即可后台轮询抢卡。";
    const badge = document.getElementById("sniper-state-pill");
    if (badge) badge.textContent = "状态: " + (sn.state || "IDLE") + (sn.current_round ? " (Round " + sn.current_round + "/" + sn.max_rounds + ")" : "");
  }

  function renderAll() {
    window.StudioCharts.clear();
    document.getElementById("job-badge").textContent = (SNAP.job_name || "colab-studio") + " · " + (SNAP.updated_at || "");
    const kaOn = SNAP.keepalive && SNAP.keepalive.enabled;
    const kaBtn = document.getElementById("btn-keepalive");
    kaBtn.textContent = kaOn ? "🟢 4m保活中" : "⏸ 开启保活";
    kaBtn.className = kaOn ? "primary" : "";

    renderProfileChips();
    renderAlerts();
    renderKpis();
    renderHardwareSection();
    renderWorkloadMetricsSection();
    renderBottomTabs();
    renderSniperDrawerStatus();
  }

  async function pollTick() {
    const next = await window.StudioBridge.fetchSnapshot();
    if (next) {
      applyIncomingSnapshot(next);
      countdown = window.STUDIO_REFRESH_S || 4;
    }
  }

  window.StudioApp = {
    toggleCompact: toggleCompactMode,
    toggleProfile: toggleProfile,
    toggleMetric: togglePinnedMetric,
    toggleKeepAlive: onToggleKeepAlive,
    diagnoseAlert: onDiagnoseAlert,
    setBottomTab: function (t) { activeBottomTab = t; renderAll(); },
    renderLogs: function () { if (activeBottomTab === "logs") renderBottomTabs(); },
    openModal: function (id) { document.getElementById(id).classList.add("open"); },
    closeModal: function (id) { document.getElementById(id).classList.remove("open"); },
    submitSniper: submitSniperForm,
    stopSniper: stopSniperNow,
    refreshNow: pollTick,
    togglePause: function () {
      paused = !paused;
      document.getElementById("btn-pause").textContent = paused ? "▶ 继续" : "⏸ 暂停";
    }
  };

  window.addEventListener("resize", function () {
    window.StudioCharts.redrawAll();
  });

  // Boot sequence: initialize MCP postMessage host if embedded, then start live polling
  (async function boot() {
    renderAll();
    const isMcp = await window.StudioBridge.init(applyIncomingSnapshot);
    const isLive = isMcp || !!window.STUDIO_LIVE_HTTP;
    if (isMcp) {
      await pollTick();
    }
    if (isLive) {
      setInterval(function () {
        if (paused) {
          document.getElementById("refresh-label").textContent = "已暂停";
          return;
        }
        countdown -= 1;
        document.getElementById("refresh-label").textContent = countdown + "s 刷新";
        if (countdown <= 0) pollTick();
      }, 1000);
    } else {
      document.getElementById("refresh-label").textContent = "离线交互快照";
      document.getElementById("btn-pause").style.display = "none";
    }
  })();
})();
