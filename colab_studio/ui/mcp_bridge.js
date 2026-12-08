/* Zero-Dependency MCP Apps (SEP-1865) postMessage Bridge + HTTP API Fallback */
(function () {
  const isIframe = (function () {
    try { return window.self !== window.top; } catch (e) { return true; }
  })();

  let nextRpcId = 1;
  const pending = {};
  let mcpConnected = false;
  let hostCapabilities = {};
  let hostContext = {};
  let onSnapshotCallback = null;

  function applyHostStyles(ctx) {
    if (!ctx) return;
    hostContext = Object.assign({}, hostContext, ctx);
    if (ctx.theme === "light" || ctx.theme === "dark") {
      document.documentElement.setAttribute("data-theme", ctx.theme);
    }
    const vars = ctx.styles && ctx.styles.variables;
    if (vars && typeof vars === "object") {
      Object.keys(vars).forEach(function (k) {
        if (vars[k]) document.documentElement.style.setProperty(k, vars[k]);
      });
    }
  }

  function postRpcRequest(method, params) {
    return new Promise(function (resolve, reject) {
      if (!isIframe) {
        reject(new Error("not_in_iframe"));
        return;
      }
      const id = nextRpcId++;
      const timer = setTimeout(function () {
        if (pending[id]) {
          delete pending[id];
          reject(new Error("mcp_rpc_timeout:" + method));
        }
      }, 4500);
      pending[id] = { resolve: resolve, reject: reject, timer: timer };
      window.parent.postMessage({ jsonrpc: "2.0", id: id, method: method, params: params || {} }, "*");
    });
  }

  function postRpcNotification(method, params) {
    if (!isIframe) return;
    window.parent.postMessage({ jsonrpc: "2.0", method: method, params: params || {} }, "*");
  }

  window.addEventListener("message", function (ev) {
    const msg = ev.data;
    if (!msg || typeof msg !== "object" || msg.jsonrpc !== "2.0") return;

    // Response to our request
    if (msg.id != null && pending[msg.id]) {
      const entry = pending[msg.id];
      clearTimeout(entry.timer);
      delete pending[msg.id];
      if (msg.error) entry.reject(msg.error);
      else entry.resolve(msg.result);
      return;
    }

    // Host requests (e.g. ping)
    if (msg.id != null && msg.method === "ping") {
      window.parent.postMessage({ jsonrpc: "2.0", id: msg.id, result: {} }, "*");
      return;
    }

    // Host notifications
    if (msg.method === "ui/notifications/host-context-changed") {
      applyHostStyles(msg.params);
    } else if (msg.method === "ui/notifications/tool-result") {
      const sc = msg.params && msg.params.structuredContent;
      if (sc && onSnapshotCallback) onSnapshotCallback(sc);
    }
  });

  async function initMcpIfHosted(onSnap) {
    onSnapshotCallback = onSnap;
    if (!isIframe || window.STUDIO_LIVE_HTTP) return false;
    try {
      const res = await postRpcRequest("ui/initialize", {
        protocolVersion: "2025-03-26",
        appInfo: { name: "Colab Studio", version: "1.0.0" },
        appCapabilities: {}
      });
      mcpConnected = true;
      hostCapabilities = (res && res.hostCapabilities) || {};
      if (res && res.hostContext) applyHostStyles(res.hostContext);
      postRpcNotification("ui/notifications/initialized", {});
      return true;
    } catch (e) {
      mcpConnected = false;
      return false;
    }
  }

  async function fetchSnapshot() {
    if (mcpConnected) {
      const res = await postRpcRequest("tools/call", { name: "app_get_snapshot", arguments: {} });
      return (res && res.structuredContent) || null;
    }
    if (window.STUDIO_LIVE_HTTP) {
      const r = await fetch("/api/status", { cache: "no-store" });
      if (r.ok) return await r.json();
    }
    return null;
  }

  async function invokeAction(action, payload) {
    if (mcpConnected) {
      const res = await postRpcRequest("tools/call", {
        name: "app_dispatch_action",
        arguments: Object.assign({ action: action }, payload || {})
      });
      return (res && res.structuredContent) || null;
    }
    if (window.STUDIO_LIVE_HTTP) {
      const r = await fetch("/api/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.assign({ action: action }, payload || {}))
      });
      if (r.ok) return await r.json();
    }
    return null;
  }

  async function askAgentToDiagnose(promptText) {
    if (mcpConnected && hostCapabilities.updateModelContext) {
      await postRpcRequest("ui/update-model-context", {
        content: [{ type: "text", text: promptText }]
      });
      return "context_attached";
    }
    if (mcpConnected && hostCapabilities.message) {
      await postRpcRequest("ui/message", {
        role: "user",
        content: { type: "text", text: promptText }
      });
      return "message_sent";
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(promptText);
      return "copied";
    }
    return "fallback";
  }

  window.StudioBridge = {
    init: initMcpIfHosted,
    isMcp: function () { return mcpConnected; },
    canMessageAgent: function () { return !!(mcpConnected && (hostCapabilities.updateModelContext || hostCapabilities.message)); },
    fetchSnapshot: fetchSnapshot,
    invokeAction: invokeAction,
    askAgentToDiagnose: askAgentToDiagnose
  };
})();
