(function () {
  const HEARTBEAT_MS = 10000;
  const INITIAL_RETRY_MS = 500;
  const MAX_RETRY_MS = 5000;
  const STALE_MS = 25000;
  const COMMAND_TIMEOUT_MS = 2500;

  function create(options) {
    options = options || {};
    const wsUrl = buildWsUrl("staff", options.apiBase);
    let socket = null;
    let reconnectTimer = null;
    let heartbeatTimer = null;
    let staleTimer = null;
    let reconnectAttempts = 0;
    let running = false;
    const pendingRequests = new Map();

    function start() {
      running = true;
      connect();
    }

    function stop() {
      running = false;
      window.clearTimeout(reconnectTimer);
      window.clearTimeout(staleTimer);
      stopHeartbeat();
      rejectPending("WebSocket stopped");
      staleTimer = null;
      if (socket) {
        try { socket.close(); } catch (_error) { /* ignore */ }
      }
      socket = null;
    }

    function connect() {
      if (!running) return;
      if (!("WebSocket" in window)) {
        reportStatus({ online: false, message: "浏览器不支持 WebSocket" });
        return;
      }
      reportStatus({ online: false, message: "WebSocket 连接中" });
      try {
        socket = new WebSocket(wsUrl);
      } catch (error) {
        log(`WebSocket create failed: ${error.message}`);
        scheduleReconnect();
        return;
      }

      socket.addEventListener("open", () => {
        reconnectAttempts = 0;
        reportStatus({ online: true, message: "WebSocket 在线" });
        startHeartbeat();
        markSeen();
        send({ type: "ping", ts: Date.now() });
      });

      socket.addEventListener("message", (event) => {
        markSeen();
        handleMessage(event.data);
      });

      socket.addEventListener("close", () => {
        stopHeartbeat();
        stopStaleWatch();
        rejectPending("WebSocket 已断开");
        reportStatus({ online: false, message: "WebSocket 离线" });
        scheduleReconnect();
      });

      socket.addEventListener("error", () => {
        reportStatus({ online: false, message: "WebSocket 错误" });
      });
    }

    function handleMessage(raw) {
      let message = null;
      try {
        message = JSON.parse(raw);
      } catch (error) {
        log(`WebSocket message parse failed: ${error.message}`);
        return;
      }

      if (message.type === "pong") {
        reportStatus({ online: true, message: "WebSocket 在线" });
        return;
      }

      if (message.type === "staff_state") {
        if (typeof options.onState === "function") {
          options.onState(message.data || {}, message);
        }
        if (typeof options.onSafety === "function") {
          options.onSafety((message.data && message.data.safety) || {}, message);
        }
        return;
      }

      if (message.type === "ack") {
        settlePending(message);
        if (typeof options.onAck === "function") {
          options.onAck(message.data || {}, message);
        }
        return;
      }

      if (message.type === "error") {
        const errorMessage = message.data && message.data.message ? message.data.message : "WebSocket command failed";
        settlePending(message, false, errorMessage);
        if (typeof options.onAck === "function") {
          options.onAck({ ok: false, message: errorMessage }, message);
        }
        log(`WebSocket error: ${errorMessage}`);
      }
    }

    function sendCommand(type, data) {
      const requestId = makeRequestId(type);
      const payload = { type, request_id: requestId, data: data || {} };
      if (!send(payload)) {
        return Promise.reject(new Error("WebSocket 未连接"));
      }
      return new Promise((resolve, reject) => {
        const timer = window.setTimeout(() => {
          pendingRequests.delete(requestId);
          reject(new Error("WebSocket 命令超时"));
        }, COMMAND_TIMEOUT_MS);
        pendingRequests.set(requestId, { resolve, reject, timer, type, cameraId: String((data && data.camera_id) || "") });
      });
    }

    function setMode(mode, extra) {
      const data = typeof mode === "string" ? Object.assign({ mode }, extra || {}) : (mode || {});
      return sendCommand("set_mode", data);
    }

    function setDisplay(data) {
      return sendCommand("set_display", data || {});
    }

    function setFence(payload) {
      return sendCommand("set_fence", payload || {});
    }

    function clearFence(cameraId, fenceId) {
      const data = typeof cameraId === "object" ? (cameraId || {}) : { camera_id: cameraId, fence_id: fenceId };
      return sendCommand("clear_fence", data);
    }

    function scheduleReconnect() {
      if (!running) return;
      reconnectAttempts += 1;
      const delay = Math.min(MAX_RETRY_MS, INITIAL_RETRY_MS * Math.pow(2, reconnectAttempts - 1));
      window.clearTimeout(reconnectTimer);
      reconnectTimer = window.setTimeout(connect, delay);
    }

    function startHeartbeat() {
      stopHeartbeat();
      heartbeatTimer = window.setInterval(() => {
        send({ type: "ping", ts: Date.now() });
      }, HEARTBEAT_MS);
    }

    function stopHeartbeat() {
      window.clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }

    function markSeen() {
      window.clearTimeout(staleTimer);
      staleTimer = window.setTimeout(() => {
        if (!running || !socket || socket.readyState !== WebSocket.OPEN) return;
        reportStatus({ online: false, message: "WebSocket 超时，正在重连" });
        try { socket.close(); } catch (_error) { /* ignore */ }
      }, STALE_MS);
    }

    function stopStaleWatch() {
      window.clearTimeout(staleTimer);
      staleTimer = null;
    }

    function send(payload) {
      if (!socket || socket.readyState !== WebSocket.OPEN) {
        return false;
      }
      socket.send(JSON.stringify(payload));
      return true;
    }

    function settlePending(response, forcedOk, forcedMessage) {
      const requestId = response && response.request_id;
      if (!requestId || !pendingRequests.has(requestId)) {
        return;
      }
      const pending = pendingRequests.get(requestId);
      const strictFence = pending.type === "set_fence" || pending.type === "clear_fence";
      const statusOk = response.status ? response.status === "ok" : Boolean(response.data && response.data.ok);
      const actionMatches = !strictFence || response.action === pending.type;
      const cameraMatches = !strictFence || String(response.camera_id || "") === pending.cameraId;
      if (!actionMatches || !cameraMatches) return;
      pendingRequests.delete(requestId);
      window.clearTimeout(pending.timer);
      const ok = forcedOk === undefined ? statusOk : forcedOk;
      const message = forcedMessage || (response.data && response.data.message) || response.error || "";
      if (ok) {
        pending.resolve({ ok: true, requestId, action: response.action || pending.type, cameraId: response.camera_id || pending.cameraId, message: message || "" });
      } else {
        pending.reject(new Error(message || "WebSocket command failed"));
      }
    }

    function rejectPending(message) {
      pendingRequests.forEach((pending, requestId) => {
        window.clearTimeout(pending.timer);
        pending.reject(new Error(message || `WebSocket 请求失败: ${requestId}`));
      });
      pendingRequests.clear();
    }

    function reportStatus(status) {
      if (typeof options.onStatus === "function") {
        options.onStatus(Object.assign({ url: wsUrl, attempts: reconnectAttempts }, status || {}));
      }
    }

    function log(message) {
      if (typeof options.log === "function") {
        options.log(message);
      }
    }

    return { start, stop, sendCommand, setMode, setDisplay, setFence, clearFence, wsUrl };
  }

  function buildWsUrl(role, explicitApiBase) {
    const params = new URLSearchParams(window.location.search);
    const apiParam = explicitApiBase || params.get("api") || "";
    const base = apiParam ? new URL(apiParam.replace(/\/$/, ""), window.location.href) : new URL(window.location.href);
    base.protocol = base.protocol === "https:" ? "wss:" : "ws:";
    base.pathname = "/ws";
    base.search = `?role=${encodeURIComponent(role)}`;
    base.hash = "";
    return base.toString();
  }

  function makeRequestId(type) {
    return `${type}_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`;
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.StaffWsClient = { create };
})();
