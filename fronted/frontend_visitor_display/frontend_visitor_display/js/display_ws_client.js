(function () {
  const DEFAULT_API_BASE = "http://192.168.137.100:5000";
  const HEARTBEAT_MS = 10000;
  const INITIAL_RETRY_MS = 500;
  const MAX_RETRY_MS = 5000;
  const FALLBACK_AFTER_FAILURES = 4;
  const STALE_MS = 25000;
  const COMMAND_TIMEOUT_MS = 2500;

  function create(options) {
    options = options || {};
    const wsUrl = buildWsUrl("display", options.apiBase);
    let socket = null;
    let reconnectTimer = null;
    let heartbeatTimer = null;
    let staleTimer = null;
    let reconnectAttempts = 0;
    let running = false;
    let fallbackNotified = false;
    let requestSeq = 0;
    const pendingRequests = new Map();

    function start() {
      running = true;
      connect();
    }

    function stop() {
      running = false;
      window.clearTimeout(reconnectTimer);
      window.clearInterval(heartbeatTimer);
      window.clearTimeout(staleTimer);
      reconnectTimer = null;
      heartbeatTimer = null;
      staleTimer = null;
      if (socket) {
        try { socket.close(); } catch (_error) { /* ignore */ }
      }
      socket = null;
      rejectPendingCommands(new Error("WebSocket stopped"));
    }

    function connect() {
      if (!running) return;
      if (!("WebSocket" in window)) {
        reportStatus({ online: false, message: "WebSocket unsupported", fallback: true });
        return;
      }
      reportStatus({ online: false, message: "WebSocket connecting" });
      try {
        socket = new WebSocket(wsUrl);
      } catch (error) {
        log(`WebSocket create failed ${error.message}`);
        scheduleReconnect();
        return;
      }

      socket.addEventListener("open", () => {
        reconnectAttempts = 0;
        fallbackNotified = false;
        reportStatus({ online: true, message: "WebSocket connected" });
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
        rejectPendingCommands(new Error("WebSocket closed"));
        reportStatus({ online: false, message: "WebSocket closed" });
        scheduleReconnect();
      });

      socket.addEventListener("error", () => {
        reportStatus({ online: false, message: "WebSocket error" });
      });
    }

    function handleMessage(raw) {
      let message = null;
      try {
        message = JSON.parse(raw);
      } catch (error) {
        log(`WebSocket message parse failed ${error.message}`);
        return;
      }
      if (message.type === "pong") {
        reportStatus({ online: true, message: "WebSocket connected" });
        return;
      }
      if (message.type === "ack") {
        resolvePending(message, true);
        if (typeof options.onAck === "function") {
          options.onAck(message.data || {}, message);
        }
        return;
      }
      if (message.type === "display_state") {
        if (typeof options.onState === "function") {
          options.onState(message.data || {}, message);
        }
        return;
      }
      if (message.type === "hello") {
        log(`WebSocket ${message.data && message.data.message ? message.data.message : "connected"}`);
        return;
      }
      if (message.type === "error") {
        resolvePending(message, false);
        log(`WebSocket error ${message.data && message.data.message ? message.data.message : ""}`);
      }
    }

    function scheduleReconnect() {
      if (!running) return;
      reconnectAttempts += 1;
      const delay = Math.min(MAX_RETRY_MS, INITIAL_RETRY_MS * Math.pow(2, reconnectAttempts - 1));
      if (reconnectAttempts >= FALLBACK_AFTER_FAILURES && !fallbackNotified) {
        fallbackNotified = true;
        reportStatus({
          online: false,
          message: "WebSocket offline, HTTP fallback enabled",
          fallback: true,
        });
      }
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
        reportStatus({ online: false, message: "WebSocket stale, reconnecting" });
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

    function sendCommand(type, data) {
      const requestId = `display_${Date.now()}_${requestSeq += 1}`;
      const payload = { type, request_id: requestId, data: data || {} };
      return new Promise((resolve, reject) => {
        if (!send(payload)) {
          reject(new Error("WebSocket offline"));
          return;
        }
        const timer = window.setTimeout(() => {
          pendingRequests.delete(requestId);
          reject(new Error("WebSocket command timeout"));
        }, COMMAND_TIMEOUT_MS);
        pendingRequests.set(requestId, { resolve, reject, timer });
      });
    }

    function resolvePending(message, ok) {
      const requestId = message && message.request_id;
      if (!requestId || !pendingRequests.has(requestId)) {
        return;
      }
      const pending = pendingRequests.get(requestId);
      pendingRequests.delete(requestId);
      window.clearTimeout(pending.timer);
      const data = message.data || {};
      if (ok && data.ok !== false) {
        pending.resolve(data);
        return;
      }
      pending.reject(new Error(data.message || data.error || "WebSocket command failed"));
    }

    function rejectPendingCommands(error) {
      pendingRequests.forEach((pending) => {
        window.clearTimeout(pending.timer);
        pending.reject(error);
      });
      pendingRequests.clear();
    }

    function setMode(mode) {
      return sendCommand("set_mode", { mode });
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

    return { start, stop, sendCommand, setMode, wsUrl };
  }

  function buildWsUrl(role, explicitApiBase) {
    const params = new URLSearchParams(window.location.search);
    const apiParam = explicitApiBase || params.get("api") || DEFAULT_API_BASE;
    const base = apiParam ? new URL(apiParam.replace(/\/$/, ""), window.location.href) : new URL(window.location.href);
    base.protocol = base.protocol === "https:" ? "wss:" : "ws:";
    base.pathname = "/ws";
    base.search = `?role=${encodeURIComponent(role)}`;
    base.hash = "";
    return base.toString();
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.DisplayWsClient = { create };
})();
