(function () {
  const DEFAULT_API_BASE = "http://192.168.137.100:5000";

  function create(options) {
    const params = new URLSearchParams(window.location.search);
    const apiParam = params.get("api") || DEFAULT_API_BASE;
    const apiBase = apiParam.replace(/\/$/, "");
    const apiActionUrl = apiBase ? `${apiBase}/api/action` : "";
    const apiPanelStateUrl = apiBase ? `${apiBase}/health` : "";
    const pollMs = Math.max(100, Number(params.get("pollMs") || options.pollMs || 200));
    const maxRetryMs = Math.max(pollMs, Number(params.get("maxRetryMs") || options.maxRetryMs || 2000));
    let timer = null;
    let inFlight = false;
    let running = false;
    let nextDelayMs = pollMs;

    function scheduleNext(delayMs) {
      if (!running) {
        return;
      }
      window.clearTimeout(timer);
      timer = window.setTimeout(async () => {
        await poll();
        scheduleNext(nextDelayMs);
      }, delayMs);
    }

    async function poll() {
      if ((!apiPanelStateUrl && !apiActionUrl) || inFlight) {
        return null;
      }
      inFlight = true;
      const request = new AbortController();
      const timeout = window.setTimeout(() => request.abort(), 2500);
      try {
        let panelState = null;
        if (apiPanelStateUrl) {
          const panelResponse = await fetch(apiPanelStateUrl, { cache: "no-store", signal: request.signal });
          if (panelResponse.ok) {
            panelState = await panelResponse.json();
          }
        }

        let event = panelState && panelState.action ? panelState.action : null;
        if (!event && apiActionUrl) {
          const response = await fetch(apiActionUrl, { cache: "no-store", signal: request.signal });
          if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
          }
          event = await response.json();
        }
        if (typeof options.onStatus === "function") {
          options.onStatus({ online: true, message: "已连接" });
        }
        if (panelState && typeof options.onPanelState === "function") {
          options.onPanelState(panelState);
        }
        if (typeof options.onEvent === "function") {
          options.onEvent(event);
        }
        nextDelayMs = pollMs;
        return event;
      } catch (error) {
        if (typeof options.onStatus === "function") {
          options.onStatus({ online: false, message: "连接失败" });
        }
        options.log(`接口连接失败 ${error.message}`);
        nextDelayMs = Math.min(maxRetryMs, Math.max(pollMs, nextDelayMs * 2));
        return null;
      } finally {
        window.clearTimeout(timeout);
        inFlight = false;
      }
    }

    function start() {
      if (!apiActionUrl) {
        if (typeof options.onStatus === "function") {
          options.onStatus({ online: false, message: "未配置接口" });
        }
        options.log("未配置 310B 接口地址，使用手动按钮测试");
        return;
      }
      running = true;
      nextDelayMs = pollMs;
      if (typeof options.onStatus === "function") {
        options.onStatus({ online: false, message: "等待接口" });
      }
      options.log(`已开启接口轮询 ${apiActionUrl} (${pollMs}ms)`);
      poll().finally(() => scheduleNext(nextDelayMs));
    }

    function stop() {
      running = false;
      window.clearTimeout(timer);
      timer = null;
    }

    return { start, stop, poll, apiActionUrl, apiBase, pollMs };
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.ApiClient = { create };
})();
