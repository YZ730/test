(function () {
  window.addEventListener("DOMContentLoaded", () => {
    const elements = {
      connection: document.getElementById("connectionState"),
      status: document.getElementById("wsStatusText"),
      currentMode: document.getElementById("currentMode"),
      action: document.getElementById("actionValue"),
      confidence: document.getElementById("confidenceValue"),
      people: document.getElementById("peopleValue"),
      safety: document.getElementById("safetyValue"),
      fps: document.getElementById("fpsValue"),
      mainCamera: document.getElementById("mainCameraValue"),
      safetyCamera: document.getElementById("safetyCameraValue"),
      latency: document.getElementById("latencyValue"),
      fenceState: document.getElementById("fenceStateValue"),
      log: document.getElementById("eventLog"),
    };

    const client = window.BearIP.StaffWsClient.create({
      onState: renderState,
      onAck: handleAck,
      onStatus: renderStatus,
      log: writeLog,
    });

    document.querySelectorAll("[data-mode]").forEach((button) => {
      button.disabled = true;
      button.title = "Mode is controlled by the visitor display";
      button.addEventListener("click", () => {
        writeLog(`Mode is controlled by the visitor display; staff console is monitor-only (${button.dataset.mode})`);
      });
    });

    document.getElementById("displayForm").addEventListener("submit", (event) => {
      event.preventDefault();
      client.setDisplay({
        screen: document.getElementById("displayScreen").value,
        message: document.getElementById("displayMessage").value,
        show_safety_banner: document.getElementById("showSafetyBanner").checked,
      });
    });

    document.getElementById("fenceForm").addEventListener("submit", (event) => {
      event.preventDefault();
      const parsed = parseFencePoints();
      if (!parsed) return;
      client.setFence(document.getElementById("fenceCameraId").value.trim(), parsed);
    });

    document.getElementById("clearFenceButton").addEventListener("click", () => {
      client.clearFence(document.getElementById("fenceCameraId").value.trim());
    });

    client.start();

    function renderState(state) {
      if (!state) return;
      const main = state.main || {};
      const safety = state.safety || {};
      const camera = state.camera || {};
      const performance = state.performance || {};
      setText(elements.currentMode, state.mode || "action");
      setText(elements.action, main.action || "idle");
      setText(elements.confidence, Number(main.confidence || 0).toFixed(2));
      setText(elements.people, String(main.people || 0));
      setText(elements.safety, Array.isArray(safety.levels) ? safety.levels.join(" + ") : "normal");
      setText(elements.fps, String(performance.fps || 0));
      setText(elements.mainCamera, camera.main_online ? "online" : "offline");
      setText(elements.safetyCamera, camera.safety_online ? "online" : "offline");
      setText(elements.latency, String(performance.latency_ms || 0));
      setText(elements.fenceState, summarizeFence(safety.fence));
      setActiveMode(state.mode || "action");
    }

    function renderStatus(status) {
      const online = Boolean(status && status.online);
      elements.connection.dataset.online = online ? "true" : "false";
      setText(elements.status, status && status.message ? status.message : "WebSocket 离线");
    }

    function handleAck(data, message) {
      const ok = data && data.ok;
      const requestId = message && message.request_id ? ` ${message.request_id}` : "";
      writeLog(`${ok ? "ACK" : "ERROR"}${requestId} · ${data && data.message ? data.message : ""}`);
    }

    function parseFencePoints() {
      try {
        const points = JSON.parse(document.getElementById("fencePoints").value);
        if (!Array.isArray(points) || points.length < 3) {
          throw new Error("至少需要 3 个点");
        }
        return points;
      } catch (error) {
        writeLog(`围栏点位格式错误 · ${error.message}`);
        return null;
      }
    }

    function summarizeFence(fence) {
      const keys = Object.keys(fence || {});
      if (!keys.length) return "未配置";
      return keys.map((key) => {
        const points = fence[key] && fence[key].points;
        return `${key}: ${Array.isArray(points) ? points.length : 0} 点`;
      }).join("；");
    }

    function setActiveMode(mode) {
      document.querySelectorAll("[data-mode]").forEach((button) => {
        button.classList.toggle("is-active", button.dataset.mode === mode);
      });
    }

    function setText(node, text) {
      if (node) node.textContent = text;
    }

    function writeLog(message) {
      const line = `${new Date().toLocaleTimeString("zh-CN", { hour12: false })} · ${message}`;
      elements.log.textContent = elements.log.textContent === "等待 WebSocket 状态。"
        ? line
        : `${line}\n${elements.log.textContent}`;
    }
  });
})();
