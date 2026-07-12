(function () {
  const DEFAULT_API_BASE = "http://192.168.137.100:5000";
  const PHOTO_COUNT = 3;
  const OUTPUT_WIDTH = 1692;
  const OUTPUT_HEIGHT = 947;
  const MODE_SYNC_TIMEOUT_MS = 3500;

  window.addEventListener("DOMContentLoaded", () => {
    const params = new URLSearchParams(window.location.search);
    const apiBase = normalizeBase(params.get("api") || DEFAULT_API_BASE);
    const photosBase = normalizeBase(params.get("photos") || "");
    const videoBase = apiBase || window.location.origin;
    const uploadBase = photosBase || window.location.origin;

    const videoFeed = document.getElementById("videoFeed");
    const empty = document.getElementById("arEmpty");
    const status = document.getElementById("arPageStatus");
    const apiText = document.getElementById("arApiText");
    const backButton = document.getElementById("backToHome");
    const captureButton = document.getElementById("captureButton");
    const captureStatus = document.getElementById("captureStatus");
    const captureDetail = document.getElementById("captureDetail");
    const countdown = document.getElementById("arCountdown");
    const qrCard = document.getElementById("qrCard");
    const qrCode = document.getElementById("qrCode");
    const safetyAlert = document.getElementById("crowdAlert");

    let videoReady = false;
    let busy = false;
    let isCapturing = false;
    let returningHome = false;
    let latestMode = "";
    let modeWaiters = [];
    let latestDisplayState = null;
    let deferredSafetyState = null;
    let videoStatusText = "正在连接 310B 视频流";
    let modeStatusText = "等待 WebSocket 状态";

    setArFullscreen(true);
    const wsClient = createDisplayClient();
    if (wsClient) {
      wsClient.start();
      window.addEventListener("beforeunload", () => {
        wsClient.stop();
        setArFullscreen(false);
        setSafetyAlertClass(false);
      });
    } else {
      setModeStatus("WebSocket 客户端未加载，模式同步不可用");
    }
    window.addEventListener("beforeunload", () => {
      setArFullscreen(false);
      setSafetyAlertClass(false);
    }, { once: true });

    backButton.addEventListener("click", () => {
      returnHome().catch((error) => {
        returningHome = false;
        backButton.disabled = false;
        captureButton.disabled = busy;
        setModeStatus(`切回动作模式失败：${error.message || String(error)}`);
        window.location.href = buildHomeUrl();
      });
    });

    captureButton.addEventListener("click", () => {
      if (busy) {
        return;
      }
      runCaptureFlow().catch((error) => {
        setCaptureState("拍照失败", error.message || String(error));
        captureButton.disabled = false;
        busy = false;
        isCapturing = false;
        renderDeferredSafetyAlert();
        hideCountdown();
      });
    });

    apiText.textContent = `${videoBase}/ar_video_feed`;
    renderStatus();
    setCaptureState(
      "等待拍照",
      photosBase
        ? `视频来自 310B，照片保存到 PC 服务：${uploadBase}`
        : `视频来自 310B，照片保存到当前 PC 服务：${uploadBase}`
    );

    videoFeed.crossOrigin = "anonymous";
    videoFeed.src = `${videoBase}/ar_video_feed`;

    videoFeed.addEventListener("load", () => {
      videoReady = true;
      empty.classList.add("is-hidden");
      videoStatusText = "视频流已连接";
      renderStatus();
    });

    videoFeed.addEventListener("error", () => {
      videoReady = false;
      empty.classList.remove("is-hidden");
      empty.textContent = "视频流连接失败";
      videoStatusText = "视频流连接失败";
      renderStatus();
    });

    async function runCaptureFlow() {
      busy = true;
      isCapturing = true;
      captureButton.disabled = true;
      qrCard.hidden = true;
      qrCode.textContent = "";
      setCaptureState("创建拍照会话", "正在请求 PC 照片服务");

      const session = await postJson("/api/photos/session", {}, uploadBase);
      if (session.status !== "ok") {
        throw new Error(session.message || "创建拍照会话失败");
      }

      const uploaded = [];
      for (let index = 1; index <= PHOTO_COUNT; index += 1) {
        setCaptureState(`准备拍摄第 ${index} 张`, `拍摄进度：${uploaded.length}/${PHOTO_COUNT}`);
        await runCountdown();
        setCaptureState(`正在保存第 ${index} 张`, "正在合成 AR 照片并上传到 PC");

        const image = captureFrame(index);
        const result = await postJson(`/api/photos/${session.session_id}`, { index, image }, uploadBase);
        if (result.status !== "ok") {
          throw new Error(result.message || `第 ${index} 张保存失败`);
        }
        uploaded.push(result.photo_url);
        setCaptureState(`第 ${index} 张已保存`, `拍摄进度：${uploaded.length}/${PHOTO_COUNT}`);
        await sleep(450);
      }

      showQr(session.photo_page_url);
      setCaptureState("拍照完成", `三张照片已保存。下载页：${session.photo_page_url}`);
      videoStatusText = "拍照完成";
      renderStatus();
      captureButton.disabled = false;
      busy = false;
      isCapturing = false;
      renderDeferredSafetyAlert();
    }

    function createDisplayClient() {
      if (!window.BearIP?.DisplayWsClient) {
        return null;
      }
      return window.BearIP.DisplayWsClient.create({
        apiBase,
        onState: handleDisplayState,
        onStatus: handleWsStatus,
        onAck: handleWsAck,
        log: () => {},
      });
    }

    function handleWsStatus(wsStatus) {
      if (returningHome) {
        return;
      }
      if (wsStatus && wsStatus.online) {
        setModeStatus(latestMode ? `后端当前模式：${latestMode}` : "WebSocket 已连接，等待后端模式状态");
        return;
      }
      setModeStatus(wsStatus && wsStatus.message ? wsStatus.message : "WebSocket 离线");
    }

    function handleWsAck(data) {
      if (data && data.ok === false) {
        setModeStatus(`模式命令被拒绝：${data.message || "unknown error"}`);
      }
    }

    function handleDisplayState(state) {
      latestDisplayState = state || null;
      renderSafetyAlertFromState(latestDisplayState);
      const mode = readModeFromState(state);
      if (!mode) {
        return;
      }
      latestMode = mode;
      resolveModeWaiters(mode);
      if (returningHome) {
        setModeStatus(mode === "action" ? "动作模式已确认，正在返回首页" : `等待后端切回动作模式，当前 ${mode}`);
        return;
      }
      setModeStatus(mode === "ar" ? "AR 模式已确认" : `后端当前模式：${mode}`);
    }

    function renderSafetyAlertFromState(state) {
      if (isCapturing) {
        deferredSafetyState = state || latestDisplayState;
        return;
      }
      if (!safetyAlert) {
        return;
      }
      const alert = resolveSafetyAlert(state);
      const textEl = safetyAlert.querySelector(".crowd-alert-text");
      safetyAlert.hidden = !alert.visible;
      safetyAlert.classList.toggle("is-warning", alert.visible && alert.level === "warning");
      safetyAlert.classList.toggle("is-normal", alert.visible && alert.level === "normal");
      setSafetyAlertClass(alert.visible);
      if (textEl) {
        textEl.textContent = alert.text || "安全提示";
      }
    }

    function renderDeferredSafetyAlert() {
      const state = deferredSafetyState || latestDisplayState;
      deferredSafetyState = null;
      renderSafetyAlertFromState(state);
    }

    async function returnHome() {
      if (returningHome) {
        return;
      }
      returningHome = true;
      backButton.disabled = true;
      captureButton.disabled = true;
      setModeStatus("正在返回首页");
      await syncActionModeBeforeHome();
      window.location.href = buildHomeUrl();
    }

    async function syncActionModeBeforeHome() {
      if (!wsClient || typeof wsClient.setMode !== "function") {
        return;
      }
      try {
        setModeStatus("正在通知后端切回动作模式");
        await withTimeout(wsClient.setMode("action"), 900);
      } catch (_error) {
        // Returning home is a local navigation. Backend mode sync is best-effort
        // so the AR page does not trap visitors when WebSocket is offline.
      }
    }

    function withTimeout(promise, timeoutMs) {
      return new Promise((resolve, reject) => {
        const timer = window.setTimeout(() => reject(new Error("timeout")), timeoutMs);
        Promise.resolve(promise).then(
          (value) => {
            window.clearTimeout(timer);
            resolve(value);
          },
          (error) => {
            window.clearTimeout(timer);
            reject(error);
          }
        );
      });
    }

    function waitForMode(targetMode, timeoutMs) {
      const normalizedTarget = normalizeMode(targetMode);
      if (!normalizedTarget) {
        return Promise.reject(new Error("invalid mode"));
      }
      if (latestMode === normalizedTarget) {
        return Promise.resolve();
      }
      return new Promise((resolve, reject) => {
        const waiter = {
          targetMode: normalizedTarget,
          resolve,
          reject,
          timer: window.setTimeout(() => {
            modeWaiters = modeWaiters.filter((item) => item !== waiter);
            reject(new Error(`mode ${normalizedTarget} confirmation timeout`));
          }, timeoutMs || MODE_SYNC_TIMEOUT_MS),
        };
        modeWaiters.push(waiter);
      });
    }

    function resolveModeWaiters(mode) {
      modeWaiters = modeWaiters.filter((waiter) => {
        if (waiter.targetMode !== mode) {
          return true;
        }
        window.clearTimeout(waiter.timer);
        waiter.resolve();
        return false;
      });
    }

    function buildHomeUrl() {
      const url = new URL("index.html", window.location.href);
      url.search = "";
      if (apiBase) {
        url.searchParams.set("api", apiBase);
      }
      if (photosBase) {
        url.searchParams.set("photos", photosBase);
      }
      return url.toString();
    }

    function renderStatus() {
      status.textContent = modeStatusText ? `${videoStatusText}；${modeStatusText}` : videoStatusText;
    }

    function setModeStatus(text) {
      modeStatusText = text || "";
      renderStatus();
    }

    function captureFrame(index) {
      const width = OUTPUT_WIDTH;
      const height = OUTPUT_HEIGHT;
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");

      let hasVideoFrame = false;
      try {
        if (videoReady && videoFeed.naturalWidth > 0 && videoFeed.naturalHeight > 0) {
          drawCoverImage(ctx, videoFeed, 0, 0, width, height);
          hasVideoFrame = true;
        }
      } catch (_error) {
        hasVideoFrame = false;
      }

      if (!hasVideoFrame) {
        drawFallbackScene(ctx, width, height);
      }
      drawTransparentOverlay(ctx, width, height);
      return canvas.toDataURL("image/jpeg", 0.9);
    }

    function showQr(url) {
      if (!window.BearIP?.SimpleQr) {
        throw new Error("二维码模块未加载");
      }
      window.BearIP.SimpleQr.render(url, qrCode, { scale: 5, quiet: 4 });
      qrCard.hidden = false;
    }

    async function runCountdown() {
      for (const value of [3, 2, 1]) {
        countdown.textContent = String(value);
        countdown.classList.add("is-active");
        await sleep(850);
      }
      hideCountdown();
    }

    function hideCountdown() {
      countdown.classList.remove("is-active");
      countdown.textContent = "";
    }

    function setCaptureState(title, detail) {
      captureStatus.textContent = title;
      captureDetail.textContent = detail;
    }
  });

  function resolveSafetyAlert(state) {
    const banner = state && state.safety_banner && typeof state.safety_banner === "object"
      ? state.safety_banner
      : {};
    const levels = Array.isArray(banner.levels)
      ? banner.levels.map((value) => String(value).toLowerCase())
      : [];
    const visible = levels.includes("warning");
    return {
      visible,
      level: visible ? "warning" : "normal",
      text: String(banner.text || ""),
    };
  }

  function setArFullscreen(enabled) {
    [document.documentElement, document.body].forEach((node) => {
      if (node) {
        node.classList.toggle("ar-fullscreen", Boolean(enabled));
      }
    });
  }

  function setSafetyAlertClass(visible) {
    [document.documentElement, document.body].forEach((node) => {
      if (node) {
        node.classList.toggle("has-safety-alert", Boolean(visible));
      }
    });
  }

  function readModeFromState(state) {
    const display = state && state.display;
    return normalizeMode((state && state.mode) || (display && display.screen));
  }

  function normalizeMode(mode) {
    const normalized = String(mode || "").toLowerCase();
    return ["action", "story", "ar", "idle"].includes(normalized) ? normalized : "";
  }

  function postJson(path, payload, base) {
    const url = `${base || ""}${path}`;
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(async (response) => {
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.message || `HTTP ${response.status}`);
      }
      return data;
    });
  }

  function fetchJson(url) {
    return fetch(url, { cache: "no-store" }).then(async (response) => {
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.message || `HTTP ${response.status}`);
      }
      return data;
    });
  }

  function normalizeBase(value) {
    return String(value || "").replace(/\/$/, "");
  }

  function sleep(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  function drawFallbackScene(ctx, width, height) {
    const gradient = ctx.createLinearGradient(0, 0, 0, height);
    gradient.addColorStop(0, "#0f2033");
    gradient.addColorStop(1, "#233d32");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 42px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("等待 310B 视频流", width / 2, height / 2);
  }

  function drawCoverImage(ctx, image, x, y, width, height) {
    const imageRatio = image.naturalWidth / image.naturalHeight;
    const boxRatio = width / height;
    let drawWidth = width;
    let drawHeight = height;
    let drawX = x;
    let drawY = y;
    if (imageRatio > boxRatio) {
      drawWidth = height * imageRatio;
      drawX = x + (width - drawWidth) / 2;
    } else {
      drawHeight = width / imageRatio;
      drawY = y + (height - drawHeight) / 2;
    }
    ctx.drawImage(image, drawX, drawY, drawWidth, drawHeight);
  }

  function drawTransparentOverlay(ctx, width, height) {
    const overlay = document.createElement("canvas");
    overlay.width = width;
    overlay.height = height;
    const overlayCtx = overlay.getContext("2d");
    const overlayImage = document.querySelector("#arOverlayPreview");
    if (overlayImage && overlayImage.complete && overlayImage.naturalWidth > 0 && overlayImage.naturalHeight > 0) {
      overlayCtx.drawImage(overlayImage, 0, 0, width, height);
    }
    ctx.drawImage(overlay, 0, 0);
  }
})();
