(function () {
  const MOTION_ACTIONS = ["wave", "heart", "thumb"];
  const EXPRESSION_ACTIONS = ["happy", "surprise", "sad", "angry", "fear", "disgust", "neutral"];
  const EXPRESSION_ALIASES = { far: "fear" };
  const USE_WS = true;

  function emitProbeEvent(name, detail) {
    window.dispatchEvent(new CustomEvent(name, {
      detail: Object.assign({ at: performance.now() }, detail || {}),
    }));
  }

  window.addEventListener("DOMContentLoaded", () => {
    let currentMode = "action";
    let backendMode = "action";
    let latestEvent = null;
    let latestSafetyBanner = null;
    let lastMotionKey = "";
    let lastStoryKey = "";
    let lastGameMainAction = "none";
    let httpFallbackStarted = false;
    let pingTimer = null;
    let gameReady = false;
    let gameLoadStarted = false;
    let gameLoadTimer = null;
    let gameFailed = false;
    const gameKeyboardCodes = new Set(["Space", "ArrowUp", "KeyW"]);
    const controlPanel = document.getElementById("controlPanel");
    const stageEl = document.getElementById("stage");
    const gameStage = document.getElementById("gameStage");
    const gameFrame = document.getElementById("bearRunnerFrame");
    const gameLoading = document.getElementById("gameLoading");
    const gameFallback = document.getElementById("gameFallback");
    const gameReload = document.getElementById("gameReload");
    const gameExitButtons = [document.getElementById("gameExit"), document.getElementById("gameToHome")].filter(Boolean);
    const gameTargetOrigin = window.location.protocol === "file:" ? "*" : window.location.origin;
    const peopleView = {
      count: document.getElementById("peopleCount"),
    };
    const peopleStats = {
      peak: 0,
      latest: 0,
    };
    const fullscreenRoots = [document.documentElement, document.body].filter(Boolean);

    // Story mode now drives a 4-act treasure-hunt scene player; the side
    // panel title element is reused as a textual progress indicator.
    const story = window.BearIP.StoryMode.create({
      stage: document.getElementById("stage"),
      sceneImage: document.getElementById("storySceneImage"),
      progress: document.getElementById("storyProgress"),
      statusEl: document.getElementById("storyStatus"),
      statusText: document.getElementById("storyStatusText"),
      countdown: document.getElementById("storyCountdown"),
      finalePanel: document.getElementById("storyFinale"),
      replayButton: document.getElementById("storyReplay"),
      homeButton: document.getElementById("storyToHome"),
      sidePanelTitle: document.getElementById("storyTitle"),
      onHomeClicked() {
        requestMode("action", { forceEvent: true });
      },
    });
    observeStoryFinale(document.getElementById("storyFinale"));

    const controller = window.BearIP.AnimationController.create({
      stage: document.getElementById("stage"),
      statusText: document.getElementById("statusText"),
      bubbleTitle: document.getElementById("bubbleTitle"),
      bubbleText: document.getElementById("bubbleText"),
      eventLog: document.getElementById("eventLog"),
      actionVideo: document.getElementById("actionVideo"),
    });
    controller.unlockMedia();
    ["pointerdown", "keydown", "touchstart"].forEach((name) => {
      window.addEventListener(name, controller.unlockMedia, { once: true, passive: true });
    });

    const apiClient = window.BearIP.ApiClient.create({
      onEvent: handleRemoteEvent,
      onPanelState: handlePanelFallbackState,
      onStatus(status) {
        if (httpFallbackStarted && status && status.online) {
          handleApiStatus(Object.assign({}, status, { message: "HTTP fallback connected" }));
          return;
        }
        handleApiStatus(status);
      },
      log: controller.writeLog,
    });

    bindGameBridge();
    const wsClient = USE_WS && window.BearIP.DisplayWsClient
      ? window.BearIP.DisplayWsClient.create({
          apiBase: apiClient.apiBase,
          onState: handleDisplayState,
          onStatus: handleWsStatus,
          onAck: handleWsAck,
          log: controller.writeLog,
        })
      : null;

    window.BearIP.ActionMode.bind({
      setMode(mode) {
        requestMode(mode, { forceEvent: true });
      },
      openAr() {
        requestMode("ar", { navigateAr: true });
      },
    });

    if (wsClient) {
      wsClient.start();
    } else {
      startHttpFallback("WebSocket client unavailable");
    }
    pingTimer = null;
    applyDisplayFullscreen(currentMode);
    window.addEventListener("beforeunload", () => {
      applyDisplayFullscreen("");
      setSafetyAlertClass(false);
      document.body.classList.remove("story-finale-open");
    }, { once: true });
    renderPeopleStats({
      people: 0,
      online: false,
      message: wsClient ? "Waiting for WebSocket" : (apiClient.apiActionUrl ? "Waiting for API" : "API not configured"),
    });
    // Story mode starts dormant; clicking the 鍓ф儏 tab calls story.start().

    function switchMode(mode, options) {
      const nextMode = normalizeUiMode(mode) || "action";
      if (nextMode === "ar") {
        if (currentMode === "game") {
          stopGameMode({ reset: true });
        }
        if (options?.navigateAr) {
          openArPage();
        } else {
          controller.writeLog("Remote AR mode received; staying on current page until AR button is clicked");
        }
        return;
      }
      const changed = nextMode !== currentMode;
      currentMode = nextMode;
      applyDisplayFullscreen(currentMode);
      if (controlPanel) {
        controlPanel.dataset.currentMode = currentMode;
      }
      document.querySelectorAll("[data-mode]").forEach((button) => {
        button.classList.toggle("is-active", button.dataset.mode === currentMode);
      });
      if (changed || options?.forceEvent) {
        if (currentMode === "story") {
          stopGameMode({ reset: true });
          controller.resetStage();
          story.start();
          setTopStatus("剧情模式");
        } else if (currentMode === "game") {
          story.stop();
          controller.resetStage();
          startGameMode();
          setTopStatus("游戏模式");
        } else {
          story.stop();
          stopGameMode({ reset: true });
          controller.resetStage();
          if (currentMode === "action") {
            controller.unlockMedia();
          }
        }
      }
      if (options?.forceEvent && latestEvent) {
        handleRemoteEvent(latestEvent, { force: true });
      }
    }

    function setTopStatus(text) {
      const statusText = document.getElementById("statusText");
      if (statusText) {
        statusText.textContent = text;
      }
    }

    async function requestMode(mode, options) {
      const nextMode = normalizeUiMode(mode) || "action";
      const shouldNavigateAr = Boolean(options && options.navigateAr);
      const nextBackendMode = normalizeBackendMode(nextMode) || "action";
      const needsBackendSync = nextBackendMode !== backendMode;
      if (wsClient && typeof wsClient.setMode === "function") {
        if (needsBackendSync) {
          try {
            await wsClient.setMode(nextBackendMode);
            backendMode = nextBackendMode;
            controller.writeLog(`Mode synced to 310B: ${nextBackendMode}`);
          } catch (error) {
            controller.writeLog(`Mode sync failed, local UI only: ${error.message}`);
          }
        } else {
          controller.writeLog(`Backend already in ${backendMode}; local UI switched to ${nextMode}`);
        }
      } else {
        controller.writeLog("WebSocket offline, local UI only");
      }
      if (shouldNavigateAr) {
        switchMode(nextMode, Object.assign({}, options || {}, { navigateAr: true }));
        return;
      }
      switchMode(nextMode, options || { forceEvent: true });
    }

    function handleDisplayState(state, message) {
      if (!state || typeof state !== "object") {
        return;
      }
      latestSafetyBanner = state.safety_banner || null;
      updateSafetyAlert();
      const remoteMode = normalizeRemoteMode(state.mode || (state.display && state.display.screen));
      if (remoteMode) {
        backendMode = normalizeBackendMode(remoteMode) || backendMode;
      }
      // Keep a locally selected story session stable. The backend currently
      // streams "action" as its default mode, so without this guard each WS
      // heartbeat immediately flips the UI back out of story mode.
      const shouldApplyRemoteMode = shouldApplyMode(remoteMode);
      if (shouldApplyRemoteMode) {
        switchMode(remoteMode, { remote: true });
      }
      handleRemoteEvent(normalizeDisplayEvent(state, message));
    }

    function handlePanelFallbackState(panelState) {
      if (!panelState || typeof panelState !== "object") {
        return;
      }
      latestSafetyBanner = normalizeSafetyBannerFromPanel(panelState);
      updateSafetyAlert();
      const remoteMode = normalizeRemoteMode(panelState.mode || (panelState.display_state && panelState.display_state.screen));
      if (remoteMode) {
        backendMode = normalizeBackendMode(remoteMode) || backendMode;
      }
      if (shouldApplyMode(remoteMode)) {
        switchMode(remoteMode, { remote: true });
      }
    }

    function handleWsStatus(status) {
      if (status && status.online) {
        apiClient.stop();
        httpFallbackStarted = false;
      }
      handleApiStatus(status);
      if (status && status.fallback) {
        startHttpFallback(status.message || "WebSocket offline; switched to HTTP fallback");
      }
    }

    function handleWsAck(data) {
      if (data && data.ok === false) {
        controller.writeLog(`Mode command rejected: ${data.message || "unknown error"}`);
      } else if (data && data.mode) {
        backendMode = normalizeBackendMode(data.mode) || backendMode;
      }
    }

    function startHttpFallback(reason) {
      if (httpFallbackStarted) {
        return;
      }
      httpFallbackStarted = true;
      controller.writeLog(reason || "WebSocket offline; switched to HTTP fallback");
      apiClient.start();
      renderPeopleStats({
        people: latestEvent ? readPeopleCount(latestEvent) : peopleStats.latest,
        ts: latestEvent && latestEvent.ts,
        online: false,
        message: "WebSocket offline; switched to HTTP fallback",
      });
    }

    function handleRemoteEvent(event, options) {
      if (!event || typeof event !== "object") {
        return;
      }
      latestEvent = event;
      emitProbeEvent("bearip:remote-event", {
        eventId: Number(event.id || 0),
        action: String(event.action || ""),
        confidence: Number(event.confidence || 0),
        ts: Number(event.ts || 0),
        people: readPeopleCount(event),
      });
      renderPeopleStats({
        people: readPeopleCount(event),
        ts: event.ts,
        online: true,
        message: httpFallbackStarted ? "HTTP fallback connected" : "WebSocket connected",
      });
      if (currentMode === "story") {
        handleStoryEvent(event, options);
        return;
      }
      if (currentMode === "game") {
        handleGameEvent(event);
        return;
      }
      handleMotionEvent(event, options);
    }

    function handleApiStatus(status) {
      renderPeopleStats({
        people: latestEvent ? readPeopleCount(latestEvent) : peopleStats.latest,
        ts: latestEvent && latestEvent.ts,
        online: Boolean(status && status.online),
        message: status && status.message,
      });
    }

    function renderPeopleStats(update) {
      if (!peopleView.count) {
        return;
      }
      const people = readPeopleCount(update);
      peopleStats.latest = people;
      peopleStats.peak = Math.max(peopleStats.peak, people);

      peopleView.count.textContent = String(people);

      updateSafetyAlert();
    }

    function pingDisplayPresence() {
      return;
    }

    function updateSafetyAlert() {
      const banner = document.getElementById("crowdAlert");
      if (!banner) return;
      const alert = resolveSafetyAlert({ safety_banner: latestSafetyBanner });
      const bannerText = banner.querySelector(".crowd-alert-text");
      banner.hidden = !alert.visible;
      banner.classList.toggle("is-warning", alert.visible && alert.level === "warning");
      banner.classList.toggle("is-normal", alert.visible && alert.level === "normal");
      setSafetyAlertClass(alert.visible);
      if (bannerText) {
        bannerText.textContent = alert.text || "安全提示";
      }
    }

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

    function applyDisplayFullscreen(mode) {
      const enabled = mode === "action" || mode === "story" || mode === "game";
      fullscreenRoots.forEach((node) => node.classList.toggle("display-fullscreen", enabled));
    }

    function setSafetyAlertClass(visible) {
      fullscreenRoots.forEach((node) => node.classList.toggle("has-safety-alert", Boolean(visible)));
    }

    function observeStoryFinale(finalePanel) {
      if (!finalePanel || !("MutationObserver" in window)) {
        return;
      }
      const sync = () => {
        document.body.classList.toggle("story-finale-open", finalePanel.classList.contains("is-visible"));
      };
      sync();
      const observer = new MutationObserver(sync);
      observer.observe(finalePanel, { attributes: true, attributeFilter: ["class"] });
      window.addEventListener("beforeunload", () => observer.disconnect(), { once: true });
    }

    function normalizeDisplayEvent(state, message) {
      const main = state.main || {};
      return {
        status: "ok",
        action: String(main.action || "idle"),
        confidence: Number(main.confidence || 0),
        id: Number(main.id || 0),
        ts: Number(message && message.ts) || Date.now() / 1000,
        people: readPeopleCount(main),
        source: main.source || {},
        mode: state.mode || (state.display && state.display.screen) || currentMode,
      };
    }

    function normalizeSafetyBannerFromPanel(panelState) {
      const banner = panelState && panelState.safety_banner;
      return resolveSafetyAlert({ safety_banner: banner });
    }

    function normalizeRemoteMode(mode) {
      const normalized = String(mode || "").toLowerCase();
      if (normalized === "story") return "story";
      if (normalized === "ar") return "ar";
      if (normalized === "safety") return "action";
      if (normalized === "idle") return "action";
      if (normalized === "action") return "action";
      return "";
    }

    function normalizeUiMode(mode) {
      const normalized = String(mode || "").toLowerCase();
      if (normalized === "game") return "game";
      return normalizeRemoteMode(normalized);
    }

    function normalizeBackendMode(mode) {
      const normalized = String(mode || "").toLowerCase();
      if (normalized === "story") return "story";
      if (normalized === "ar") return "ar";
      if (normalized === "action" || normalized === "game" || normalized === "idle" || normalized === "safety") {
        return "action";
      }
      return "";
    }

    function shouldApplyMode(remoteMode) {
      if (!remoteMode || remoteMode === currentMode) {
        return false;
      }
      if ((currentMode === "story" || currentMode === "game") && remoteMode === "action") {
        return false;
      }
      return true;
    }

    function openArPage() {
      // Serve ar.html from the visitor frontend. It still pulls the 310B
      // video stream via ?api=, so we forward both params here.
      const params = new URLSearchParams(window.location.search);
      const apiParam = (params.get("api") || apiClient.apiBase || "").replace(/\/$/, "");
      const photosParam = (params.get("photos") || "").replace(/\/$/, "");
      const arUrl = new URL("ar.html", window.location.href);
      if (apiParam) {
        arUrl.searchParams.set("api", apiParam);
      }
      if (photosParam) {
        arUrl.searchParams.set("photos", photosParam);
      }
      window.location.href = arUrl.toString();
    }

    function readPeopleCount(event) {
      const value = Number(event && event.people);
      if (!Number.isFinite(value) || value < 0) {
        return 0;
      }
      return Math.floor(value);
    }

    function formatEventTime(ts) {
      const numeric = Number(ts);
      const date = Number.isFinite(numeric)
        ? new Date(numeric > 1000000000000 ? numeric : numeric * 1000)
        : new Date();
      if (Number.isNaN(date.getTime())) {
        return "--:--:--";
      }
      return date.toLocaleTimeString("zh-CN", { hour12: false });
    }

    function handleMotionEvent(event, options) {
      if (controller.isBusy()) {
        return;
      }
      const motion = pickMotionAction(event);
      if (!motion) {
        return;
      }
      const key = buildEventKey(event, motion.libraryKey || motion.action);
      if (!options?.force && key === lastMotionKey) {
        return;
      }
      lastMotionKey = key;
      controller.triggerAction(motion.action, {
        remote: true,
        id: event.id || 0,
        confidence: formatConfidence(motion.confidence),
        library: motion.library,
        subject: motion.subject,
        libraryKey: motion.libraryKey,
        people: motion.people,
        videoSrc: motion.videoSrc,
      });
    }

    function bindGameBridge() {
      if (gameFrame) {
        gameFrame.addEventListener("load", () => {
          if (!gameReady && currentMode === "game" && !gameFailed) {
            showGameLoading(true);
          }
        });
      }
      if (gameReload) {
        gameReload.addEventListener("click", () => reloadGameFrame());
      }
      gameExitButtons.forEach((button) => {
        button.addEventListener("click", () => returnHomeFromGame());
      });
      window.addEventListener("message", handleGameMessage);
      window.addEventListener("keydown", handleGameKeyboardInput, { passive: false });
      window.addEventListener("resize", () => {
        if (currentMode === "game" && gameReady) {
          postGameMessage("bear-runner-resume", { refreshScale: true });
        }
      });
      window.addEventListener("beforeunload", () => {
        clearGameLoadTimer();
        postGameMessage("bear-runner-pause");
      }, { once: true });
    }

    function startGameMode() {
      lastGameMainAction = "none";
      gameFailed = false;
      if (stageEl) {
        stageEl.dataset.gameActive = "true";
      }
      if (gameStage) {
        gameStage.setAttribute("aria-hidden", "false");
      }
      hideGameFallback();
      ensureGameFrameLoaded();
      if (gameReady) {
        showGameLoading(false);
        focusGameFrame();
        postGameMessage("bear-runner-reset");
        postGameMessage("bear-runner-resume", { refreshScale: true });
      } else {
        showGameLoading(true);
        armGameLoadTimer();
      }
    }

    function stopGameMode(options) {
      lastGameMainAction = "none";
      clearGameLoadTimer();
      if (stageEl) {
        delete stageEl.dataset.gameActive;
      }
      if (gameStage) {
        gameStage.setAttribute("aria-hidden", "true");
      }
      showGameLoading(false);
      hideGameFallback();
      if (gameReady) {
        postGameMessage(options && options.reset ? "bear-runner-reset" : "bear-runner-pause");
      }
    }

    function ensureGameFrameLoaded() {
      if (!gameFrame || gameLoadStarted) {
        return;
      }
      const src = gameFrame.dataset.src || "";
      if (!src) {
        failGameLoad("Game iframe src missing");
        return;
      }
      gameLoadStarted = true;
      gameFrame.src = src;
    }

    function reloadGameFrame() {
      if (!gameFrame) {
        failGameLoad("Game iframe missing");
        return;
      }
      gameReady = false;
      gameFailed = false;
      hideGameFallback();
      showGameLoading(true);
      armGameLoadTimer();
      const src = gameFrame.dataset.src || gameFrame.getAttribute("src") || "";
      if (!src) {
        failGameLoad("Game iframe src missing");
        return;
      }
      gameLoadStarted = true;
      gameFrame.src = `${src.split("?")[0]}?reload=${Date.now()}`;
    }

    function handleGameMessage(event) {
      if (!isTrustedGameMessage(event)) {
        return;
      }
      const data = event.data || {};
      const type = String(data.type || "");
      if (type === "bear-runner-ready") {
        gameReady = true;
        gameFailed = false;
        clearGameLoadTimer();
        hideGameFallback();
        showGameLoading(false);
        if (currentMode === "game") {
          focusGameFrame();
          postGameMessage("bear-runner-resume", { refreshScale: true });
        } else {
          postGameMessage("bear-runner-pause");
        }
        return;
      }
      if (type === "bear-runner-home") {
        returnHomeFromGame();
      }
    }

    function handleGameEvent(event) {
      const action = normalizeGameMainAction(event && event.action);
      const isRisingWave = action === "wave" && lastGameMainAction !== "wave";
      lastGameMainAction = action;
      if (!isRisingWave || !gameReady || gameFailed) {
        return;
      }
      postGameMessage("bear-runner-input", { action: "jump", source: "websocket" });
    }

    function handleGameKeyboardInput(event) {
      if (currentMode !== "game" || !gameKeyboardCodes.has(event.code)) {
        return;
      }
      event.preventDefault();
      if (!gameReady || gameFailed) {
        return;
      }
      focusGameFrame();
      postGameMessage("bear-runner-input", { action: "jump", source: "keyboard" });
    }

    function normalizeGameMainAction(action) {
      const normalized = String(action || "").toLowerCase();
      if (normalized === "wave") return "wave";
      if (normalized === "none" || normalized === "neutral" || normalized === "idle" || !normalized) return "none";
      return normalized;
    }

    function postGameMessage(type, detail) {
      if (!gameFrame || !gameFrame.contentWindow) {
        return;
      }
      gameFrame.contentWindow.postMessage(Object.assign({ type }, detail || {}), gameTargetOrigin);
    }

    function focusGameFrame() {
      try {
        gameFrame?.focus();
      } catch {
        // Some embedded browser shells refuse iframe focus; parent-key routing still works.
      }
    }

    function isTrustedGameMessage(event) {
      if (!gameFrame || event.source !== gameFrame.contentWindow) {
        return false;
      }
      if (window.location.protocol === "file:") {
        return event.origin === "null" || event.origin === "" || event.origin === window.location.origin;
      }
      return event.origin === window.location.origin;
    }

    function armGameLoadTimer() {
      clearGameLoadTimer();
      gameLoadTimer = window.setTimeout(() => {
        if (!gameReady && currentMode === "game") {
          failGameLoad("Game ready timeout");
        }
      }, 18000);
    }

    function clearGameLoadTimer() {
      if (gameLoadTimer) {
        window.clearTimeout(gameLoadTimer);
        gameLoadTimer = null;
      }
    }

    function failGameLoad(reason) {
      gameFailed = true;
      clearGameLoadTimer();
      showGameLoading(false);
      if (gameFallback) {
        gameFallback.hidden = false;
      }
      controller.writeLog(reason || "Game load failed");
    }

    function hideGameFallback() {
      if (gameFallback) {
        gameFallback.hidden = true;
      }
    }

    function showGameLoading(visible) {
      if (gameLoading) {
        gameLoading.hidden = !visible;
      }
    }

    function returnHomeFromGame() {
      if (backendMode === "action") {
        switchMode("action", { forceEvent: true });
        return;
      }
      requestMode("action", { forceEvent: true });
    }

    function handleStoryEvent(event, options) {
      const expression = pickExpression(event);
      if (!expression) {
        return;
      }
      // Feed every detected expression frame to the state machine so it can
      // measure how long the user has been holding the target expression.
      // We intentionally don't gate on lastStoryKey here 鈥?the state machine
      // wants continuous samples, not just edge-triggered ones.
      story.onExpression(expression.label, expression.confidence);

      const key = expression.label;
      if (!options?.force && key === lastStoryKey) {
        return;
      }
      lastStoryKey = key;
    }
  });

  function pickMotionAction(event) {
    const source = event.source || {};
    const mapper = window.BearIP && window.BearIP.GestureActionMap;
    const candidates = [];

    MOTION_ACTIONS.forEach((action) => {
      const item = source[action] || {};
      if (item.active) {
        const people = readCandidatePeople(item, event);
        const library = mapper
          ? mapper.libraryForAction(action, item.amplitude_level)
          : fallbackLibraryForAction(action, item.amplitude_level);
        const subject = mapper ? mapper.subjectForPeople(people) : (people > 1 ? "you_all" : "you");
        const libraryKey = mapper ? mapper.libraryKeyFor(library, subject) : `${library}_${subject}`;
        candidates.push({
          action,
          confidence: Number(item.confidence || 0),
          order: mapper ? mapper.tieOrder(action) : MOTION_ACTIONS.indexOf(action),
          library,
          subject,
          libraryKey,
          people,
          videoSrc: mapper ? mapper.videoForLibraryKey(libraryKey, library) : "",
        });
      }
    });

    if (!candidates.length) {
      return null;
    }

    candidates.sort((a, b) => b.confidence - a.confidence || a.order - b.order);
    return candidates[0];
  }

  function fallbackLibraryForAction(action, amplitudeLevel) {
    if (action === "wave") return amplitudeLevel === "high" ? "enthusiastic" : "gentle";
    if (action === "heart") return "heart";
    if (action === "thumb") return "thumb";
    return "";
  }

  function readCandidatePeople(item, event) {
    const candidatePeople = Number(item && item.people);
    if (Number.isFinite(candidatePeople) && candidatePeople > 0) {
      return Math.floor(candidatePeople);
    }
    const eventPeople = Number(event && event.people);
    return Number.isFinite(eventPeople) && eventPeople > 0 ? Math.floor(eventPeople) : 1;
  }

  function pickExpression(event) {
    const source = event.source || {};
    const expression = source.expression || {};
    const label = normalizeExpression(expression.label);
    if (!label) {
      return null;
    }
    return {
      label,
      confidence: Number(expression.confidence || 0),
    };
  }

  function normalizeExpression(label) {
    const raw = String(label || "").toLowerCase();
    const normalized = EXPRESSION_ALIASES[raw] || raw;
    return EXPRESSION_ACTIONS.includes(normalized) ? normalized : "";
  }

  function buildEventKey(event, libraryKey) {
    const id = Number(event.id || 0);
    if (id > 0) {
      return `${id}:${libraryKey}`;
    }
    return `${libraryKey}`;
  }

  function formatConfidence(confidence) {
    return Number(confidence || 0).toFixed(2);
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.MotionSelector = { pickMotionAction };
})();
