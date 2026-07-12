(function () {
  const STORY_NODES = {
    intro: {
      image: "assets/story/scenes/1.png",
      title: "和熊大熊二一起寻宝",
      text: "做出【惊喜】或【难过】表情选择路线",
      timeoutSec: 8,
      branches: { surprise: "branch_1_1", sad: "branch_2_1" },
      defaultBranch: "branch_1_1",
    },
    branch_1_1: {
      image: "assets/story/scenes/2.png",
      title: "勇敢出发",
      text: "做出【生气】表情驱散迷雾",
      timeoutSec: 8,
      branches: { angry: "branch_1_2" },
      defaultBranch: "branch_1_2",
    },
    branch_1_2: {
      image: "assets/story/scenes/3.png",
      title: "发现线索",
      text: "做出【惊喜】表情发现宝藏线索",
      timeoutSec: 8,
      branches: { surprise: "branch_1_3" },
      defaultBranch: "branch_1_3",
    },
    branch_1_3: {
      image: "assets/story/scenes/4.png",
      title: "找到宝藏",
      text: "做出【开心】表情确认宝藏",
      timeoutSec: 8,
      branches: { happy: "ending_1" },
      defaultBranch: "ending_1",
    },
    ending_1: {
      image: "assets/story/scenes/4.png",
      title: "宝藏得主",
      text: "",
      timeoutSec: 8,
      branches: {},
      defaultBranch: null,
      isEnding: true,
    },
    branch_2_1: {
      image: "assets/story/scenes/4.png",
      title: "故事结束",
      text: "",
      timeoutSec: 8,
      branches: {},
      defaultBranch: null,
      isEnding: true,
    },
  };

  const LAYERED_SCENES = {
    intro: {
      base: "assets/story/layers/scene1/base.png",
      fallbackImage: "assets/story/scenes/1.png",
      sequence: [
        { layer: "bubble2", src: "assets/story/layers/scene1/bubble_bear_er.png", audio: "assets/story/audio/scene1_bear_er.mp3" },
        { layer: "bubble1", src: "assets/story/layers/scene1/bubble_bear_da.png", audio: "assets/story/audio/scene1_bear_da.mp3" },
      ],
      prompt: { src: "assets/story/layers/scene1/prompt.png", audio: "assets/story/audio/scene1_prompt.mp3" },
    },
    branch_1_1: {
      base: "assets/story/layers/scene2/base.png",
      fallbackImage: "assets/story/scenes/2.png",
      sequence: [
        { layer: "bubble1", src: "assets/story/layers/scene2/bubble_guangtouqiang.png", audio: "assets/story/audio/scene2_guangtouqiang.mp3" },
        { layer: "bubble2", src: "assets/story/layers/scene2/bubble_bear_er.png", audio: "assets/story/audio/scene2_bear_er.mp3" },
      ],
      prompt: { src: "assets/story/layers/scene2/prompt.png", audio: "assets/story/audio/scene2_prompt.mp3" },
    },
    branch_1_2: {
      base: "assets/story/layers/scene3/base.png",
      fallbackImage: "assets/story/scenes/3.png",
      sequence: [
        { layer: "bubble1", src: "assets/story/layers/scene3/bubble_guangtouqiang.png", audio: "assets/story/audio/scene3_guangtouqiang.mp3" },
        { layer: "bubble2", src: "assets/story/layers/scene3/bubble_bear_da.png", audio: "assets/story/audio/scene3_bear_da.mp3" },
        { layer: "bubble3", src: "assets/story/layers/scene3/bubble_narrator.png", audio: "assets/story/audio/scene3_narrator.mp3" },
      ],
      prompt: { src: "assets/story/layers/scene3/prompt.png", audio: "assets/story/audio/scene3_prompt.mp3" },
    },
    branch_1_3: {
      base: "assets/story/layers/scene4/base.png",
      fallbackImage: "assets/story/scenes/4.png",
      sequence: [
        { layer: "bubble1", src: "assets/story/layers/scene4/bubble_bear_da.png", audio: "assets/story/audio/scene4_bear_da.mp3" },
        { layer: "bubble2", src: "assets/story/layers/scene4/bubble_bear_er.png", audio: "assets/story/audio/scene4_bear_er.mp3" },
        { layer: "bubble3", src: "assets/story/layers/scene4/bubble_guangtouqiang.png", audio: "assets/story/audio/scene4_guangtouqiang.mp3" },
      ],
      prompt: { src: "assets/story/layers/scene4/prompt.png", audio: "assets/story/audio/scene4_prompt.mp3" },
    },
    branch_2_1: {
      base: "assets/story/layers/scene_branch2/base.png",
      fallbackImage: "assets/story/scenes/4.png",
      sequence: [
        { layer: "bubble2", src: "assets/story/layers/scene_branch2/bubble_bear_er.png", audio: "assets/story/audio/scene_branch2_bear_er.mp3" },
        { layer: "bubble1", src: "assets/story/layers/scene_branch2/bubble_bear_da.png", audio: "assets/story/audio/scene_branch2_bear_da.mp3" },
        { layer: "bubble3", src: "assets/story/layers/scene_branch2/bubble_narrator.png", audio: "assets/story/audio/scene_branch2_narrator.mp3" },
      ],
    },
  };

  const TRIGGER_LABEL = {
    surprise: "惊喜",
    angry: "生气",
    happy: "开心",
    sad: "难过",
    fear: "害怕",
    disgust: "厌恶",
    neutral: "平静",
  };

  const PHASE_PLAYING = "playing";
  const PHASE_WAITING = "waiting";
  const FADE_MS = 300;
  const CONFIDENCE_MIN = 0.4;
  const TICK_MS = 200;
  const INTRO_LOCK_MS = 3000;
  const AUDIO_FAIL_FALLBACK_MS = 1500;
  const PROMPT_TEXT_READ_MS = 2000;
  const PROMPT_UNLOCK_DELAY_MS = 1000;
  const STORY_MUSIC_SRC = "assets/story/story_music.mp3";
  const STORY_MUSIC_VOLUME = 0.35;

  function create(elements) {
    const {
      stage,
      sceneImage,
      progress,
      statusEl,
      statusText,
      countdown,
      finalePanel,
      replayButton,
      homeButton,
      sidePanelTitle,
      onAdvance,
      onComplete,
      onHomeClicked,
    } = elements || {};

    const storyLayerStage = document.getElementById("storyLayerStage");
    const storyLayerBase = document.getElementById("storyLayerBase");
    const storyLayerBubble1 = document.getElementById("storyLayerBubble1");
    const storyLayerBubble2 = document.getElementById("storyLayerBubble2");
    const storyLayerBubble3 = document.getElementById("storyLayerBubble3");
    const storyLayerPrompt = document.getElementById("storyLayerPrompt");
    const layerByName = {
      bubble1: storyLayerBubble1,
      bubble2: storyLayerBubble2,
      bubble3: storyLayerBubble3,
    };

    let active = false;
    let currentNodeId = "intro";
    let phase = PHASE_PLAYING;
    let secondsLeft = 0;
    let lastTickAt = 0;
    let timerId = null;
    let inputUnlockTimer = 0;
    let layerTimers = [];
    let audioElements = [];
    let backgroundMusic = null;
    let backgroundMusicUnlockHandler = null;
    let backgroundMusicAttemptId = 0;
    let playbackId = 0;

    function start() {
      playbackId += 1;
      active = true;
      currentNodeId = "intro";
      phase = PHASE_PLAYING;
      cancelTimer();
      cancelInputUnlock();
      clearLayersAndAudio();
      hideFinale();
      startBackgroundMusic();
      if (stage) stage.dataset.storyActive = "true";
      enterNode("intro");
    }

    function stop() {
      playbackId += 1;
      active = false;
      currentNodeId = "intro";
      phase = PHASE_PLAYING;
      cancelTimer();
      cancelInputUnlock();
      clearLayersAndAudio();
      stopBackgroundMusic();
      hideFinale();
      resetStatus();
      if (stage) stage.dataset.storyActive = "false";
    }

    function enterNode(nodeId) {
      const node = STORY_NODES[nodeId];
      if (!node) return;

      playbackId += 1;
      const runId = playbackId;
      currentNodeId = nodeId;
      phase = PHASE_PLAYING;
      secondsLeft = node.timeoutSec || 8;

      cancelTimer();
      cancelInputUnlock();
      clearLayersAndAudio();
      hideFinale();
      updateProgress(node);
      renderStatus();
      if (statusEl) statusEl.classList.remove("is-matched");

      if (LAYERED_SCENES[nodeId] && storyLayerStage && storyLayerBase) {
        playLayeredScene(nodeId, runId);
        return;
      }

      if (node.isEnding) {
        showEnding(node);
        return;
      }

      playFallbackScene(node, runId);
    }

    function playFallbackScene(node, runId) {
      hideLayerStage();
      if (sceneImage) {
        sceneImage.classList.add("is-fading");
        const fadeTimer = window.setTimeout(() => {
          if (playbackId !== runId) return;
          sceneImage.src = node.image;
          sceneImage.alt = node.title;
          sceneImage.classList.remove("is-fading");
        }, FADE_MS);
        layerTimers.push(fadeTimer);
      }
      const unlockTimer = window.setTimeout(() => {
        if (playbackId !== runId) return;
        unlockExpressionWait(node, runId);
      }, INTRO_LOCK_MS);
      layerTimers.push(unlockTimer);
    }

    function playLayeredScene(nodeId, runId) {
      const node = STORY_NODES[nodeId];
      const config = LAYERED_SCENES[nodeId];
      if (!node || !config) return;

      let baseFailed = false;
      showLayerStage();
      resetLayers();
      if (sceneImage) {
        sceneImage.style.display = "none";
        sceneImage.src = config.fallbackImage || node.image;
        sceneImage.alt = node.title;
      }

      storyLayerBase.onerror = () => {
        if (playbackId !== runId || baseFailed) return;
        baseFailed = true;
        useWholeImageFallback(node, config, runId);
      };
      storyLayerBase.onload = () => {
        if (playbackId !== runId || baseFailed) return;
        storyLayerBase.classList.add("is-visible");
      };
      storyLayerBase.style.display = "block";
      storyLayerBase.src = config.base;

      prepareLayerImages(config);
      runLayerStep(config, 0, runId, () => baseFailed, () => {
        if (playbackId !== runId || baseFailed) return;
        showPrompt(config, runId, () => baseFailed, () => {
          if (playbackId !== runId || baseFailed) return;
          if (node.isEnding) {
            showEnding(node);
          } else {
            unlockExpressionWait(node, runId);
          }
        });
      });
    }

    function prepareLayerImages(config) {
      (config.sequence || []).forEach((step) => {
        const el = layerByName[step.layer];
        if (!el) return;
        resetLayerImage(el);
        el.onerror = () => {
          el.dataset.loadFailed = "true";
          el.style.display = "none";
        };
        el.src = step.src;
      });

      if (storyLayerPrompt && config.prompt && config.prompt.src) {
        resetLayerImage(storyLayerPrompt);
        storyLayerPrompt.onerror = () => {
          storyLayerPrompt.dataset.loadFailed = "true";
          storyLayerPrompt.style.display = "none";
        };
        storyLayerPrompt.src = config.prompt.src;
      }
    }

    function runLayerStep(config, index, runId, isBaseFailed, onDone) {
      const sequence = config.sequence || [];
      if (index >= sequence.length) {
        onDone();
        return;
      }

      const step = sequence[index];
      const timer = window.setTimeout(() => {
        if (playbackId !== runId || isBaseFailed()) return;
        const el = layerByName[step.layer];
        if (!showLayer(el) || !step.audio) {
          runLayerStep(config, index + 1, runId, isBaseFailed, onDone);
          return;
        }
        playVoice(step.audio, () => {
          if (playbackId !== runId || isBaseFailed()) return;
          runLayerStep(config, index + 1, runId, isBaseFailed, onDone);
        });
      }, index === 0 ? 500 : 0);
      layerTimers.push(timer);
    }

    function showPrompt(config, runId, isBaseFailed, onDone) {
      const prompt = config.prompt || {};
      const appearedAt = Date.now();
      const promptVisible = prompt.src ? showLayer(storyLayerPrompt) : false;

      if (!promptVisible || !prompt.audio) {
        const timer = window.setTimeout(() => {
          if (playbackId !== runId || isBaseFailed()) return;
          onDone();
        }, 500);
        layerTimers.push(timer);
        return;
      }

      playVoice(prompt.audio, () => {
        if (playbackId !== runId || isBaseFailed()) return;
        const elapsed = Date.now() - appearedAt;
        const totalMs = Math.max(elapsed, PROMPT_TEXT_READ_MS) + PROMPT_UNLOCK_DELAY_MS;
        const timer = window.setTimeout(() => {
          if (playbackId !== runId || isBaseFailed()) return;
          onDone();
        }, Math.max(0, totalMs - elapsed));
        layerTimers.push(timer);
      }, 4000, 800);
    }

    function useWholeImageFallback(node, config, runId) {
      clearLayersAndAudio();
      hideLayerStage();
      if (sceneImage) {
        sceneImage.style.display = "block";
        sceneImage.classList.remove("is-fading");
        sceneImage.src = config.fallbackImage || node.image;
        sceneImage.alt = node.title;
      }
      phase = PHASE_PLAYING;
      secondsLeft = node.timeoutSec || 8;
      renderStatus();
      const timer = window.setTimeout(() => {
        if (playbackId !== runId) return;
        if (node.isEnding) {
          showEnding(node);
        } else {
          unlockExpressionWait(node, runId);
        }
      }, INTRO_LOCK_MS);
      layerTimers.push(timer);
    }

    function unlockExpressionWait(node, runId) {
      if (playbackId !== runId || !active) return;
      phase = PHASE_WAITING;
      secondsLeft = node.timeoutSec || 8;
      lastTickAt = Date.now();
      renderStatus();
      cancelTimer();
      timerId = window.setInterval(tick, TICK_MS);
    }

    function tick() {
      if (!active) {
        cancelTimer();
        return;
      }

      const node = STORY_NODES[currentNodeId];
      if (!node || node.isEnding) {
        cancelTimer();
        return;
      }

      if (phase !== PHASE_WAITING) {
        renderStatus();
        return;
      }

      const now = Date.now();
      const dt = (now - lastTickAt) / 1000;
      lastTickAt = now;
      secondsLeft -= dt;

      if (secondsLeft <= 0) {
        if (node.defaultBranch) {
          advance("timeout", node.defaultBranch);
        } else {
          showEnding(node);
        }
        return;
      }

      renderStatus();
    }

    function onExpression(label, confidence) {
      if (!active || phase !== PHASE_WAITING) return;
      const node = STORY_NODES[currentNodeId];
      if (!node || node.isEnding) return;

      const normalizedLabel = String(label || "").toLowerCase();
      const conf = Number(confidence || 0);
      const targetNodeId = node.branches && node.branches[normalizedLabel];
      const matches = Boolean(targetNodeId) && conf >= CONFIDENCE_MIN;

      if (matches) {
        if (statusEl) statusEl.classList.add("is-matched");
        advance("matched", targetNodeId);
      } else if (statusEl) {
        statusEl.classList.remove("is-matched");
      }
    }

    function advance(reason, targetNodeId) {
      const previousNode = STORY_NODES[currentNodeId];
      cancelTimer();
      cancelInputUnlock();
      if (typeof onAdvance === "function") {
        try { onAdvance(previousNode, reason); } catch (_e) { /* swallow */ }
      }
      if (targetNodeId && STORY_NODES[targetNodeId]) {
        enterNode(targetNodeId);
      } else if (previousNode && previousNode.isEnding) {
        showEnding(previousNode);
      }
    }

    function showEnding(node) {
      cancelTimer();
      cancelInputUnlock();
      clearLayersAndAudio();
      stopBackgroundMusic();
      phase = PHASE_PLAYING;
      active = true;
      if (sceneImage) {
        sceneImage.style.display = "block";
        sceneImage.classList.remove("is-fading");
        sceneImage.src = node.image;
        sceneImage.alt = node.title;
      }
      updateProgress(node);
      if (statusText) statusText.textContent = "";
      if (countdown) countdown.textContent = "";
      if (finalePanel) {
        const card = finalePanel.querySelector(".story-finale-card");
        if (card) {
          const title = card.querySelector("h2");
          const copy = card.querySelector("p");
          if (title) title.textContent = "故事完结";
          if (copy) copy.textContent = "守护森林才是真正的宝藏！可以再挑战一次，或返回首页继续互动。";
        }
        finalePanel.classList.add("is-visible");
        finalePanel.setAttribute("aria-hidden", "false");
      }
      if (typeof onComplete === "function") {
        try { onComplete(node); } catch (_e) { /* swallow */ }
      }
    }

    function renderStatus() {
      const node = STORY_NODES[currentNodeId];
      if (!node || !statusText || !countdown) return;

      if (node.isEnding) {
        statusText.textContent = "";
        countdown.textContent = "";
        return;
      }

      if (phase === PHASE_PLAYING) {
        statusText.textContent = "剧情播放中...";
      } else {
        const targets = Object.keys(node.branches || {}).map((key) => TRIGGER_LABEL[key] || key);
        statusText.textContent = targets.length
          ? `请做出【${targets.join("】或【")}】表情`
          : (node.text || "");
      }
      countdown.textContent = `${Math.max(0, Math.ceil(secondsLeft))}s`;
    }

    function updateProgress(node) {
      if (progress) progress.textContent = node.title;
      if (sidePanelTitle) sidePanelTitle.textContent = node.title;
    }

    function resetStatus() {
      if (statusEl) statusEl.classList.remove("is-matched");
      if (statusText) statusText.textContent = "等待你做出【惊喜】表情";
      if (countdown) countdown.textContent = "8s";
    }

    function cancelTimer() {
      if (timerId) {
        window.clearInterval(timerId);
        timerId = null;
      }
    }

    function cancelInputUnlock() {
      if (inputUnlockTimer) {
        window.clearTimeout(inputUnlockTimer);
        inputUnlockTimer = 0;
      }
    }

    function clearLayersAndAudio() {
      layerTimers.forEach((timer) => window.clearTimeout(timer));
      layerTimers = [];
      audioElements.forEach((audio) => {
        try {
          audio.pause();
          audio.currentTime = 0;
        } catch (_e) {
          /* ignore media cleanup errors */
        }
        audio.onended = null;
        audio.onerror = null;
      });
      audioElements = [];
      resetLayers();
      hideLayerStage();
    }

    function startBackgroundMusic() {
      backgroundMusicAttemptId += 1;
      const attemptId = backgroundMusicAttemptId;
      cancelBackgroundMusicUnlock();
      if (!backgroundMusic) {
        backgroundMusic = new Audio(STORY_MUSIC_SRC);
        backgroundMusic.loop = true;
        backgroundMusic.preload = "auto";
        backgroundMusic.volume = STORY_MUSIC_VOLUME;
      }
      try {
        backgroundMusic.currentTime = 0;
      } catch (_e) {
        /* ignore seek errors before metadata is ready */
      }
      const playPromise = backgroundMusic.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch(() => {
          if (!active || backgroundMusicAttemptId !== attemptId) return;
          backgroundMusicUnlockHandler = () => {
            if (!active || backgroundMusicAttemptId !== attemptId) return;
            cancelBackgroundMusicUnlock();
            backgroundMusic.play().catch(() => {});
          };
          ["pointerdown", "keydown", "touchstart"].forEach((name) => {
            window.addEventListener(name, backgroundMusicUnlockHandler, { once: true, passive: true });
          });
        });
      }
    }

    function stopBackgroundMusic() {
      backgroundMusicAttemptId += 1;
      cancelBackgroundMusicUnlock();
      if (!backgroundMusic) return;
      try {
        backgroundMusic.pause();
        backgroundMusic.currentTime = 0;
      } catch (_e) {
        /* ignore media cleanup errors */
      }
    }

    function cancelBackgroundMusicUnlock() {
      if (!backgroundMusicUnlockHandler) return;
      ["pointerdown", "keydown", "touchstart"].forEach((name) => {
        window.removeEventListener(name, backgroundMusicUnlockHandler);
      });
      backgroundMusicUnlockHandler = null;
    }

    function playVoice(src, onDone, minSafetyMs, failFallbackMs) {
      const runId = playbackId;
      const audio = new Audio(src);
      let done = false;
      let safetyTimer = null;
      let failTimer = null;
      const minMs = minSafetyMs != null ? minSafetyMs : 8000;
      const failMs = failFallbackMs != null ? failFallbackMs : AUDIO_FAIL_FALLBACK_MS;

      audioElements.push(audio);

      function finishOnce() {
        if (done) return;
        done = true;
        if (safetyTimer) window.clearTimeout(safetyTimer);
        if (failTimer) window.clearTimeout(failTimer);
        try {
          audio.pause();
          audio.currentTime = 0;
        } catch (_e) {
          /* ignore media cleanup errors */
        }
        audio.onended = null;
        audio.onerror = null;
        if (onDone) onDone();
      }

      function scheduleSafety(ms) {
        if (safetyTimer) window.clearTimeout(safetyTimer);
        safetyTimer = window.setTimeout(() => {
          if (playbackId !== runId || done) return;
          finishOnce();
        }, ms);
        layerTimers.push(safetyTimer);
      }

      function scheduleFailFallback() {
        if (done || failTimer) return;
        failTimer = window.setTimeout(() => {
          if (playbackId !== runId || done) return;
          finishOnce();
        }, failMs);
        layerTimers.push(failTimer);
      }

      audio.addEventListener("loadedmetadata", () => {
        if (playbackId !== runId || done) return;
        const durationMs = Number.isFinite(audio.duration) ? audio.duration * 1000 : minMs;
        scheduleSafety(Math.max(durationMs + 2000, minMs));
      });

      const metadataTimer = window.setTimeout(() => {
        if (playbackId !== runId || done || safetyTimer) return;
        scheduleSafety(minMs);
      }, 3000);
      layerTimers.push(metadataTimer);

      audio.onended = () => {
        if (playbackId !== runId || done) return;
        finishOnce();
      };
      audio.onerror = () => {
        if (playbackId !== runId || done) return;
        scheduleFailFallback();
      };

      const playPromise = audio.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch(() => {
          if (playbackId !== runId || done) return;
          scheduleFailFallback();
        });
      }
    }

    function resetLayers() {
      [storyLayerBase, storyLayerBubble1, storyLayerBubble2, storyLayerBubble3, storyLayerPrompt].forEach((el) => {
        if (!el) return;
        resetLayerImage(el);
        el.removeAttribute("src");
      });
    }

    function resetLayerImage(el) {
      el.classList.remove("is-visible");
      el.style.display = "none";
      el.dataset.loadFailed = "false";
      el.onload = null;
      el.onerror = null;
    }

    function showLayer(el) {
      if (!el || el.dataset.loadFailed === "true") return false;
      el.style.display = "block";
      const timer = window.setTimeout(() => {
        if (el.dataset.loadFailed !== "true") el.classList.add("is-visible");
      }, 20);
      layerTimers.push(timer);
      return true;
    }

    function showLayerStage() {
      if (storyLayerStage) {
        storyLayerStage.style.display = "block";
        storyLayerStage.setAttribute("aria-hidden", "false");
      }
    }

    function hideLayerStage() {
      if (document.activeElement && storyLayerStage && storyLayerStage.contains(document.activeElement)) {
        document.activeElement.blur();
      }
      if (storyLayerStage) {
        storyLayerStage.style.display = "none";
        storyLayerStage.setAttribute("aria-hidden", "true");
      }
      if (sceneImage) sceneImage.style.display = "block";
    }

    function hideFinale() {
      if (document.activeElement && finalePanel && finalePanel.contains(document.activeElement)) {
        document.activeElement.blur();
      }
      if (finalePanel) {
        finalePanel.classList.remove("is-visible");
        finalePanel.setAttribute("aria-hidden", "true");
      }
    }

    if (replayButton) {
      replayButton.addEventListener("click", () => {
        start();
      });
    }
    if (homeButton) {
      homeButton.addEventListener("click", () => {
        stop();
        if (typeof onHomeClicked === "function") onHomeClicked();
      });
    }

    return {
      start,
      stop,
      onExpression,
      updateExpression(label) {
        onExpression(label, 1.0);
      },
      currentSceneIndex() {
        return Object.keys(STORY_NODES).indexOf(currentNodeId);
      },
      isActive() {
        return active;
      },
    };
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.StoryMode = { create, STORY_NODES };
})();
