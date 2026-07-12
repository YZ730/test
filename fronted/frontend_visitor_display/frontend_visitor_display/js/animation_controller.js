(function () {
  const ACTIONS = ["idle", "wave", "heart", "thumb", "happy", "surprise", "sad", "angry", "fear", "disgust", "neutral"];

  const COPY = {
    idle: ["Idle", "Waiting for interaction", "Waiting for gestures or expressions from the recognition side."],
    neutral: ["Neutral", "Story standby", "Neutral expression detected; keep the story idle."],
    wave: ["Wave", "Hello there", "Wave detected, playing the greeting response."],
    heart: ["Heart", "Heart received", "Heart gesture detected, playing the warm response."],
    thumb: ["Thumb", "Thumbs up received", "Thumb gesture detected, playing the thumbs-up response."],
    happy: ["Happy", "Story happy state", "Happy expression detected, switching story feedback."],
    surprise: ["Surprise", "Story surprise state", "Surprise expression detected, switching story feedback."],
    sad: ["Sad", "Story sad state", "Sad expression detected, switching story feedback."],
    angry: ["Angry", "Story angry state", "Angry expression detected, switching story feedback."],
    fear: ["Fear", "Story fear state", "Fear expression detected, switching story feedback."],
    disgust: ["Disgust", "Story disgust state", "Disgust expression detected, switching story feedback."],
  };
  const PILL_ACTIONS = ["idle", "wave", "heart", "thumb"];

  function create(options) {
    const actionVideo = options.actionVideo;
    let actionVideoErrorHandler = null;

    const state = {
      action: "idle",
      locked: false,
      isActionVideoPlaying: false,
      actionVideoPlaybackId: 0,
      lastActionAt: 0,
      timer: null,
      cooldownMs: 700,
      animationMs: {
        wave: 2600,
        heart: 2400,
        thumb: 2200,
        happy: 2200,
        surprise: 2200,
        sad: 2400,
        angry: 2200,
        fear: 2200,
        disgust: 2200,
        neutral: 1800,
      },
    };

    function isMotionVideoAction(action) {
      return action === "wave" || action === "heart" || action === "thumb";
    }

    function releaseActionVideoLock(playbackId) {
      if (playbackId === undefined || playbackId === state.actionVideoPlaybackId) {
        state.isActionVideoPlaying = false;
      }
    }

    function isCurrentActionPlayback(action, playbackId) {
      return state.action === action && state.actionVideoPlaybackId === playbackId;
    }

    function isBusy() {
      return state.isActionVideoPlaying === true;
    }

    function clearActionVideoErrorHandler() {
      if (actionVideo && actionVideoErrorHandler) {
        actionVideo.removeEventListener("error", actionVideoErrorHandler);
        actionVideoErrorHandler = null;
      }
    }

    function setCopy(action) {
      const copy = COPY[action] || COPY.idle;
      if (options.statusText) {
        options.statusText.textContent = copy[0];
      }
      if (options.bubbleTitle) {
        options.bubbleTitle.textContent = PILL_ACTIONS.includes(action) ? action : String(copy[0]).toLowerCase();
      }
      if (options.bubbleText) {
        options.bubbleText.textContent = copy[2];
      }
    }

    function writeLog(message) {
      if (!options.eventLog) {
        return;
      }
      const time = new Date().toLocaleTimeString("zh-CN", { hour12: false });
      options.eventLog.textContent = `Event log: ${time} - ${message}`;
    }

    function emitProbeEvent(name, detail) {
      const payload = Object.assign({ at: performance.now() }, detail || {});
      window.dispatchEvent(new CustomEvent(name, { detail: payload }));
      if (options.stage) {
        options.stage.dispatchEvent(new CustomEvent(name, { detail: payload }));
      }
    }

    function markAnimationVisible(action, mode, meta) {
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          emitProbeEvent("bearip:animation-visible", {
            action,
            mode,
            meta: meta || {},
          });
        });
      });
    }

    function stopActionMedia() {
      state.actionVideoPlaybackId += 1;
      releaseActionVideoLock();
      clearActionVideoErrorHandler();
      options.stage.classList.remove("is-video-active");
      if (actionVideo) {
        actionVideo.pause();
        actionVideo.currentTime = 0;
        actionVideo.classList.remove("is-playing");
      }
    }

    function resolveMedia(action, meta) {
      const mapper = window.BearIP && window.BearIP.GestureActionMap;
      const library = (meta && meta.library) || (mapper && mapper.libraryForAction(action, "low")) || "";
      const libraryKey = (meta && meta.libraryKey) || "";
      return {
        videoSrc: (meta && meta.videoSrc) || (mapper && mapper.videoForLibraryKey(libraryKey, library)) || "",
      };
    }

    function playActionMedia(action, meta, onPlaybackRejected) {
      const media = resolveMedia(action, meta || {});
      stopActionMedia();
      if (!actionVideo || !media.videoSrc) {
        options.stage.classList.remove("is-video-active");
        return false;
      }

      const playbackId = state.actionVideoPlaybackId + 1;
      state.actionVideoPlaybackId = playbackId;
      actionVideoErrorHandler = () => {
        const isCurrent = isCurrentActionPlayback(action, playbackId);
        actionVideoErrorHandler = null;
        if (isCurrent) {
          state.actionVideoPlaybackId += 1;
          releaseActionVideoLock();
          options.stage.classList.remove("is-video-active");
          actionVideo.classList.remove("is-playing");
          if (!state.timer) {
            scheduleFallbackReset(action);
          }
          writeLog(`${action} video load failed, CSS fallback`);
        }
      };
      actionVideo.addEventListener("error", actionVideoErrorHandler, { once: true });
      options.stage.classList.add("is-video-active");
      actionVideo.classList.add("is-playing");
      if (actionVideo.getAttribute("src") !== media.videoSrc) {
        actionVideo.src = media.videoSrc;
      }
      actionVideo.muted = false;
      actionVideo.currentTime = 0;
      const videoRequest = actionVideo.play();

      if (videoRequest && videoRequest.catch) {
        videoRequest.then(() => {
          if (isCurrentActionPlayback(action, playbackId)) {
            state.isActionVideoPlaying = true;
          }
        }).catch(() => {
          if (isCurrentActionPlayback(action, playbackId)) {
            state.actionVideoPlaybackId += 1;
            releaseActionVideoLock();
            clearActionVideoErrorHandler();
            options.stage.classList.remove("is-video-active");
            actionVideo.classList.remove("is-playing");
            if (typeof onPlaybackRejected === "function") {
              onPlaybackRejected();
            }
          }
        });
      } else {
        state.isActionVideoPlaying = true;
      }
      return true;
    }

    function unlockMedia() {
      if (actionVideo) {
        const previousMuted = actionVideo.muted;
        actionVideo.muted = true;
        const request = actionVideo.play();
        if (request && request.catch) {
          request.catch(() => writeLog("video unlock blocked by browser"));
        }
        actionVideo.pause();
        actionVideo.muted = previousMuted;
      }
    }

    function scheduleFallbackReset(action) {
      state.timer = window.setTimeout(resetStage, state.animationMs[action] || 2200);
    }

    function resetStage() {
      window.clearTimeout(state.timer);
      state.timer = null;
      state.action = "idle";
      state.locked = false;
      releaseActionVideoLock();
      options.stage.dataset.action = "idle";
      options.stage.classList.remove("is-active");
      stopActionMedia();
      setCopy("idle");
      writeLog("Returned to idle state");
      notify("idle");
    }

    function triggerAction(action, meta) {
      if (action === "reset") {
        resetStage();
        return true;
      }

      if (!ACTIONS.includes(action) || action === "idle") {
        writeLog(`Ignored unknown action ${action}`);
        emitProbeEvent("bearip:animation-rejected", {
          action,
          reason: "unknown_action",
          meta: meta || {},
        });
        return false;
      }

      if (isMotionVideoAction(action) && state.isActionVideoPlaying) {
        return false;
      }

      const now = Date.now();
      if (state.locked && state.action === action && now - state.lastActionAt < state.cooldownMs) {
        writeLog(`${action} rejected by cooldown`);
        emitProbeEvent("bearip:animation-rejected", {
          action,
          reason: "cooldown",
          meta: meta || {},
        });
        return false;
      }

      window.clearTimeout(state.timer);
      state.action = action;
      state.locked = true;
      state.lastActionAt = now;
      options.stage.dataset.action = action;
      options.stage.classList.add("is-active");
      emitProbeEvent("bearip:animation-start", {
        action,
        meta: meta || {},
      });

      let isVideoActionPlaying = false;
      if (isMotionVideoAction(action)) {
        isVideoActionPlaying = playActionMedia(action, meta, () => {
          emitProbeEvent("bearip:animation-rejected", {
            action,
            reason: "media_play_rejected",
            meta: meta || {},
          });
          if (state.action === action && !state.timer) {
            scheduleFallbackReset(action);
          }
        });
      } else {
        stopActionMedia();
      }

      setCopy(action);
      writeLog(meta && meta.remote ? `Remote action ${action} id=${meta.id} conf=${meta.confidence}` : `Triggered ${action}`);
      notify(action);

      if (!isVideoActionPlaying) {
        scheduleFallbackReset(action);
      }
      markAnimationVisible(action, isVideoActionPlaying ? "video" : "css", meta);
      return true;
    }

    function notify(action) {
      if (typeof options.onAction === "function") {
        options.onAction(action);
      }
    }

    function tryLoadBear(slotId, candidates) {
      const slot = document.getElementById(slotId);
      if (!slot) {
        return;
      }
      const img = slot.querySelector(".bear-img");
      let index = 0;

      function next() {
        if (index >= candidates.length) {
          slot.classList.remove("has-image");
          return;
        }
        img.src = candidates[index];
        index += 1;
      }

      img.addEventListener("load", () => {
        slot.classList.add("has-image");
      });
      img.addEventListener("error", next);
      next();
    }

    if (actionVideo) {
      actionVideo.addEventListener("ended", () => {
        if (state.action !== "idle") {
          resetStage();
        }
      });
    }

    tryLoadBear("bearDa", ["assets/animations/bear_idle.gif", "assets/animations/bear-da.gif", "assets/animations/bear-da.png"]);
    tryLoadBear("bearEr", ["assets/animations/bear_idle.gif", "assets/animations/bear-er.gif", "assets/animations/bear-er.png"]);
    setCopy("idle");

    return {
      triggerAction,
      resetStage,
      writeLog,
      unlockMedia,
      isBusy,
      get action() {
        return state.action;
      },
    };
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.AnimationController = { create };
})();
