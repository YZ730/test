import Phaser from "phaser";

const HOST_EVENTS = {
  input: "bear-runner-input",
  pause: "bear-runner-pause",
  resume: "bear-runner-resume",
  reset: "bear-runner-reset",
  ready: "bear-runner-ready",
  home: "bear-runner-home",
} as const;

let installed = false;
let gameRef: Phaser.Game | null = null;

const sameOrigin = (): string => window.location.origin;
const targetOrigin = (): string => window.location.protocol === "file:" ? "*" : window.location.origin;

const isParentMessage = (event: MessageEvent): boolean => {
  if (window.parent === window || event.source !== window.parent) {
    return false;
  }
  if (window.location.protocol === "file:") {
    return event.origin === "null" || event.origin === "" || event.origin === sameOrigin();
  }
  return event.origin === sameOrigin();
};

const activeScenes = (): Phaser.Scene[] => gameRef?.scene.getScenes(true) ?? [];

const emitToActiveScenes = (eventName: string): void => {
  activeScenes().forEach((scene) => scene.events.emit(eventName));
};

const refreshScale = (): void => {
  gameRef?.scale.refresh();
  activeScenes().forEach((scene) => scene.scale.refresh());
};

const pauseGame = (): void => {
  window.__BearRunnerPausedByHost = true;
  gameRef?.sound.pauseAll();
  emitToActiveScenes(HOST_EVENTS.pause);
};

const resumeGame = (refresh = false): void => {
  window.__BearRunnerPausedByHost = false;
  gameRef?.loop.wake();
  gameRef?.sound.resumeAll();
  if (refresh) {
    refreshScale();
  }
  emitToActiveScenes(HOST_EVENTS.resume);
};

const resetGame = (): void => {
  window.__BearRunnerPausedByHost = true;
  gameRef?.sound.stopAll();
  emitToActiveScenes(HOST_EVENTS.pause);
  gameRef?.scene.start("MenuScene");
};

const handleMessage = (event: MessageEvent): void => {
  if (!isParentMessage(event)) {
    return;
  }
  const data = event.data || {};
  const type = String(data.type || "");
  if (type === HOST_EVENTS.input && data.action === "jump") {
    window.dispatchEvent(new CustomEvent("bear-runner-jump", {
      detail: { source: data.source === "keyboard" ? "keyboard" : "websocket" },
    }));
    return;
  }
  if (type === HOST_EVENTS.pause) {
    pauseGame();
    return;
  }
  if (type === HOST_EVENTS.resume) {
    resumeGame(Boolean(data.refreshScale));
    return;
  }
  if (type === HOST_EVENTS.reset) {
    resetGame();
  }
};

export function installHostBridge(game: Phaser.Game): void {
  gameRef = game;
  window.__BearRunnerGame = game;
  if (!installed) {
    installed = true;
    window.addEventListener("message", handleMessage);
  }
}

export function announceReady(): void {
  window.BearRunnerReady = true;
  if (window.parent !== window) {
    window.parent.postMessage({ type: HOST_EVENTS.ready }, targetOrigin());
  }
}

export function requestHostHome(): void {
  if (window.parent !== window) {
    window.parent.postMessage({ type: HOST_EVENTS.home }, targetOrigin());
    return;
  }
  const target = new URL("../../../index.html", window.location.href);
  target.search = window.location.search;
  window.location.href = target.toString();
}
