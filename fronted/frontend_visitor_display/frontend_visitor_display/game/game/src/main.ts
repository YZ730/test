import Phaser from "phaser";
import "./styles.css";
import { GAME } from "./config";
import { BootScene } from "./scenes/BootScene";
import { MenuScene } from "./scenes/MenuScene";
import { RunnerScene } from "./scenes/RunnerScene";
import { GameOverScene } from "./scenes/GameOverScene";
import { installHostBridge } from "./bridge/hostBridge";
import type { BearRunnerState } from "./types/game";

const root = document.getElementById("game-root");

if (!root) {
  window.__showGameLoadError?.();
  throw new Error("Missing #game-root mount element");
}

const idleState = (): BearRunnerState => window.__BearRunnerState ?? {
  ready: true,
  running: false,
  paused: false,
  gameOver: false,
  playerState: "countdown",
  lastInputSource: "",
};

// This public bridge remains present across scene changes. A future 310B
// recognizer only needs to call triggerJump(), never touch a Phaser scene.
window.BearRunnerInput = {
  triggerJump: () => window.dispatchEvent(new CustomEvent("bear-runner-jump")),
  getState: idleState,
};

const game = new Phaser.Game({
  type: Phaser.AUTO,
  parent: root,
  backgroundColor: "#72c9ec",
  physics: {
    default: "arcade",
    arcade: { gravity: { x: 0, y: GAME.gravity }, debug: false },
  },
  scale: {
    mode: Phaser.Scale.FIT,
    autoCenter: Phaser.Scale.CENTER_BOTH,
    width: GAME.width,
    height: GAME.height,
  },
  scene: [BootScene, MenuScene, RunnerScene, GameOverScene],
});

installHostBridge(game);
