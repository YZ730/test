import Phaser from "phaser";
import type { BearRunnerState, JumpSource } from "../types/game";

export class InputController extends Phaser.Events.EventEmitter {
  private readonly keyboardHandler: (event: KeyboardEvent) => void;
  private readonly pointerHandler: () => void;
  private readonly bridgeHandler: (event: Event) => void;
  private active = true;
  private destroyed = false;
  private lastInputSource: JumpSource | "" = "";
  private stateProvider?: () => BearRunnerState;

  public constructor(private readonly scene: Phaser.Scene) {
    super();
    this.keyboardHandler = (event) => {
      if (["Space", "ArrowUp", "KeyW"].includes(event.code)) {
        event.preventDefault();
        this.requestJump("keyboard");
      }
    };
    this.pointerHandler = () => this.requestJump("pointer");
    this.bridgeHandler = (event) => {
      const detail = event instanceof CustomEvent ? event.detail || {} : {};
      this.requestJump(detail.source === "keyboard" ? "keyboard" : "websocket");
    };
    window.addEventListener("keydown", this.keyboardHandler, { passive: false });
    scene.input.on("pointerdown", this.pointerHandler);
    window.addEventListener("bear-runner-jump", this.bridgeHandler);
  }

  public requestJump(source: JumpSource): void {
    if (!this.active) return;
    this.lastInputSource = source;
    this.emit("jump", source);
  }

  public setActive(active: boolean): void {
    this.active = active;
  }

  public get lastSource(): JumpSource | "" {
    return this.lastInputSource;
  }

  public setStateProvider(provider: () => BearRunnerState): void {
    this.stateProvider = provider;
  }

  private getState(): BearRunnerState {
    return this.stateProvider?.() ?? {
      ready: true,
      running: this.active,
      paused: !this.active,
      gameOver: !this.scene.scene.isActive("RunnerScene"),
      playerState: this.active ? "running" : "paused",
      lastInputSource: this.lastInputSource,
    };
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.active = false;
    window.removeEventListener("keydown", this.keyboardHandler);
    window.removeEventListener("bear-runner-jump", this.bridgeHandler);
    this.scene.input.off("pointerdown", this.pointerHandler);
    this.removeAllListeners();
  }
}
