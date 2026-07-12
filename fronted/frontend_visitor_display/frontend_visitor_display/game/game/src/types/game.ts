export type JumpSource = "keyboard" | "pointer" | "websocket" | "debug";

export type BearRunnerHostMessage =
  | "bear-runner-input"
  | "bear-runner-pause"
  | "bear-runner-resume"
  | "bear-runner-reset";

export type BearRunnerClientMessage =
  | "bear-runner-ready"
  | "bear-runner-home";

export type PlayerState = "countdown" | "running" | "jumping" | "falling" | "hit" | "paused" | "gameover";

export interface GameOverData {
  score: number;
  highScore: number;
  distanceScore: number;
  honeyCount: number;
  isNewRecord: boolean;
}

export interface BearRunnerState {
  ready: boolean;
  running: boolean;
  paused: boolean;
  gameOver: boolean;
  playerState: PlayerState;
  lastInputSource: JumpSource | "";
}

declare global {
  interface Window {
    BearRunnerInput?: {
      triggerJump: () => void;
      getState: () => BearRunnerState;
    };
    BearRunnerReady?: boolean;
    __BearRunnerState?: BearRunnerState;
    __BearRunnerAssetFailures?: number;
    __showGameLoadError?: () => void;
    __BearRunnerGame?: unknown;
    __BearRunnerPausedByHost?: boolean;
  }
}

export {};
