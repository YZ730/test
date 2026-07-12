import Phaser from "phaser";
import { announceReady } from "../bridge/hostBridge";

const PLAYER_RUN_FRAME = {
  width: 435,
  height: 434,
} as const;

const FORMAL_IMAGES = [
  ["player-bear-formal", "formal/player-bear-formal.png"],
  ["player-gameover", "formal/player-gameover.png"],
  ["menu-background", "formal/menu-background.png"],
  ["game-title", "formal/game-title.png"],
  ["forest-sky", "formal/forest-sky.png"],
  ["forest-mountain", "formal/forest-mountain.png"],
  ["forest-far", "formal/forest-far.png"],
  ["forest-near", "formal/forest-mid.png"],
  ["forest-front", "formal/forest-front.png"],
  ["ground", "formal/ground-tile.png"],
  ["ground-top", "formal/ground-top.png"],
  ["obstacle-stump", "formal/obstacle-stump.png"],
  ["obstacle-rock", "formal/obstacle-rock.png"],
  ["obstacle-crate", "formal/obstacle-crate.png"],
  ["obstacle-log", "formal/obstacle-log-clean.png"],
  ["obstacle-hive", "formal/obstacle-hive-clean.png"],
  ["obstacle-honey-barrel", "formal/obstacle-honey-barrel-clean.png"],
  ["collect-coin", "formal/collect-paw-coin-clean.png"],
  ["ui-button-primary", "formal/ui-button-primary.png"],
  ["ui-button-secondary", "formal/ui-button-secondary.png"],
  ["ui-panel-menu", "formal/ui-panel-menu.png"],
  ["ui-panel-gameover", "formal/ui-panel-gameover.png"],
  ["ui-score-panel", "formal/ui-score-panel.png"],
  ["ui-speed-panel", "formal/ui-speed-panel.png"],
] as const;

const AUDIO_FILES = [
  ["runner-bgm", "background-music.mp3"],
] as const;

const getGameAssetUrl = (fileName: string): string => {
  if (import.meta.env.DEV) {
    return `/assets/game/${fileName}`;
  }
  return `assets/game/${fileName}`;
};

export class BootScene extends Phaser.Scene {
  public constructor() {
    super("BootScene");
  }

  public preload(): void {
    window.__BearRunnerAssetFailures = 0;
    this.load.on(Phaser.Loader.Events.FILE_LOAD_ERROR, () => {
      window.__BearRunnerAssetFailures = (window.__BearRunnerAssetFailures ?? 0) + 1;
    });
    this.load.spritesheet("player-run", getGameAssetUrl("player-run.png"), {
      frameWidth: PLAYER_RUN_FRAME.width,
      frameHeight: PLAYER_RUN_FRAME.height,
    });
    FORMAL_IMAGES.forEach(([key, fileName]) => {
      this.load.image(key, getGameAssetUrl(fileName));
    });
    AUDIO_FILES.forEach(([key, fileName]) => {
      this.load.audio(key, getGameAssetUrl(fileName));
    });
  }

  public create(): void {
    this.createBearTexture();
    this.createGroundTexture();
    this.createForestTextures();
    this.createObstacleTextures();
    this.createFallbackGameplayTextures();
    this.createPlayerAnimations();
    announceReady();
    this.scene.start("MenuScene");
  }

  private createBearTexture(): void {
    if (this.textures.exists("player-bear")) {
      return;
    }
    const graphics = this.add.graphics();
    graphics.fillStyle(0x744321, 1);
    graphics.fillCircle(27, 28, 18);
    graphics.fillCircle(83, 28, 18);
    graphics.fillRoundedRect(18, 32, 74, 84, 35);
    graphics.fillCircle(55, 53, 37);
    graphics.fillStyle(0xc8874e, 1);
    graphics.fillEllipse(55, 70, 44, 30);
    graphics.fillStyle(0x2d221d, 1);
    graphics.fillCircle(41, 53, 5);
    graphics.fillCircle(69, 53, 5);
    graphics.fillCircle(55, 66, 6);
    graphics.lineStyle(3, 0x2d221d, 1);
    graphics.beginPath();
    graphics.arc(55, 71, 11, 0.15, Math.PI - 0.15, false);
    graphics.strokePath();
    graphics.fillStyle(0xf5c542, 1);
    graphics.fillRoundedRect(27, 91, 56, 22, 8);
    graphics.generateTexture("player-bear", 110, 128);
    graphics.destroy();
  }

  private createPlayerAnimations(): void {
    if (!this.textures.exists("player-run") || this.anims.exists("player-run-cycle")) {
      return;
    }
    this.anims.create({
      key: "player-run-cycle",
      frames: this.anims.generateFrameNumbers("player-run", { start: 0, end: 7 }),
      // Eight normalized frames keep the stride continuous without making
      // the runner look like it is hopping or kneeling between poses.
      frameRate: 14,
      repeat: -1,
    });
  }

  private createGroundTexture(): void {
    if (this.textures.exists("ground")) {
      return;
    }
    const graphics = this.add.graphics();
    graphics.fillStyle(0x6f4423, 1);
    graphics.fillRect(0, 0, 256, 92);
    graphics.fillStyle(0x3d9445, 1);
    graphics.fillRect(0, 0, 256, 17);
    graphics.fillStyle(0xa26936, 1);
    for (let x = 0; x < 256; x += 42) {
      graphics.fillCircle(x + 12, 38, 3);
      graphics.fillCircle(x + 29, 69, 2);
    }
    graphics.generateTexture("ground", 256, 92);
    graphics.destroy();
  }

  private createForestTextures(): void {
    if (!this.textures.exists("forest-far")) {
      const far = this.add.graphics();
      far.fillStyle(0x4d9f78, 1);
      far.fillTriangle(0, 420, 250, 120, 500, 420);
      far.fillTriangle(300, 420, 650, 90, 1000, 420);
      far.fillTriangle(760, 420, 1100, 160, 1280, 420);
      far.fillStyle(0x2b7558, 1);
      far.fillRect(0, 400, 1280, 130);
      far.generateTexture("forest-far", 1280, 530);
      far.destroy();
    }
    if (!this.textures.exists("forest-near")) {
      const near = this.add.graphics();
      near.fillStyle(0x287548, 1);
      for (let x = 0; x < 1280; x += 112) {
        near.fillRect(x + 46, 195, 16, 280);
        near.fillCircle(x + 55, 160, 68);
        near.fillCircle(x + 18, 195, 46);
        near.fillCircle(x + 92, 204, 48);
      }
      near.generateTexture("forest-near", 1280, 500);
      near.destroy();
    }
  }

  private createObstacleTextures(): void {
    this.createObstacleTexture("obstacle-stump", (graphics) => {
      graphics.fillStyle(0x704321, 1);
      graphics.fillRoundedRect(14, 35, 88, 91, 12);
      graphics.fillStyle(0xd7a564, 1);
      graphics.fillEllipse(58, 34, 88, 28);
      graphics.lineStyle(4, 0x8b5d32, 1);
      graphics.strokeEllipse(58, 34, 52, 14);
    });
    this.createObstacleTexture("obstacle-rock", (graphics) => {
      graphics.fillStyle(0x78858a, 1);
      graphics.fillTriangle(10, 124, 38, 38, 105, 124);
      graphics.fillTriangle(42, 124, 77, 18, 120, 124);
      graphics.fillStyle(0xaeb9b6, 1);
      graphics.fillTriangle(48, 80, 77, 25, 92, 79);
    });
    this.createObstacleTexture("obstacle-crate", (graphics) => {
      graphics.fillStyle(0xaf6d2d, 1);
      graphics.fillRoundedRect(13, 25, 94, 100, 7);
      graphics.lineStyle(10, 0xe2ad55, 1);
      graphics.beginPath();
      graphics.moveTo(23, 35);
      graphics.lineTo(97, 115);
      graphics.moveTo(97, 35);
      graphics.lineTo(23, 115);
      graphics.strokePath();
    });
  }

  /**
   * The visual pack currently contains three obstacle files. These small
   * generated textures complete the required five obstacle families and keep
   * the game playable even when a future asset export omits them.
   */
  private createFallbackGameplayTextures(): void {
    if (!this.textures.exists("obstacle-log")) {
      const log = this.add.graphics();
      log.fillStyle(0x754020, 1);
      log.fillRoundedRect(4, 22, 172, 58, 28);
      log.fillStyle(0xc9833d, 1);
      log.fillCircle(156, 51, 27);
      log.lineStyle(4, 0x8d5427, 1);
      log.strokeCircle(156, 51, 17);
      log.generateTexture("obstacle-log", 180, 102);
      log.destroy();
    }
    if (!this.textures.exists("obstacle-hive")) {
      const hive = this.add.graphics();
      hive.fillStyle(0xf3ad20, 1);
      hive.fillRoundedRect(22, 16, 76, 96, 30);
      hive.fillStyle(0xffd85a, 1);
      hive.fillRect(22, 39, 76, 12);
      hive.fillRect(22, 66, 76, 12);
      hive.fillStyle(0x5a3214, 1);
      hive.fillCircle(60, 83, 9);
      hive.generateTexture("obstacle-hive", 120, 128);
      hive.destroy();
    }
    if (!this.textures.exists("collect-coin")) {
      const honey = this.add.graphics();
      honey.fillStyle(0xffc22f, 1);
      honey.fillCircle(30, 30, 27);
      honey.lineStyle(4, 0xffef83, 1);
      honey.strokeCircle(30, 30, 21);
      honey.fillStyle(0x8a5717, 1);
      honey.fillTriangle(30, 12, 46, 22, 46, 40);
      honey.fillTriangle(30, 12, 14, 22, 14, 40);
      honey.fillTriangle(30, 48, 46, 40, 46, 22);
      honey.fillTriangle(30, 48, 14, 40, 14, 22);
      honey.generateTexture("collect-coin", 60, 60);
      honey.destroy();
    }
  }

  private createObstacleTexture(name: string, draw: (graphics: Phaser.GameObjects.Graphics) => void): void {
    if (this.textures.exists(name)) {
      return;
    }
    const graphics = this.add.graphics();
    draw(graphics);
    graphics.generateTexture(name, 130, 130);
    graphics.destroy();
  }
}
