import Phaser from "phaser";
import { GAME } from "../config";
import { requestHostHome } from "../bridge/hostBridge";
import type { GameOverData } from "../types/game";

export class GameOverScene extends Phaser.Scene {
  public constructor() {
    super("GameOverScene");
  }

  public create(data: GameOverData): void {
    const root = document.getElementById("game-root");
    if (root) {
      root.dataset.scene = "gameover";
      root.dataset.score = String(data.score);
      root.dataset.highScore = String(data.highScore);
    }
    window.__BearRunnerState = {
      ready: true,
      running: false,
      paused: Boolean(window.__BearRunnerPausedByHost),
      gameOver: true,
      playerState: "gameover",
      lastInputSource: window.__BearRunnerState?.lastInputSource ?? "",
    };
    this.drawBackdrop();
    this.drawPanel(data);
    if (data.isNewRecord) this.celebrateNewRecord();
    this.input.keyboard?.once("keydown-ENTER", () => this.scene.start("RunnerScene"));
    this.input.keyboard?.once("keydown-R", () => this.scene.start("RunnerScene"));
    this.input.keyboard?.once("keydown-H", () => this.returnHome());
  }

  private drawBackdrop(): void {
    if (this.textures.exists("menu-background")) {
      this.add.image(640, 360, "menu-background").setDisplaySize(GAME.width, GAME.height);
      this.add.rectangle(640, 360, GAME.width, GAME.height, 0x102224, 0.52);
      return;
    }
    this.add.rectangle(640, 360, GAME.width, GAME.height, 0x173a38);
    this.add.image(640, 415, "forest-far").setAlpha(0.42);
  }

  private drawPanel(data: GameOverData): void {
    const formal = this.textures.exists("ui-panel-gameover");
    if (formal) {
      this.add.image(640, 370, "ui-panel-gameover").setDisplaySize(780, 476).setDepth(2);
      if (this.textures.exists("player-gameover")) this.add.image(410, 456, "player-gameover").setDisplaySize(222, 240).setDepth(4);
    } else {
      this.add.rectangle(640, 360, 700, 480, 0x0e292d, 0.84).setStrokeStyle(4, 0xffd15c, 0.8);
    }
    const ink = formal ? "#5d3411" : "#ffffff";
    const stroke = formal ? "#fff8e5" : "";
    this.add.text(690, 205, "游戏结束", this.infoStyle(54, "#a14f00", "#fff5d8", 4)).setOrigin(0.5).setDepth(5);
    if (data.isNewRecord) {
      this.add.text(690, 250, "新纪录！", this.infoStyle(27, "#ef7e17", "#fff7da", 3)).setOrigin(0.5).setDepth(5);
    }
    this.add.text(716, 305, `本局总分 ${data.score}`, this.infoStyle(30, ink, stroke)).setOrigin(0.5).setDepth(5);
    this.add.text(716, 349, `距离 ${data.distanceScore}  ·  蜂蜜 × ${data.honeyCount}`, this.infoStyle(23, ink, stroke)).setOrigin(0.5).setDepth(5);
    this.add.text(716, 392, `最高分 ${data.highScore}`, this.infoStyle(26, ink, stroke)).setOrigin(0.5).setDepth(5);
    this.makeButton(620, 478, "重新开始", "ui-button-primary", 304, 72, () => this.scene.start("RunnerScene"));
    this.makeButton(620, 558, "返回首页", "ui-button-secondary", 266, 64, () => this.returnHome());
  }

  private infoStyle(size: number, color: string, stroke = "", strokeThickness = 0): Phaser.Types.GameObjects.Text.TextStyle {
    return { fontFamily: "Microsoft YaHei, sans-serif", fontSize: `${size}px`, fontStyle: "bold", color, stroke, strokeThickness };
  }

  private makeButton(x: number, y: number, label: string, texture: string, width: number, height: number, onClick: () => void): void {
    const image = this.textures.exists(texture)
      ? this.add.image(0, 0, texture).setDisplaySize(width, height)
      : this.add.rectangle(0, 0, width, height, texture === "ui-button-primary" ? 0xf3b93f : 0x57a987, 1);
    const text = this.add.text(0, 1, label, { fontFamily: "Microsoft YaHei, sans-serif", fontSize: "27px", fontStyle: "bold", color: texture === "ui-button-primary" ? "#5f2f05" : "#fffbe8" }).setOrigin(0.5);
    const button = this.add.container(x, y, [image, text]).setSize(width, height).setDepth(7);
    const hit = this.add.zone(x, y, width, height).setDepth(8).setInteractive({ useHandCursor: true });
    hit.on("pointerdown", onClick);
    hit.on("pointerover", () => button.setScale(1.03));
    hit.on("pointerout", () => button.setScale(1));
  }

  private celebrateNewRecord(): void {
    const colors = [0xffd15c, 0xff7b5b, 0x7ee0a8, 0x6ec8ff];
    for (let index = 0; index < 18; index += 1) {
      const piece = this.add.rectangle(
        Phaser.Math.Between(250, 1030),
        Phaser.Math.Between(70, 180),
        Phaser.Math.Between(7, 12),
        Phaser.Math.Between(12, 20),
        Phaser.Utils.Array.GetRandom(colors),
      ).setDepth(12).setAngle(Phaser.Math.Between(-30, 30));
      this.tweens.add({
        targets: piece,
        y: piece.y + Phaser.Math.Between(260, 430),
        x: piece.x + Phaser.Math.Between(-80, 80),
        angle: piece.angle + Phaser.Math.Between(280, 640),
        alpha: 0,
        duration: Phaser.Math.Between(950, 1450),
        ease: "Quad.easeIn",
        onComplete: () => piece.destroy(),
      });
    }
  }

  private returnHome(): void {
    requestHostHome();
  }
}
