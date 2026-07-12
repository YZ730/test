import Phaser from "phaser";
import { GAME } from "../config";
import { requestHostHome } from "../bridge/hostBridge";

export class MenuScene extends Phaser.Scene {
  private starting = false;
  private readonly hostResumeHandler = () => this.resumeFromHost();

  public constructor() {
    super("MenuScene");
  }

  public create(): void {
    this.starting = false;
    const root = document.getElementById("game-root");
    if (root) root.dataset.scene = "menu";
    window.__BearRunnerState = {
      ready: true,
      running: false,
      paused: Boolean(window.__BearRunnerPausedByHost),
      gameOver: false,
      playerState: "countdown",
      lastInputSource: "",
    };
    this.drawBackdrop();
    const best = this.readBestScore();

    if (this.textures.exists("game-title")) {
      this.add.image(GAME.width / 2, 154, "game-title").setDisplaySize(560, 142).setDepth(4);
    } else {
      this.add.text(GAME.width / 2, 188, "森林快跑", {
        fontFamily: "Microsoft YaHei, sans-serif",
        fontSize: "72px",
        fontStyle: "bold",
        color: "#fff8d2",
        stroke: "#245436",
        strokeThickness: 12,
      }).setOrigin(0.5);
    }

    const panelMode = this.textures.exists("ui-panel-menu");
    const panelCenterX = panelMode ? 818 : GAME.width / 2;
    this.add.text(panelCenterX, 284, "空格 / 点击 / 真人跳跃", {
      fontFamily: "Microsoft YaHei, sans-serif",
      fontSize: "30px",
      fontStyle: "bold",
      color: panelMode ? "#5b3415" : "#fffdf2",
      stroke: panelMode ? "#fff4cf" : "#245436",
      strokeThickness: panelMode ? 2 : 6,
    }).setOrigin(0.5).setDepth(5);

    this.makeButton(panelCenterX, 402, "开始游戏", () => {
      if (this.starting) return;
      this.starting = true;
      this.scene.start("RunnerScene");
    }, 304, 72, "ui-button-primary", 0xf3b93f);

    this.makeButton(panelCenterX, 496, "返回首页", () => this.returnHome(), 266, 68, "ui-button-secondary", 0x2c8665);
    this.add.text(panelCenterX, 548, `最高分 ${best}`, {
      fontFamily: "Microsoft YaHei, sans-serif",
      fontSize: "22px",
      fontStyle: "bold",
      color: panelMode ? "#785022" : "#fff8d2",
      stroke: panelMode ? "#fff4cf" : "#245436",
      strokeThickness: panelMode ? 2 : 4,
    }).setOrigin(0.5).setDepth(6);
    this.events.on("bear-runner-resume", this.hostResumeHandler);
    this.events.once(Phaser.Scenes.Events.SHUTDOWN, () => {
      this.events.off("bear-runner-resume", this.hostResumeHandler);
    });
    this.bindKeyboardStart();
  }

  private readBestScore(): number {
    try {
      const value = Number(window.localStorage.getItem("bear-forest-runner-high-score"));
      return Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
    } catch {
      return 0;
    }
  }

  private drawBackdrop(): void {
    if (this.textures.exists("menu-background")) {
      this.add.image(640, 360, "menu-background").setDisplaySize(GAME.width, GAME.height);
      this.add.rectangle(640, 360, GAME.width, GAME.height, 0x173a38, 0.1);
      if (this.textures.exists("ui-panel-menu")) {
        this.add.image(822, 430, "ui-panel-menu").setDisplaySize(640, 398).setDepth(2);
      }
      if (this.textures.exists("player-bear-formal")) {
        this.add.image(252, 504, "player-bear-formal").setDisplaySize(270, 265).setDepth(3).setAngle(-4);
      }
      return;
    }

    this.add.rectangle(640, 360, GAME.width, GAME.height, 0x70cbed);
    this.add.image(640, 415, "forest-far").setAlpha(0.92);
    this.add.image(640, 408, "forest-near");
    this.add.tileSprite(640, GAME.groundY + GAME.groundHeight / 2, GAME.width, GAME.groundHeight, "ground");
    this.add.circle(1080, 110, 55, 0xffd860, 0.9);
  }

  private makeButton(
    x: number,
    y: number,
    label: string,
    onClick: () => void,
    width: number,
    height: number,
    textureKey: string,
    fallbackColor: number,
  ): void {
    if (this.textures.exists(textureKey)) {
      const image = this.add.image(0, 0, textureKey).setDisplaySize(width, height);
      const text = this.add.text(0, 1, label, {
        fontFamily: "Microsoft YaHei, sans-serif",
        fontSize: "28px",
        fontStyle: "bold",
        color: textureKey === "ui-button-secondary" ? "#fffbe8" : "#5f2f05",
      }).setOrigin(0.5);
      const button = this.add.container(x, y, [image, text]).setSize(width, height).setDepth(6);
      const hit = this.add.zone(x, y, width, height).setDepth(7).setInteractive({ useHandCursor: true });
      // Trigger on press rather than waiting for release. This is reliable for
      // fresh clicks, touch screens, and automated smoke tests alike.
      hit.on("pointerdown", onClick);
      hit.on("pointerover", () => button.setScale(1.03));
      hit.on("pointerout", () => button.setScale(1));
      return;
    }

    const button = this.add.rectangle(x, y, width, height, fallbackColor, 1).setStrokeStyle(4, 0xffffff, 0.32).setInteractive({ useHandCursor: true });
    const text = this.add.text(x, y, label, {
      fontFamily: "Microsoft YaHei, sans-serif",
      fontSize: "28px",
      fontStyle: "bold",
      color: "#17352c",
    }).setOrigin(0.5).setInteractive({ useHandCursor: true });
    button.on("pointerup", onClick);
    text.on("pointerup", onClick);
    [button, text].forEach((item) => {
      item.on("pointerover", () => button.setScale(1.04));
      item.on("pointerout", () => button.setScale(1));
    });
  }

  private returnHome(): void {
    requestHostHome();
  }

  private resumeFromHost(): void {
    window.__BearRunnerPausedByHost = false;
    if (window.__BearRunnerState) {
      window.__BearRunnerState.paused = false;
    }
    this.scale.refresh();
  }

  private bindKeyboardStart(): void {
    const start = (): void => {
      if (this.starting) return;
      this.starting = true;
      this.scene.start("RunnerScene");
    };
    this.input.keyboard?.on("keydown-SPACE", start);
    this.input.keyboard?.on("keydown-ENTER", start);
    this.input.keyboard?.on("keydown-UP", start);
    this.input.keyboard?.on("keydown-W", start);
    this.events.once(Phaser.Scenes.Events.SHUTDOWN, () => {
      this.input.keyboard?.off("keydown-SPACE", start);
      this.input.keyboard?.off("keydown-ENTER", start);
      this.input.keyboard?.off("keydown-UP", start);
      this.input.keyboard?.off("keydown-W", start);
    });
  }
}
