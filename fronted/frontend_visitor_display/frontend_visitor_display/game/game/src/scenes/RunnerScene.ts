import Phaser from "phaser";
import { GAME } from "../config";
import { Honey } from "../entities/Honey";
import { Player } from "../entities/Player";
import { CollectibleSystem } from "../systems/CollectibleSystem";
import { DifficultySystem } from "../systems/DifficultySystem";
import { InputController } from "../systems/InputController";
import { ScoreSystem } from "../systems/ScoreSystem";
import { SpawnSystem } from "../systems/SpawnSystem";
import { requestHostHome } from "../bridge/hostBridge";
import type { BearRunnerState, GameOverData, JumpSource, PlayerState } from "../types/game";

export class RunnerScene extends Phaser.Scene {
  private player!: Player;
  private obstacles!: Phaser.Physics.Arcade.Group;
  private honey!: Phaser.Physics.Arcade.Group;
  private spawnSystem!: SpawnSystem;
  private collectibleSystem!: CollectibleSystem;
  private inputController!: InputController;
  private scoreSystem!: ScoreSystem;
  private difficultySystem = new DifficultySystem();
  private ground!: Phaser.GameObjects.Image;
  private farForest!: Phaser.GameObjects.Image;
  private nearForest!: Phaser.GameObjects.Image;
  private frontForest?: Phaser.GameObjects.Image;
  private scrollingLayers: Array<{ images: Phaser.GameObjects.Image[]; speedFactor: number }> = [];
  private scoreText!: Phaser.GameObjects.Text;
  private bestText!: Phaser.GameObjects.Text;
  private speedText!: Phaser.GameObjects.Text;
  private honeyText!: Phaser.GameObjects.Text;
  private levelText!: Phaser.GameObjects.Text;
  private statusText!: Phaser.GameObjects.Text;
  private muteButton?: Phaser.GameObjects.Text;
  private bgm?: Phaser.Sound.BaseSound;
  private debugText?: Phaser.GameObjects.Text;
  private countdownText?: Phaser.GameObjects.Text;
  private pausePanel?: Phaser.GameObjects.Container;
  private running = false;
  private paused = false;
  private gameOver = false;
  private hostPaused = false;
  private countdown = 3;
  private muted = false;
  private lastDifficultyLevel = 1;
  private diagnosticsAt = 0;
  private readonly isDebug = new URLSearchParams(window.location.search).get("debug") === "1";
  private readonly visibilityHandler = () => {
    if (document.hidden || !document.hasFocus()) this.pauseGame();
  };
  private readonly keyHandler = (event: KeyboardEvent) => this.handleUtilityKey(event);
  private readonly hostPauseHandler = () => this.pauseFromHost();
  private readonly hostResumeHandler = () => this.resumeFromHost();
  private readonly hostResetHandler = () => this.scene.start("MenuScene");

  public constructor() {
    super("RunnerScene");
  }

  public create(): void {
    const root = document.getElementById("game-root");
    if (root) root.dataset.scene = "runner";
    this.running = false;
    this.paused = false;
    this.gameOver = false;
    this.hostPaused = Boolean(window.__BearRunnerPausedByHost);
    this.countdown = 3;
    this.muted = this.readMuted();
    this.sound.mute = this.muted;
    this.difficultySystem = new DifficultySystem();
    this.drawWorld();
    this.player = new Player(this);
    if (root) root.dataset.playerTexture = this.player.texture.key;
    this.createGround();
    this.obstacles = this.physics.add.group({ runChildUpdate: true, allowGravity: false, immovable: true });
    this.honey = this.physics.add.group({ runChildUpdate: true, allowGravity: false, immovable: true });
    this.spawnSystem = new SpawnSystem(this, this.obstacles);
    this.collectibleSystem = new CollectibleSystem(this, this.honey, this.obstacles);
    this.scoreSystem = new ScoreSystem();
    this.inputController = new InputController(this);
    this.inputController.setActive(false);
    this.inputController.on("jump", (source: JumpSource) => this.onJump(source));
    this.inputController.setStateProvider(() => this.getRunnerState());
    window.__BearRunnerState = this.getRunnerState();
    this.physics.add.overlap(this.player, this.obstacles, () => this.finishGame());
    this.physics.add.overlap(this.player, this.honey, (_player, item) => this.collectHoney(item as Honey));
    this.createHud();
    this.createPauseOverlay();
    this.startBackgroundMusic();
    document.addEventListener("visibilitychange", this.visibilityHandler);
    window.addEventListener("blur", this.visibilityHandler);
    window.addEventListener("keydown", this.keyHandler);
    this.events.on("bear-runner-pause", this.hostPauseHandler);
    this.events.on("bear-runner-resume", this.hostResumeHandler);
    this.events.on("bear-runner-reset", this.hostResetHandler);
    this.startCountdown();
    this.events.once(Phaser.Scenes.Events.SHUTDOWN, this.cleanup, this);
  }

  public update(time: number, delta: number): void {
    if (!this.running || this.paused || this.hostPaused) return;
    const score = this.scoreSystem.update(delta);
    const level = this.difficultySystem.getLevel(score);
    const speed = this.difficultySystem.getSpeed(score);
    const interval = this.difficultySystem.getSpawnInterval(score);
    this.obstacles.getChildren().forEach((child) => (child as Phaser.Physics.Arcade.Sprite).setVelocityX(-speed));
    this.honey.getChildren().forEach((child) => (child as Phaser.Physics.Arcade.Sprite).setVelocityX(-speed));
    this.spawnSystem.update(time, speed, interval, level);
    this.collectibleSystem.update(time, speed);
    this.scrollLandscape(speed, delta);
    this.player.updateRunningAnimation(time);
    this.updateHud(score, speed, level);
    window.__BearRunnerState = this.getRunnerState();
    if (level > this.lastDifficultyLevel) {
      this.lastDifficultyLevel = level;
      this.showStatus(`难度提升 · Lv.${level}`);
    }
    if (time >= this.diagnosticsAt) {
      this.diagnosticsAt = time + 250;
      this.updateDiagnostics(speed, level);
    }
  }

  private drawWorld(): void {
    this.scrollingLayers = [];
    if (this.textures.exists("forest-sky")) {
      this.add.image(640, 360, "forest-sky").setDisplaySize(GAME.width, GAME.height);
      if (this.textures.exists("forest-mountain")) {
        this.addScrollingLayer("forest-mountain", 290, 310, 0.5, 0.025, 0.95);
      }
      // Each strip is a pair of full-width images.  Moving and wrapping the
      // pair restores parallax without exposing a blue gap at either edge.
      this.farForest = this.addScrollingLayer("forest-far", GAME.groundY - 94, 188, 1, 0.07, 0.88);
      this.nearForest = this.addScrollingLayer("forest-near", GAME.groundY - 193, 386, 2, 0.14);
      if (this.textures.exists("forest-front")) {
        this.frontForest = this.addScrollingLayer("forest-front", GAME.groundY - 111, 222, 2.5, 0.22);
      }
      // Ground art is intentionally kept 42px below the gameplay surface so
      // its opaque grass line exactly meets the physics floor.
      this.ground = this.addScrollingLayer("ground", GAME.groundY + 42, 150, 3, 0.32);
      return;
    }
    this.add.rectangle(640, 360, GAME.width, GAME.height, 0x70cbed);
    this.farForest = this.addScrollingLayer("forest-far", 405, 530, 1, 0.07, 0.92);
    this.nearForest = this.addScrollingLayer("forest-near", 410, 500, 2, 0.14);
    this.ground = this.addScrollingLayer("ground", GAME.groundY + GAME.groundHeight / 2, GAME.groundHeight, 3, 0.32);
  }

  private addScrollingLayer(
    texture: string,
    y: number,
    height: number,
    depth: number,
    speedFactor: number,
    alpha = 1,
  ): Phaser.GameObjects.Image {
    const makeImage = (x: number) => this.add.image(x, y, texture)
      .setDisplaySize(GAME.width, height)
      .setDepth(depth)
      .setAlpha(alpha);
    const first = makeImage(GAME.width / 2);
    const second = makeImage(GAME.width * 1.5);
    this.scrollingLayers.push({ images: [first, second], speedFactor });
    return first;
  }

  private scrollLandscape(speed: number, delta: number): void {
    const width = GAME.width;
    for (const layer of this.scrollingLayers) {
      const offset = speed * layer.speedFactor * (delta / 1000);
      for (const image of layer.images) {
        image.x -= offset;
        if (image.x <= -width / 2) image.x += width * 2;
      }
    }
  }

  private createGround(): void {
    const body = this.add.rectangle(640, GAME.groundY + GAME.groundHeight / 2, GAME.width, GAME.groundHeight, 0x000000, 0).setVisible(false);
    this.physics.add.existing(body, true);
    this.physics.add.collider(this.player as unknown as Phaser.Types.Physics.Arcade.GameObjectWithBody, body as unknown as Phaser.Types.Physics.Arcade.GameObjectWithBody);
  }

  private createHud(): void {
    if (this.textures.exists("ui-score-panel")) {
      this.add.image(205, 72, "ui-score-panel").setDisplaySize(292, 80).setDepth(9);
      this.scoreText = this.add.text(206, 49, "当前分数 0", this.hudTextStyle(24)).setOrigin(0.5).setDepth(10);
      this.bestText = this.add.text(206, 84, `最高分 ${this.scoreSystem.best}`, this.hudTextStyle(19)).setOrigin(0.5).setDepth(10);
    } else {
      this.scoreText = this.add.text(42, 34, "当前分数 0", this.fallbackHudStyle()).setDepth(10);
      this.bestText = this.add.text(42, 74, `最高分 ${this.scoreSystem.best}`, this.fallbackHudStyle()).setDepth(10);
    }
    if (this.textures.exists("ui-speed-panel")) {
      this.add.image(1060, 66, "ui-speed-panel").setDisplaySize(272, 68).setDepth(9);
      this.speedText = this.add.text(1060, 66, "速度 360 px/s", this.hudTextStyle(21)).setOrigin(0.5).setDepth(10);
    } else {
      this.speedText = this.add.text(960, 34, "速度 360 px/s", this.fallbackHudStyle()).setDepth(10);
    }
    this.honeyText = this.add.text(28, 133, "蜂蜜 × 0", this.fallbackHudStyle(22)).setDepth(10);
    this.levelText = this.add.text(28, 166, "难度 Lv.1", this.fallbackHudStyle(19)).setDepth(10);
    this.statusText = this.add.text(640, 104, "", this.hudTextStyle(30)).setOrigin(0.5).setDepth(11).setAlpha(0);
    this.makeSmallButton(1150, 684, "暂停", () => this.togglePause());
    this.muteButton = this.makeSmallButton(1232, 684, this.muted ? "静音" : "声音", () => this.toggleMuted());
    if (this.isDebug) {
      this.debugText = this.add.text(18, 204, "", { fontFamily: "monospace", fontSize: "15px", color: "#ffffff", stroke: "#12352b", strokeThickness: 3 }).setDepth(20);
    }
  }

  private createPauseOverlay(): void {
    const shade = this.add.rectangle(640, 360, GAME.width, GAME.height, 0x0b2025, 0.72);
    const card = this.add.rectangle(640, 360, 500, 310, 0x143c38, 0.96).setStrokeStyle(4, 0xf6c452, 0.9);
    const title = this.add.text(640, 270, "游戏暂停", { fontFamily: "Microsoft YaHei, sans-serif", fontSize: "52px", fontStyle: "bold", color: "#fff4cb" }).setOrigin(0.5);
    const resume = this.makeOverlayButton(640, 350, "继续游戏", () => this.resumeGame());
    const restart = this.makeOverlayButton(640, 420, "重新开始", () => this.scene.restart());
    const home = this.makeOverlayButton(640, 490, "返回首页", () => this.returnHome());
    this.pausePanel = this.add.container(0, 0, [shade, card, title, resume, restart, home]).setDepth(50).setVisible(false);
  }

  private makeSmallButton(x: number, y: number, label: string, action: () => void): Phaser.GameObjects.Text {
    const text = this.add.text(x, y, label, { fontFamily: "Microsoft YaHei, sans-serif", fontSize: "18px", fontStyle: "bold", color: "#fff9db", backgroundColor: "#255b4a", padding: { x: 12, y: 7 } }).setOrigin(0.5).setDepth(12).setInteractive({ useHandCursor: true });
    text.on("pointerdown", action);
    return text;
  }

  private makeOverlayButton(x: number, y: number, label: string, action: () => void): Phaser.GameObjects.Container {
    const box = this.add.rectangle(0, 0, 240, 48, 0xe8a62a, 1).setStrokeStyle(2, 0xfff2bd, 0.7);
    const text = this.add.text(0, 0, label, { fontFamily: "Microsoft YaHei, sans-serif", fontSize: "24px", fontStyle: "bold", color: "#593110" }).setOrigin(0.5);
    const hit = this.add.zone(0, 0, 240, 48).setInteractive({ useHandCursor: true });
    const button = this.add.container(x, y, [box, text, hit]).setSize(240, 48);
    hit.on("pointerdown", action);
    hit.on("pointerover", () => button.setScale(1.03));
    hit.on("pointerout", () => button.setScale(1));
    return button;
  }

  private startCountdown(): void {
    this.countdownText = this.add.text(640, 326, "3", { fontFamily: "Microsoft YaHei, sans-serif", fontSize: "128px", fontStyle: "bold", color: "#fff5cf", stroke: "#5d3a18", strokeThickness: 12 }).setOrigin(0.5).setDepth(30);
    const tick = () => {
      if (!this.countdownText) return;
      if (this.hostPaused) {
        this.time.delayedCall(200, tick);
        return;
      }
      if (this.countdown > 0) {
        this.countdownText.setText(String(this.countdown)).setScale(1.25).setAlpha(1);
        this.tweens.add({ targets: this.countdownText, scale: 1, duration: 430, ease: "Back.easeOut" });
        this.countdown -= 1;
        this.time.delayedCall(800, tick);
      } else {
        this.countdownText.setText("开始！").setFontSize(86);
        this.tweens.add({ targets: this.countdownText, alpha: 0, y: 286, duration: 520, onComplete: () => this.countdownText?.destroy() });
        this.running = true;
        this.inputController.setActive(!this.hostPaused);
        this.spawnSystem.arm();
        this.collectibleSystem.arm();
        this.showStatus("收集蜂蜜，躲开障碍！");
      }
    };
    tick();
  }

  private onJump(source: JumpSource): void {
    window.__BearRunnerState = Object.assign({}, this.getRunnerState(), { lastInputSource: source });
    if (!this.running || this.paused || this.hostPaused || this.gameOver) return;
    if (this.player.tryJump()) {
      this.updateDiagnostics(this.difficultySystem.getSpeed(this.scoreSystem.score), this.difficultySystem.getLevel(this.scoreSystem.score));
      this.showStatus(source === "websocket" ? "体感跳跃！" : "");
    }
  }

  private collectHoney(item: Honey): void {
    if (!this.running || this.paused || !item.active) return;
    item.collect();
    this.scoreSystem.addHoney();
    this.showStatus(`蜂蜜 +${GAME.honeyScore}`);
  }

  private finishGame(): void {
    if (!this.running || this.gameOver) return;
    this.running = false;
    this.gameOver = true;
    window.__BearRunnerState = this.getRunnerState();
    this.inputController.setActive(false);
    this.spawnSystem.stop();
    this.collectibleSystem.stop();
    this.physics.pause();
    this.player.setTint(0xff9f79).setAngle(-12);
    this.cameras.main.shake(260, 0.008);
    const result = this.scoreSystem.commit();
    const data: GameOverData = {
      score: this.scoreSystem.score,
      highScore: result.highScore,
      distanceScore: this.scoreSystem.distanceScore,
      honeyCount: this.scoreSystem.honeyCount,
      isNewRecord: result.isNewRecord,
    };
    this.time.delayedCall(560, () => this.scene.start("GameOverScene", data));
  }

  private togglePause(): void {
    if (this.paused) this.resumeGame(); else this.pauseGame();
  }

  private pauseGame(): void {
    if (!this.running || this.paused || this.gameOver) return;
    this.paused = true;
    window.__BearRunnerState = this.getRunnerState();
    const root = document.getElementById("game-root");
    if (root) root.dataset.paused = "true";
    this.inputController.setActive(false);
    this.physics.pause();
    this.pausePanel?.setVisible(true);
    this.bgm?.pause();
  }

  private resumeGame(): void {
    if (!this.paused || this.hostPaused || this.gameOver) return;
    this.paused = false;
    window.__BearRunnerState = this.getRunnerState();
    const root = document.getElementById("game-root");
    if (root) root.dataset.paused = "false";
    this.inputController.setActive(true);
    this.physics.resume();
    this.pausePanel?.setVisible(false);
    this.resumeBackgroundMusic();
  }

  private pauseFromHost(): void {
    if (this.gameOver) return;
    this.hostPaused = true;
    window.__BearRunnerPausedByHost = true;
    window.__BearRunnerState = this.getRunnerState();
    const root = document.getElementById("game-root");
    if (root) root.dataset.paused = "true";
    this.inputController?.setActive(false);
    if (this.running) {
      this.physics.pause();
    }
    this.bgm?.pause();
  }

  private resumeFromHost(): void {
    if (this.gameOver) return;
    this.hostPaused = false;
    window.__BearRunnerPausedByHost = false;
    window.__BearRunnerState = this.getRunnerState();
    const root = document.getElementById("game-root");
    if (root) root.dataset.paused = String(this.paused);
    this.scale.refresh();
    if (!this.paused) this.resumeBackgroundMusic();
    if (!this.paused) {
      this.inputController?.setActive(true);
    }
    if (this.running && !this.paused) {
      this.physics.resume();
    }
  }

  private toggleMuted(): void {
    this.muted = !this.muted;
    this.muteButton?.setText(this.muted ? "静音" : "声音");
    this.sound.mute = this.muted;
    try {
      window.localStorage.setItem("bear-forest-runner-muted", this.muted ? "1" : "0");
    } catch {
      // Silent operation remains safe when embedded browsers block storage.
    }
    this.showStatus(this.muted ? "声音已静音" : "声音已开启");
  }

  private startBackgroundMusic(): void {
    if (!this.cache.audio.exists("runner-bgm")) {
      return;
    }
    this.bgm = this.sound.add("runner-bgm", { loop: true, volume: 0.38 });
    if (!this.hostPaused) {
      this.bgm.play();
    }
  }

  private resumeBackgroundMusic(): void {
    if (!this.bgm || this.gameOver || this.hostPaused) {
      return;
    }
    if (this.bgm.isPaused) {
      this.bgm.resume();
      return;
    }
    if (!this.bgm.isPlaying) {
      this.bgm.play();
    }
  }

  private readMuted(): boolean {
    try {
      return window.localStorage.getItem("bear-forest-runner-muted") === "1";
    } catch {
      return false;
    }
  }

  private showStatus(message: string): void {
    if (!message) return;
    this.statusText.setText(message).setAlpha(1).setScale(0.9);
    this.tweens.killTweensOf(this.statusText);
    this.tweens.add({ targets: this.statusText, alpha: 0, scale: 1.05, duration: 1100, delay: 350, ease: "Sine.easeOut" });
  }

  private updateHud(score: number, speed: number, level: number): void {
    this.scoreText.setText(`当前分数 ${score}`);
    this.bestText.setText(`最高分 ${this.scoreSystem.best}`);
    this.speedText.setText(`速度 ${Math.round(speed)} px/s`);
    this.honeyText.setText(`蜂蜜 × ${this.scoreSystem.honeyCount}`);
    this.levelText.setText(`难度 Lv.${level}`);
  }

  private updateDiagnostics(speed: number, level: number): void {
    const root = document.getElementById("game-root");
    if (root) {
      root.dataset.score = String(this.scoreSystem.score);
      root.dataset.obstacles = String(this.obstacles.countActive(true));
      root.dataset.honey = String(this.honey.countActive(true));
      root.dataset.level = String(level);
      root.dataset.paused = String(this.paused);
      root.dataset.playerTexture = this.player.texture.key;
      root.dataset.lastInput = this.inputController.lastSource;
    }
    this.debugText?.setText(`DEBUG  scene=RunnerScene fps=${Math.round(this.game.loop.actualFps)}\nstate=${this.getPlayerState()} score=${this.scoreSystem.score} honey=${this.scoreSystem.honeyCount}\nspeed=${Math.round(speed)} level=${level} obstacles=${this.obstacles.countActive(true)}\npickups=${this.honey.countActive(true)} input=${this.inputController.lastSource || "-"}\nassetFailures=${window.__BearRunnerAssetFailures ?? 0}`);
  }

  private handleUtilityKey(event: KeyboardEvent): void {
    if (["KeyP", "Escape"].includes(event.code)) {
      event.preventDefault();
      this.togglePause();
      return;
    }
    if (!this.isDebug) return;
    if (event.code === "KeyJ") this.inputController.requestJump("debug");
    if (event.code === "KeyO") this.spawnSystem.forceSpawn(this.difficultySystem.getSpeed(this.scoreSystem.score), this.difficultySystem.getLevel(this.scoreSystem.score));
    if (event.code === "KeyH") this.collectibleSystem.forceSpawn(this.difficultySystem.getSpeed(this.scoreSystem.score));
    if (event.code === "KeyK") this.finishGame();
    if (event.code === "KeyR") this.scene.restart();
    if (event.code === "KeyL") {
      this.scoreSystem.addDebugDistance(200);
      this.showStatus(`调试：难度 Lv.${this.difficultySystem.getLevel(this.scoreSystem.score)}`);
    }
  }

  private getRunnerState(): BearRunnerState {
    return {
      ready: true,
      running: this.running,
      paused: this.paused || this.hostPaused,
      gameOver: this.gameOver,
      playerState: this.getPlayerState(),
      lastInputSource: this.inputController.lastSource,
    };
  }

  private getPlayerState(): PlayerState {
    if (this.gameOver) return "hit";
    if (this.paused || this.hostPaused) return "paused";
    if (!this.running) return "countdown";
    const body = this.player.body as Phaser.Physics.Arcade.Body;
    if (!body.blocked.down && !body.touching.down) return body.velocity.y < 0 ? "jumping" : "falling";
    return "running";
  }

  private hudTextStyle(fontSize: number): Phaser.Types.GameObjects.Text.TextStyle {
    return { fontFamily: "Microsoft YaHei, sans-serif", fontSize: `${fontSize}px`, fontStyle: "bold", color: "#6a3c12", stroke: "#fff8dd", strokeThickness: 3 };
  }

  private fallbackHudStyle(fontSize = 28): Phaser.Types.GameObjects.Text.TextStyle {
    return { fontFamily: "Microsoft YaHei, sans-serif", fontSize: `${fontSize}px`, fontStyle: "bold", color: "#ffffff", stroke: "#173f43", strokeThickness: 6 };
  }

  private returnHome(): void {
    requestHostHome();
  }

  private cleanup(): void {
    this.running = false;
    this.inputController?.destroy();
    this.bgm?.destroy();
    this.bgm = undefined;
    this.spawnSystem?.destroy();
    this.collectibleSystem?.destroy();
    document.removeEventListener("visibilitychange", this.visibilityHandler);
    window.removeEventListener("blur", this.visibilityHandler);
    window.removeEventListener("keydown", this.keyHandler);
    this.events.off("bear-runner-pause", this.hostPauseHandler);
    this.events.off("bear-runner-resume", this.hostResumeHandler);
    this.events.off("bear-runner-reset", this.hostResetHandler);
  }
}
