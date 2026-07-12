import Phaser from "phaser";
import { GAME } from "../config";

export class Player extends Phaser.Physics.Arcade.Sprite {
  private readonly usesAnimatedSprite: boolean;
  private airFrame: number | null = null;
  private baseScaleX = 1;
  private baseScaleY = 1;

  public constructor(scene: Phaser.Scene) {
    // The eight-frame sprite sheet is the playable character: it matches the
    // running animation configured in BootScene. Keep the formal image as a
    // fallback only if the animation asset cannot be loaded.
    const textureKey = scene.textures.exists("player-run")
      ? "player-run"
      : scene.textures.exists("player-bear-formal")
        ? "player-bear-formal"
        : "player-bear";
    super(scene, GAME.playerX, GAME.groundY - 70, textureKey, 0);
    scene.add.existing(this);
    scene.physics.add.existing(this);
    this.usesAnimatedSprite = textureKey === "player-run";
    if (textureKey === "player-bear-formal") {
      this.setDisplaySize(168, 165);
      this.arcadeBody.setSize(520, 610).setOffset(220, 240);
    } else if (this.usesAnimatedSprite) {
      this.setDisplaySize(112, 112);
      this.arcadeBody.setSize(184, 224).setOffset(126, 154);
      this.play("player-run-cycle");
    } else {
      this.setDisplaySize(110, 128);
      // Keep a small visual margin around the bear so near-misses feel fair.
      this.arcadeBody.setSize(64, 92).setOffset(23, 28);
    }
    this.baseScaleX = this.scaleX;
    this.baseScaleY = this.scaleY;
    this.setDepth(5);
    this.setCollideWorldBounds(true);
  }

  public tryJump(): boolean {
    if (!this.arcadeBody.blocked.down && !this.arcadeBody.touching.down) {
      return false;
    }
    this.setVelocityY(GAME.jumpVelocity);
    this.setAngle(-7);
    this.airFrame = null;
    return true;
  }

  public updateRunningAnimation(time: number): void {
    if (this.usesAnimatedSprite) {
      this.updateFormalSpriteAnimation();
      return;
    }
    if (this.arcadeBody.blocked.down || this.arcadeBody.touching.down) {
      this.setAngle(Math.sin(time / 95) * 1.8);
      this.setScale(this.baseScaleX, this.baseScaleY * (1 + Math.sin(time / 78) * 0.014));
    } else {
      this.setAngle(Phaser.Math.Clamp(this.arcadeBody.velocity.y / 95, -9, 11));
      this.setScale(this.baseScaleX, this.baseScaleY);
    }
  }

  private updateFormalSpriteAnimation(): void {
    const grounded = this.arcadeBody.blocked.down || this.arcadeBody.touching.down;
    if (grounded) {
      this.airFrame = null;
      if (!this.anims.isPlaying || this.anims.currentAnim?.key !== "player-run-cycle") {
        this.play("player-run-cycle", true);
      }
      this.setAngle(Math.sin(this.scene.time.now / 140) * 1.2);
      this.setScale(this.baseScaleX, this.baseScaleY * (1 + Math.sin(this.scene.time.now / 110) * 0.01));
      return;
    }
    const nextFrame = this.arcadeBody.velocity.y < -120 ? 2 : this.arcadeBody.velocity.y > 180 ? 6 : 4;
    if (this.airFrame !== nextFrame) {
      this.anims.stop();
      this.setFrame(nextFrame);
      this.airFrame = nextFrame;
    }
    const velocityTilt = Phaser.Math.Clamp(this.arcadeBody.velocity.y / 115, -10, 12);
    this.setAngle(velocityTilt);
    this.setScale(this.baseScaleX * 1.02, this.baseScaleY * 0.98);
  }

  private get arcadeBody(): Phaser.Physics.Arcade.Body {
    return this.body as Phaser.Physics.Arcade.Body;
  }
}
