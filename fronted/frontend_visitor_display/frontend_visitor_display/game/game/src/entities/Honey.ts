import Phaser from "phaser";
import { GAME } from "../config";

export class Honey extends Phaser.Physics.Arcade.Sprite {
  public constructor(scene: Phaser.Scene, y: number) {
    super(scene, GAME.width + 110, y, "collect-coin");
    scene.add.existing(this);
    scene.physics.add.existing(this);
    this.setDisplaySize(60, 60).setDepth(6);
    // Phaser sizes Arcade bodies in source-image pixels.  The old fixed
    // 22px circle therefore shrank to a tiny hit area after the coin image
    // was displayed at 48px.  Use the actual texture dimensions so the
    // pickup zone remains generous when the artwork changes.
    const source = scene.textures.get("collect-coin").getSourceImage() as unknown as { width: number; height: number };
    const diameter = Math.min(source.width, source.height) * 0.96;
    this.arcadeBody.setAllowGravity(false).setCircle(
      diameter / 2,
      (source.width - diameter) / 2,
      (source.height - diameter) / 2,
    );
    scene.tweens.add({ targets: this, y: y - 6, duration: 520, yoyo: true, repeat: -1, ease: "Sine.easeInOut" });
  }

  public beginRun(speed: number): void {
    this.setVelocityX(-speed);
  }

  public collect(): void {
    this.arcadeBody.enable = false;
    this.setVelocity(0, 0);
    this.scene.tweens.add({
      targets: this,
      scale: 1.5,
      alpha: 0,
      duration: 180,
      onComplete: () => this.destroy(),
    });
  }

  public update(): void {
    if (this.x < -80) this.destroy();
  }

  private get arcadeBody(): Phaser.Physics.Arcade.Body {
    return this.body as Phaser.Physics.Arcade.Body;
  }
}
