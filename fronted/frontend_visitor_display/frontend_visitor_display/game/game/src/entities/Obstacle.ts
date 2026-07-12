import Phaser from "phaser";
import { GAME } from "../config";

const OBSTACLE_LAYOUT: Record<string, {
  displayWidth: number;
  displayHeight: number;
  bodyWidth: number;
  bodyHeight: number;
  bodyOffsetX: number;
  bodyOffsetY: number;
}> = {
  "obstacle-stump": {
    displayWidth: 138,
    displayHeight: 80,
    bodyWidth: 640,
    bodyHeight: 420,
    bodyOffsetX: 205,
    bodyOffsetY: 165,
  },
  "obstacle-rock": {
    displayWidth: 140,
    displayHeight: 60,
    bodyWidth: 760,
    bodyHeight: 250,
    bodyOffsetX: 120,
    bodyOffsetY: 130,
  },
  "obstacle-crate": {
    displayWidth: 98,
    displayHeight: 86,
    bodyWidth: 690,
    bodyHeight: 640,
    bodyOffsetX: 70,
    bodyOffsetY: 38,
  },
  "obstacle-log": {
    displayWidth: 156,
    displayHeight: 72,
    bodyWidth: 1100,
    bodyHeight: 230,
    bodyOffsetX: 98,
    bodyOffsetY: 144,
  },
  "obstacle-hive": {
    displayWidth: 84,
    displayHeight: 96,
    bodyWidth: 620,
    bodyHeight: 330,
    bodyOffsetX: 67,
    bodyOffsetY: 235,
  },
  "obstacle-honey-barrel": {
    displayWidth: 82,
    displayHeight: 104,
    bodyWidth: 686,
    bodyHeight: 590,
    bodyOffsetX: 60,
    bodyOffsetY: 220,
  },
};

export class Obstacle extends Phaser.Physics.Arcade.Sprite {
  public constructor(scene: Phaser.Scene, texture: string, scale = 1) {
    super(scene, GAME.width + 100, GAME.groundY, texture);
    scene.add.existing(this);
    scene.physics.add.existing(this);
    this.setOrigin(0.5, 1);
    const layout = OBSTACLE_LAYOUT[texture];
    if (layout) {
      this.setDisplaySize(layout.displayWidth * scale, layout.displayHeight * scale);
      this.arcadeBody.setSize(layout.bodyWidth, layout.bodyHeight).setOffset(layout.bodyOffsetX, layout.bodyOffsetY);
    } else {
      this.setScale(scale);
      // Only the solid lower portion is dangerous; transparent corners and
      // decorative tops should not cause an invisible collision.
      this.arcadeBody.setSize(72, 78).setOffset(29, 50);
    }
    this.setDepth(5);
    this.arcadeBody.setAllowGravity(false);
    this.arcadeBody.setImmovable(true);
  }

  public move(speed: number): void {
    this.setVelocityX(-speed);
  }

  public beginRun(speed: number): void {
    this.setPosition(GAME.width + 100, GAME.groundY);
    this.arcadeBody.reset(this.x, this.y);
    this.arcadeBody.setAllowGravity(false);
    this.arcadeBody.setImmovable(true);
    this.move(speed);
  }

  public update(): void {
    if (this.x < -120) this.destroy();
  }

  private get arcadeBody(): Phaser.Physics.Arcade.Body {
    return this.body as Phaser.Physics.Arcade.Body;
  }
}
