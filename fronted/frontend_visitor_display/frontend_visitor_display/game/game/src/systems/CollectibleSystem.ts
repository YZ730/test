import Phaser from "phaser";
import { Honey } from "../entities/Honey";

export class CollectibleSystem {
  private nextSpawnAt = 0;
  private armDelayMs?: number;
  private stopped = false;

  public constructor(
    private readonly scene: Phaser.Scene,
    private readonly honey: Phaser.Physics.Arcade.Group,
    private readonly obstacles: Phaser.Physics.Arcade.Group,
  ) {}

  public update(time: number, speed: number): void {
    if (this.armDelayMs !== undefined) {
      this.nextSpawnAt = time + this.armDelayMs;
      this.armDelayMs = undefined;
      return;
    }
    if (this.stopped || time < this.nextSpawnAt) return;
    // Coins travel with an existing obstacle and stay just above its visual top,
    // turning each pickup into a clear jump target rather than a floating item.
    const carrier = this.obstacles.getChildren()
      .map((child) => child as Phaser.GameObjects.Sprite)
      .find((obstacle) => obstacle.active && obstacle.x > this.scene.scale.width * 0.56 && obstacle.x < this.scene.scale.width + 80);
    if (!carrier) {
      this.nextSpawnAt = time + 500;
      return;
    }
    this.spawn(speed, carrier);
    this.nextSpawnAt = time + Phaser.Math.Between(2600, 4200);
  }

  public forceSpawn(speed: number): void {
    if (this.stopped) return;
    const carrier = this.obstacles.getChildren().find((child) => child.active) as Phaser.GameObjects.Sprite | undefined;
    if (carrier) this.spawn(speed, carrier);
  }

  public arm(delayMs = 1700): void {
    this.armDelayMs = delayMs;
  }

  public stop(): void {
    this.stopped = true;
  }

  public destroy(): void {
    this.stop();
  }

  private spawn(speed: number, carrier: Phaser.GameObjects.Sprite): void {
    // Keep the coin visibly above its obstacle, while the enlarged pickup
    // body lets a normal clearing jump collect it without pixel-perfect aim.
    const y = carrier.y - carrier.displayHeight - 50;
    const item = new Honey(this.scene, y);
    item.setPosition(carrier.x, y);
    this.honey.add(item);
    item.beginRun(speed);
  }
}
