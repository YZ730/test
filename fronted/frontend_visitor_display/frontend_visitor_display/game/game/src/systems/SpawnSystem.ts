import Phaser from "phaser";
import { Obstacle } from "../entities/Obstacle";

export class SpawnSystem {
  private nextSpawnAt = 0;
  private armDelayMs?: number;
  private stopped = false;

  public constructor(
    private readonly scene: Phaser.Scene,
    private readonly obstacles: Phaser.Physics.Arcade.Group,
  ) {}

  public update(time: number, speed: number, interval: { min: number; max: number }, level: number): void {
    if (this.armDelayMs !== undefined) {
      this.nextSpawnAt = time + this.armDelayMs;
      this.armDelayMs = undefined;
      return;
    }
    if (this.stopped || time < this.nextSpawnAt) return;
    this.spawn(speed, level);
    // One obstacle per safe interval: never emit a close-together combination.
    this.nextSpawnAt = time + Phaser.Math.Between(interval.min, interval.max);
  }

  public forceSpawn(speed: number, level: number): void {
    if (!this.stopped) this.spawn(speed, level);
  }

  public arm(delayMs = 1100): void {
    this.armDelayMs = delayMs;
  }

  private spawn(speed: number, level: number): void {
    const textures = ["obstacle-stump", "obstacle-rock"];
    if (level >= 2) textures.push("obstacle-log", "obstacle-crate");
    if (level >= 3) textures.push("obstacle-hive");
    if (level >= 4) textures.push("obstacle-honey-barrel");
    const texture = Phaser.Utils.Array.GetRandom(textures);
    const scale = Phaser.Math.FloatBetween(0.82, 1.08);
    const obstacle = new Obstacle(this.scene, texture, scale);
    this.obstacles.add(obstacle);
    // Groups may apply defaults when adopting an existing child. Reassert the
    // bottom-anchored spawn point so every graphic and physics body sits on the ground.
    obstacle.beginRun(speed);
  }

  public stop(): void {
    this.stopped = true;
  }

  public destroy(): void {
    this.stop();
    // Phaser owns the group and destroys its children during scene shutdown.
    // Clearing here races the physics shutdown order and can touch a disposed group.
  }
}
