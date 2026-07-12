import { GAME } from "../config";

export class DifficultySystem {
  public getLevel(score: number): number {
    if (score >= 900) return 4;
    if (score >= 500) return 3;
    if (score >= 200) return 2;
    return 1;
  }

  public getSpeed(score: number): number {
    return Math.min(GAME.maxObstacleSpeed, GAME.initialObstacleSpeed + (this.getLevel(score) - 1) * GAME.speedPerDifficulty);
  }

  public getSpawnInterval(score: number): { min: number; max: number } {
    const reduction = (this.getLevel(score) - 1) * GAME.spawnIntervalReductionMs;
    const min = Math.max(GAME.minSpawnIntervalMs, GAME.initialSpawnMinMs - reduction);
    const max = Math.max(min + 220, GAME.initialSpawnMaxMs - reduction);
    return { min, max };
  }
}
