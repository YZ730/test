import { GAME, STORAGE_KEY } from "../config";

export class ScoreSystem {
  private elapsedMs = 0;
  private collectedHoney = 0;
  private highScore: number;

  public constructor() {
    this.highScore = this.readHighScore();
  }

  public update(deltaMs: number): number {
    this.elapsedMs += deltaMs;
    return this.score;
  }

  public get score(): number {
    return this.distanceScore + this.honeyScore;
  }

  public get distanceScore(): number {
    return Math.floor((this.elapsedMs / 1000) * GAME.scorePerSecond);
  }

  public get honeyScore(): number {
    return this.collectedHoney * GAME.honeyScore;
  }

  public get honeyCount(): number {
    return this.collectedHoney;
  }

  public addHoney(): void {
    this.collectedHoney += 1;
  }

  public addDebugDistance(points = 200): void {
    this.elapsedMs += (points / GAME.scorePerSecond) * 1000;
  }

  public get best(): number {
    return Math.max(this.highScore, this.score);
  }

  public commit(): { highScore: number; isNewRecord: boolean } {
    const isNewRecord = this.score > this.highScore;
    if (isNewRecord) {
      this.highScore = this.score;
      this.saveHighScore();
    }
    return { highScore: this.highScore, isNewRecord };
  }

  private readHighScore(): number {
    try {
      const value = Number(window.localStorage.getItem(STORAGE_KEY));
      return Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
    } catch {
      return 0;
    }
  }

  private saveHighScore(): void {
    try {
      window.localStorage.setItem(STORAGE_KEY, String(this.highScore));
    } catch {
      // Privacy mode or embedded browsers may block storage; the current run still works.
    }
  }
}
