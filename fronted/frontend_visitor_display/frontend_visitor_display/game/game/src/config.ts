export const GAME = {
  width: 1280,
  height: 720,
  gravity: 1800,
  jumpVelocity: -850,
  playerX: 256,
  // The source ground art has a transparent top margin. This is the visible
  // grass line, shared by physics, obstacles and the player.
  groundY: 658,
  groundHeight: 92,
  initialObstacleSpeed: 360,
  maxObstacleSpeed: 760,
  initialSpawnMinMs: 1400,
  initialSpawnMaxMs: 2200,
  minSpawnIntervalMs: 900,
  scorePerSecond: 10,
  honeyScore: 30,
  speedPerDifficulty: 55,
  spawnIntervalReductionMs: 95,
} as const;

export const STORAGE_KEY = "bear-forest-runner-high-score";
