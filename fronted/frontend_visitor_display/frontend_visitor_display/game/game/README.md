# 森林快跑 · 前端接入说明

## 页面与构建

- 对外静态入口：`../game.html`（部署后即站点下的 `game.html`）。
- 游戏源码位于本目录；执行 `npm run build` 后会更新 `dist/`，根入口自动引用 `game/dist/assets/game.js`。
- 本地开发：在本目录执行 `npm run dev`；若从父项目静态服务验收，先执行 `npm run build` 后访问 `http://127.0.0.1:4174/game.html`。

## 外部控制接口

游戏加载完毕后，当前窗口提供 `window.BearRunnerInput`：

```ts
window.BearRunnerReady === true;

// 请求一次跳跃；仅在正在进行且未暂停的对局中生效。
window.BearRunnerInput?.triggerJump();

// 读取当前状态。
const state = window.BearRunnerInput?.getState();
```

`getState()` 返回：

```ts
{
  ready: boolean;
  running: boolean;
  paused: boolean;
  gameOver: boolean;
  playerState: "countdown" | "running" | "jumping" | "falling" | "hit" | "paused" | "gameover";
  lastInputSource: "keyboard" | "pointer" | "websocket" | "debug" | "";
}
```

也可直接派发与体感/识别器一致的事件：

```js
window.dispatchEvent(new CustomEvent("bear-runner-jump"));
```

## 最小接入示例

### 与游戏在同一页面

适用于宿主页面已经加载游戏构建产物的场景。建议先等待就绪标志，再把识别结果映射为一次 `triggerJump()` 调用：

```js
function requestGameJump() {
  if (window.BearRunnerReady) {
    window.BearRunnerInput?.triggerJump();
  }
}

// 示例：体感服务确认用户做出了跳跃动作时调用。
recognizer.on("jump", requestGameJump);
```

### 通过 iframe 嵌入

```html
<iframe id="bear-runner" src="/game.html" title="森林快跑"></iframe>
```

```js
const gameFrame = document.querySelector("#bear-runner");

gameFrame.addEventListener("load", () => {
  const gameWindow = gameFrame.contentWindow;
  if (gameWindow?.BearRunnerReady) {
    gameWindow.BearRunnerInput?.triggerJump();
  }
});
```

若游戏仍在加载，可在 `load` 后短暂轮询 `gameWindow.BearRunnerReady`，就绪后停止轮询。不要通过定时器持续触发跳跃；每次动作识别只应调用一次。

## 接入约束

- 宿主与游戏同窗口时可直接调用上述接口；若使用 `<iframe>`，需由同源父页面通过 `iframe.contentWindow.BearRunnerInput` 调用。跨域 iframe 不能直接读取此接口，需由宿主自行增加 `postMessage` 转发层。
- 游戏原生支持空格、上箭头、`W`、鼠标/触摸点击跳跃；外部接入不应重复绑定这些按键。
- `?debug=1` 可开启调试快捷键与状态信息，仅用于验收，不应暴露给正式用户。
