# 前端素材目录

这个目录放 PC 展示端现场演示需要的全部视觉素材。演示前先确认下面几类文件存在：

| 素材 | 影响的演示环节 | 缺失后的表现 |
|---|---|---|
| `animations/stay_4x3.mp4` | 首页 `idle` 待机循环 | 待机视频区域变为空白背景 |
| `animations/bear_wave.mp4` | 识别到 `wave` 后的挥手动画 | 前端退回 CSS 绘制的兼容形象 |
| `animations/bear_heart.mp4` | 识别到 `heart` 后的比心动画 | 前端退回 CSS 绘制的兼容形象 |
| `story/scenes/1.png` ~ `4.png` | 表情触发的森林寻宝剧情 | 对应剧情幕为空白，但状态机会继续推进 |
| `ar_overlay.png` | AR 合影边框和角色装饰 | 合影没有花藤框，拍照功能仍可用 |

替换素材时保持 4:3 画面比例；AR 边框必须是透明背景 PNG，并与摄像头视频容器对齐。素材缺失只会造成视觉降级，不会阻断前端程序运行。

```text
assets/
├── animations/       熊大熊二动画素材（mp4）
├── story/scenes/     森林寻宝 4 幕剧本背景图（png）
├── ar/               AR 合影道具素材
└── ar_overlay.png    AR 合影 PNG 框（4:3）
```

## animations/

| 文件 | 用途 | 何时播放 | 备注 |
|---|---|---|---|
| `stay_4x3.mp4` ★ | **待机循环视频** | 主页 idle 默认背景 | 1280×960 精确 4:3，无音轨，~1.4 MB |
| `stay.mp4` | 原始素材 | — | 2866×2160 25Mbps，仅留作源文件，可删 |
| `bear_wave.mp4` | 挥手动画 | 识别到 wave | |
| `bear_heart.mp4` | 比心动画 | 识别到 heart | |

`stay_4x3.mp4` 是从 `stay.mp4` 用 `ffmpeg` 剪裁压缩生成（1280×960 + 1.1Mbps，~22× 缩小）。命令：

```bash
ffmpeg -i stay.mp4 \
    -vf "crop=iw:iw*3/4,scale=1280:960" \
    -c:v libx264 -preset medium -crf 23 \
    -movflags +faststart \
    -an \
    stay_4x3.mp4
```

## story/scenes/

森林寻宝 4 幕剧情背景图，全部 1448×1086（≈ 4:3），用于 `story_mode.js` 切换：

| 文件 | 幕 | 触发表情 | 剧情主题 |
|---|---|---|---|
| `1.png` | 第 1 幕 | surprise（惊喜） | 藏宝图现世 |
| `2.png` | 第 2 幕 | angry（生气） | 迷雾中的误会 |
| `3.png` | 第 3 幕 | surprise（惊喜） | 意外与转折 |
| `4.png` | 第 4 幕 | happy（开心） | 宝藏的真面目 |

每张图已经把对话气泡、屏幕提示直接画进去了，前端**不再需要**渲染对话框。

剧本配置在 `frontend_legacy_pc/js/story_mode.js` 顶部 `SCENES` 数组，要换图直接改文件名 + 触发表情即可。

## ar_overlay.png

AR 合影时叠加在视频上的透明 PNG 边框（花藤 + 熊大熊二 + 草地）。**1440×1080，精确 4:3**，必须跟摄像头视频流的 4:3 容器对齐。

替换素材时保持 4:3 + 透明背景，否则人脸位置会对不准。

## ar/

AR 合影专用道具素材（贴纸、光效）。当前为空目录，预留扩展空间。

## 关于「素材缺失」

如果某个素材文件不存在：

- `bear_wave.mp4` / `bear_heart.mp4` 缺 → 动作触发时不播视频，前端 fallback 到 CSS 绘制的简单熊大熊二（保留兼容）
- `stay_4x3.mp4` 缺 → idle 视频框显示空白白色背景（不影响其它功能）
- `story/scenes/N.png` 缺 → 该幕显示空白，但状态机仍能推进（按 timeout 跳）
- `ar_overlay.png` 缺 → AR 合影没有花藤框，但拍照功能仍工作

总之**素材缺失永远不会让程序崩溃**，最坏情况是视觉降级。
