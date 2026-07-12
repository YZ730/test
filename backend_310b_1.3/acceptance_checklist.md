# 310B 后端验收清单

本文档用于 310B 实机验收当前 `app_310b.py` 后端。验收重点是多路输入源、安全视频解耦、WebSocket、光照预处理，以及动作 / 剧情 / AR / idle mode 切换。

本清单只用于测试和记录现象，不要求修改主业务逻辑。

## 0. 验收前准备

确认 310B 能访问主摄和安全流：

- 主互动摄像头：`--interaction-source 0`
- 安全摄像头 RTSP：`--safety-source rtsp://192.168.137.1:8554/safety`
- PC 浏览器可以访问 310B 的 Flask 服务地址，例如 `http://<310B_IP>:5000`

如 WebSocket 测试缺少依赖，先在目标环境安装 `websocket-client`；缺失时记录为依赖问题，不代表 HTTP 服务失败。

## 1. 启动服务

在 310B 项目目录执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

python3 app_310b.py \
  --host 0.0.0.0 \
  --port 5000 \
  --interaction-source 0 \
  --safety-source rtsp://192.168.137.1:8554/safety
```

验收标准：

- 服务正常启动，无 Python traceback。
- 日志中能看到主摄 source 和安全 source 的打开信息。
- 浏览器能访问 `http://<310B_IP>:5000/health`。

## 2. 检查 Health

```bash
curl http://127.0.0.1:5000/health
```

重点查看：

- `websocket.registered = true`
- `websocket.error` 为空；如果不为空，记录缺失依赖或注册失败原因。
- `illumination.state` 存在，取值应为 `normal` / `dark` / `bright` / `backlight` / `unknown`。
- `npu.max_concurrent <= 1`
- `cameras.main.source`、`source_type`、`opened`、`first_frame_ok`、`last_frame_age_ms` 存在。
- `cameras.safety[0].source`、`source_type`、`opened`、`first_frame_ok`、`last_frame_age_ms` 存在。
- safety camera 的 `last_frame_age_ms` 应持续变化，不应长期不更新。

验收标准：

- 主摄和安全摄都能在 health 中看到明确状态。
- `npu.max_concurrent` 始终不超过 1。
- `npu.dropped_tasks` 可以存在，但不应导致安全视频画面明显延迟。

## 3. 检查 HTTP API

```bash
curl http://127.0.0.1:5000/api/action
curl http://127.0.0.1:5000/api/safety
```

`/api/action` 验收标准：

- 返回 `status/action/confidence/id/ts/people/source`。
- action 可以是 `idle`，但结构必须稳定。
- 连续请求时 `ts` 应刷新。

`/api/safety` 验收标准：

- 返回 `level/violation/camera_count/cameras/updated_at`。
- `camera_count >= 1`。
- `cameras[0].id = safety_1`。
- 安全摄异常时应返回 warning 或错误字段，而不是导致接口崩溃。

## 4. 检查视频流

在 PC 浏览器打开：

```text
http://<310B_IP>:5000/ar_video_feed
http://<310B_IP>:5000/safety_video_feed/safety_1
```

验收标准：

- `/ar_video_feed` 持续刷新。
- `/ar_video_feed` 保留原始帧，不应显示增强后的预处理画面。
- `/safety_video_feed/safety_1` 持续刷新。
- 安全视频应是最新 raw frame + 最近一次 detection overlay。
- 安全视频延迟不应稳定达到 7-8 秒。
- NPU busy/drop 时，安全画面仍应更新，只允许检测框状态滞后。

可选延迟采样：

```bash
python3 tools/probe_video_latency.py http://127.0.0.1:5000/ar_video_feed 100
python3 tools/probe_video_latency.py http://127.0.0.1:5000/safety_video_feed/safety_1 100
```

## 5. 安全视频解耦专项验收

打开安全视频流，同时反复查看 health：

```bash
curl http://127.0.0.1:5000/health
```

记录以下字段：

- `health.npu.max_concurrent`
- `health.npu.dropped_tasks`
- `health.safety.cameras[0].error`
- `health.safety.cameras[0].dropped`
- `health.cameras.safety[0].last_frame_age_ms`

验收标准：

- `npu.max_concurrent <= 1`。
- `npu.dropped_tasks` 或 `npu_busy_drop` 可以增加。
- dropped 增加时，浏览器中的安全视频画面仍应持续刷新。
- 对比 `/health` 中 safety camera 的 `last_frame_age_ms` 与浏览器画面体感延迟：
  - 如果 `last_frame_age_ms` 很小但浏览器画面明显很旧，说明仍可能存在旧 overlay 或 MJPEG 缓冲问题。
  - 此项只记录问题，不改原代码逻辑。

## 6. 检查 WebSocket

```bash
python3 tools/check_websocket.py --role staff
python3 tools/check_websocket.py --role display
```

验收标准：

- staff 能连接并收到 `staff_state`。
- display 能连接并收到 `display_state`。
- staff 测试中发送的 `set_mode` 能收到 ack。
- WebSocket 断开后，`/health`、`/api/action`、`/api/safety` 仍正常。

## 7. 检查 mode 切换

通过 staff WebSocket 发送 `set_mode`，依次测试：

```text
action -> story -> ar -> idle -> action
```

如果需要手动测试，可以用任意 WebSocket 客户端连接：

```text
ws://<310B_IP>:5000/ws?role=staff
```

发送消息示例：

```json
{"type":"set_mode","request_id":"mode_action","data":{"mode":"action"}}
```

```json
{"type":"set_mode","request_id":"mode_story","data":{"mode":"story"}}
```

```json
{"type":"set_mode","request_id":"mode_ar","data":{"mode":"ar"}}
```

```json
{"type":"set_mode","request_id":"mode_idle","data":{"mode":"idle"}}
```

验收标准：

- 每次切换都返回 `ack`。
- 后续 WS 消息中的 `data.mode` 或 `data.display.screen` 与目标模式一致。
- mode 切换不应导致 `/health`、`/api/action`、`/api/safety` 卡死。
- 切到 `ar` 后，`/ar_video_feed` 仍为原始帧。

## 8. 检查光照批处理脚本

准备图片或视频目录，例如：

```bash
mkdir -p test_videos
```

执行：

```bash
python3 tools/check_illumination_batch.py \
  --input ./test_videos \
  --output ./illumination_report \
  --sample-every 5 \
  --max-frames 300
```

验收标准：

- 生成 `illumination_report/summary.txt`。
- 生成 `illumination_report/metrics.csv`。
- 生成 `illumination_report/previews/`。
- `summary.txt` 人能直接读。
- `summary.txt` 包含实际调用的 preprocessing 类名：
  - `analyzer = LightQualityAnalyzer`
  - `preprocessor = AdaptivePreprocessor`
- `summary.txt` 包含关键阈值：
  - `brightness_min`
  - `brightness_max`
  - `dark_threshold`
  - `overexposed_threshold`
- `metrics.csv` 可用 Excel 打开。
- `metrics.csv` 包含 `error` 字段；正常帧为空，异常帧记录异常原因。
- `previews/` 中有原图 vs 预处理图左右对比 JPEG。

## 9. 光照结果判定

`summary.txt` 结论解释：

- `PASS`：样本可处理，耗时稳定，亮度范围基本正常。
- `WARN`：存在输入失败、单帧失败、大量 dark/backlight，或耗时偏高。
- `FAIL`：无法读取输入，或没有任何有效帧。

`metrics.csv` 重点字段：

- `illumination_state`
- `raw_mean_brightness`
- `enhanced_mean_brightness`
- `raw_entropy`
- `enhanced_entropy`
- `brightness_in_range`
- `analyze_ms`
- `enhance_ms`
- `total_ms`
- `error`

## 10. 不要做的事

- 不要把 `/ar_video_feed` 改成增强图输出。
- 不要取消 `npu_gate`。
- 不要让 `/safety_video_feed` 重新依赖旧 `latest_overlay`。
- 不要让安全 YOLO 阻塞安全视频显示。
- 本验收阶段发现问题先记录现象，不直接改主业务逻辑。
