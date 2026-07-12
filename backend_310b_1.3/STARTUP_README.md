# backend_310b_1.3 通用启动说明

本文档用于启动当前 310B 后端、PC 摄像头 RTSP 推流、MediaMTX WebRTC 预览、游客端前端、员工端前端。

当前推荐拓扑：

```text
主互动摄像头：插在 310B USB
安全摄像头：插在 PC，由 PC 通过 RTSP 推给 310B，同时由 MediaMTX WebRTC 给员工端直连预览
310B 后端：http://192.168.137.100:5000
游客端前端：PC 本地 http://127.0.0.1:8080
员工端前端：PC 本地 http://127.0.0.1:8081
```


如果你的 310B IP 不是 `192.168.137.100`，请把下面命令里的 IP 替换成实际 IP。

## 1. PC 启动 MediaMTX

打开 PC PowerShell：

```powershell
cd C:\mediamtx
.\mediamtx.exe
```

保持这个窗口不要关闭。

如果你的 MediaMTX 不在 `C:\mediamtx`，进入你实际放置的目录即可。

## 2. PC 推安全摄像头 RTSP，由 MediaMTX 提供 WebRTC 预览

打开第二个 PC PowerShell。

先查看 PC 摄像头名称：

```powershell
cd C:\ffmpeg\bin
.\ffmpeg.exe -list_devices true -f dshow -i dummy
```

如果摄像头名称是 `USB Camera`，启动安全摄像头 RTSP 推流：

```text
RTSP 给 310B：rtsp://192.168.137.1:8554/safety
WebRTC 给员工端：http://192.168.137.1:8889/safety/
WHEP 接口：http://192.168.137.1:8889/safety/whep
```

执行：

```powershell
cd C:\ffmpeg\bin

.\ffmpeg.exe -hide_banner -loglevel warning `
  -f dshow `
  -video_device_number 0 `
  -rtbufsize 64M `
  -vcodec mjpeg -video_size 640x480 -framerate 25 `
  -i video="USB Camera" `
  -an `
  -vf "scale=320:240,fps=10,format=yuv420p" `
  -c:v libx264 `
  -profile:v baseline -level 3.0 `
  -preset ultrafast -tune zerolatency `
  -b:v 350k -maxrate 350k -bufsize 100k `
  -g 10 -keyint_min 10 -bf 0 `
  -x264-params "scenecut=0:repeat-headers=1:nal-hrd=none" `
  -fflags nobuffer -flags low_delay -flush_packets 1 `
  -muxdelay 0 -muxpreload 0 `
  -rtsp_transport tcp `
  -f rtsp rtsp://127.0.0.1:8554/safety
```

如果 PC 有两个同名摄像头，调整：

```powershell
-video_device_number 0
```

例如安全摄像头是第二个，就改成：

```powershell
-video_device_number 1
```

## 3. 310B 验证安全 RTSP 能否读取

每次启动后端前，先执行：

fuser -v /dev/video0

如果没有输出，说明没有进程占用。

如果有输出，比如：

/dev/video0: 12345

就杀掉：

'kill -9 12345'

在 310B 终端执行：
```bash
python3 - <<'PY'
import cv2, time

url = "rtsp://192.168.137.1:8554/safety"
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
print("opened=", cap.isOpened())

ok_count = 0
fail_count = 0
shape = None

start = time.time()
while time.time() - start < 5:
    ok, frame = cap.read()
    if ok and frame is not None:
        ok_count += 1
        shape = frame.shape
    else:
        fail_count += 1
        time.sleep(0.05)

cap.release()
print("ok=", ok_count, "fail=", fail_count, "shape=", shape)
PY
```

正常结果类似：

```text
opened= True
ok= 40
fail= 0
shape= (240, 320, 3)
```

报错：

'''
opened= True
first_frame= False None
'''

这证明可以打开但是不能读取到帧

测试谁能读到帧

python3 - <<'PY'
import cv2, time

for dev in ["/dev/video0", "/dev/video1"]:
    print("\n==== testing", dev, "====")
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    print("opened =", cap.isOpened())

    if not cap.isOpened():
        cap.release()
        continue

    for i in range(30):
        ok, frame = cap.read()
        print("read", i, ok, None if frame is None else frame.shape)
        if ok:
            print("SUCCESS:", dev)
            break
        time.sleep(0.2)

    cap.release()
PY


如果 `opened=False`，先检查：

```bash
ping 192.168.137.1
```

再确认 PC 的 MediaMTX 和 FFmpeg 推流窗口都还在运行。

## 4. 310B 启动后端

在 310B 终端执行：

```bash
cd /home/data/YYT/backened_310b_1.3

source /usr/local/Ascend/ascend-toolkit/set_env.sh

export OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|stimeout;3000000|max_delay;100000"

python3 app_310b.py \
  --host 0.0.0.0 \
  --port 5000 \
  --interaction-source 0 \
  --safety-source rtsp://192.168.137.1:8554/safety
```

说明：

```text
--interaction-source 0
  表示主互动摄像头使用 310B USB 摄像头 index 0。

--safety-source rtsp://192.168.137.1:8554/safety
  表示安全摄像头来自 PC 推过来的 RTSP。
```

如果主摄 USB 不是 `0`，先查看：

```bash
ls -l /dev/video*
```

然后可改为：

```bash
--interaction-source /dev/video0
```

或：

```bash
--interaction-source /dev/video2
```

## 5. PC 启动游客端前端

打开 PC PowerShell：

```powershell
cd D:\backend_310b_1.0\dist\fronted\frontend_visitor_display\frontend_visitor_display
python -m http.server 8080
```

浏览器打开：

```text
http://127.0.0.1:8080/index.html?api=http://192.168.137.100:5000
```

游客端负责切换 310B mode：

```text
动作 -> 后端 mode=action
剧情 -> 后端 mode=story
AR 合影 -> 后端 mode=ar，然后跳转 ar.html
```

## 6. PC 启动员工端前端

打开另一个 PC PowerShell：

```powershell
cd D:\backend_310b_1.0\dist\fronted\frontend_staff_console\frontend_staff_console
python -m http.server 8081
```

浏览器打开：

```text
http://127.0.0.1:8081/control.html?api=http://192.168.137.100:5000
```

员工端只负责监视和安全围栏：

```text
查看当前 mode
查看主摄状态
查看安全摄状态
查看安全告警
绘制/保存 polygon 电子围栏
```

员工端不负责切换 310B mode。

员工端视频预览使用 MediaMTX WebRTC，不使用 HLS / MJPEG。可先单独打开 MediaMTX 预览页确认画面：

```text
http://192.168.137.1:8889/safety/
```

## 7. 启动后检查

在 310B 上检查 health：

```bash
curl http://127.0.0.1:5000/health
```

重点查看：

```json
"cameras": {
  "main": {
    "source_type": "usb",
    "opened": true
  },
  "safety": [
    {
      "source_type": "ip_camera",
      "opened": true
    }
  ]
}
```

检查动作接口：

```bash
curl http://127.0.0.1:5000/api/action
```

检查安全接口：

```bash
curl http://127.0.0.1:5000/api/safety
```

检查 MediaMTX WebRTC 安全视频页面：

```text
http://192.168.137.1:8889/safety/
```

员工端原生 WebRTC 使用的 WHEP 接口：

```text
http://192.168.137.1:8889/safety/whep
```

检查主摄 AR 原始流：

```text
http://192.168.137.100:5000/ar_video_feed
```

检查主摄骨架调试流：

```text
http://192.168.137.100:5000/video_feed
```

## 8. 常见启动方式

### 8.1 主摄 USB + 安全 RTSP

这是当前推荐方式：

```bash
python3 app_310b.py \
  --host 0.0.0.0 \
  --port 5000 \
  --interaction-source 0 \
  --safety-source rtsp://192.168.137.1:8554/safety
```

### 8.2 主摄 RTSP + 安全 RTSP

如果 PC 同时推两路 RTSP：

```bash
python3 app_310b.py \
  --host 0.0.0.0 \
  --port 5000 \
  --interaction-source rtsp://192.168.137.1:8554/interaction \
  --safety-source rtsp://192.168.137.1:8554/safety
```

### 8.3 主摄本地视频文件

用于无摄像头测试：

```bash
python3 app_310b.py \
  --host 0.0.0.0 \
  --port 5000 \
  --interaction-source videos/interaction.mp4
```

## 9. Mode 说明

当前 mode 有：

```text
action：动作识别，跑 wave / heart / thumb，不跑 expression
story：剧情模式，跑 face / expression
ar：AR 原始画面输出
idle：待机降载
```

安全检测不是 mode，它是后台常驻：

```text
safety：低频 YOLO，默认约 2 秒一次
```

mode 控制权：

```text
游客端：负责切换 action / story / ar / idle
员工端：只监视，不切换 mode
```

## 10. 电子围栏说明

员工端绘制 polygon 围栏后，会保存到：

```http
PUT /api/safety/cameras/safety_1/fences
```

查看围栏：

```bash
curl http://127.0.0.1:5000/api/safety/cameras/safety_1/fences
```

后端 YOLO 检测到人后，使用人员框底边中心点：

```text
foot = ((x1 + x2) / 2, y2)
```

判断 foot 是否在前端提交的 polygon 内。

如果进入围栏，`/api/safety` 会返回：

```json
"level": "danger",
"violation": true,
"trigger_camera_ids": ["safety_1"]
```

## 11. 动作识别测试

连续观察动作接口：

```bash
watch -n 0.2 "curl -s http://127.0.0.1:5000/api/action | python3 -m json.tool | grep -E '\"action\"|\"confidence\"|\"id\"|\"active\"|\"reason\"|missing_required_keypoints|gesture_thumb_class_id|predicted_class_id'"
```

判断：

```text
如果 /api/action 能快速出现 wave / heart / thumb，但前端慢：
  问题在 WebSocket 或前端动画层。

如果 /api/action 一直是 idle：
  问题在后端动作识别或摄像头构图，不是前端问题。
```

## 12. WebSocket 测试

PC 端可用 Python 测试 display WebSocket：

```powershell
python -m pip install websocket-client
```

```powershell
python - <<'PY'
import time, json
import websocket

url = "ws://192.168.137.100:5000/ws?role=display"
ws = websocket.create_connection(url, timeout=5)

print("connected")
while True:
    msg = json.loads(ws.recv())
    if msg.get("type") == "display_state":
        main = (msg.get("data") or {}).get("main") or {}
        print(time.time(), msg.get("seq"), main.get("id"), main.get("action"), main.get("confidence"))
PY
```

## 13. 常见问题

### 13.1 PC 前端打不开

不要直接打开这种路径：

```text
D:\...\index.html?api=http://...
```

推荐启动本地静态服务器：

```powershell
python -m http.server 8080
```

然后用：

```text
http://127.0.0.1:8080/index.html?api=http://192.168.137.100:5000
```

### 13.2 310B 读不到 PC 安全 RTSP

检查 PC IP：

```powershell
ipconfig
```

检查 310B 能否 ping PC：

```bash
ping 192.168.137.1
```

检查 PC 防火墙是否拦截 `8554`。

检查 MediaMTX 和 FFmpeg 推流窗口是否都在运行。

### 13.3 主摄 USB 打不开

查看设备：

```bash
ls -l /dev/video*
```

单独测试：

```bash
python3 - <<'PY'
import cv2, time
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 10)
print("opened=", cap.isOpened())
ok, frame = cap.read()
print("first_frame=", ok, None if frame is None else frame.shape)
cap.release()
PY
```

### 13.4 前端动作动画慢

先看 `/api/action` 是否能及时变成：

```json
"action": "wave"
```

或：

```json
"action": "heart"
```

或：

```json
"action": "thumb"
```

如果 `/api/action` 仍是 `idle`，说明后端动作识别没触发，不是前端慢。

### 13.5 员工端不能切 mode

这是正常设计。

当前控制权：

```text
游客端切 mode
员工端只监视
```

如果 staff WebSocket 发送 `set_mode`，后端会拒绝：

```json
{
  "type": "error",
  "data": {
    "code": "forbidden",
    "message": "display role required"
  }
}
```
