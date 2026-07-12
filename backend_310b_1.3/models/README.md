# 模型目录

310B NPU 上跑的所有 `.om` 模型文件。所有 .om 都是 ATC 转换出来的离线模型，由 `ais_bench.infer.interface.InferSession` 加载。

## 演示前模型检查清单

现场联调前先确认四个核心 `.om` 都在本目录：

- `yolo26s-pose.om`：人体姿态、挥手、人数统计
- `hand_pose.om`：比心检测
- `face_detect_ultraface.om`：NPU 人脸检测
- `lethe_sec_fer2013_resnet18.om`：表情分类

再确认两件部署细节：

- `.om` 文件 owner 必须是当前运行 `app_310b.py` 的用户，否则 `ais_bench` 会拒绝加载。
- `config.py` 里的 `face_aipp_enabled` 必须和 `face_detect_ultraface.om` 的转换方式一致；用 `tools/convert_face_model.sh` 生成的模型应保持启用 AIPP。

快速检查命令：

```bash
cd backend_310b1.1
ls -lh models/*.om
bash tools/check_aipp.sh
```

## 现在已有的模型

| 文件 | 用途 | 输入 | 在哪用 |
|---|---|---|---|
| `yolo26s-pose.om` | 人体姿态（17 关键点） + 人体框 | 640×640 BGR | 每帧都跑 → 挥手判定 + 比心 pose 输入 + people 计数 |
| `hand_pose.om` | 手部框 + 类别检测 | 320×320 | stride=3 比心检测，与 pose 联合判断 |
| `face_detect_ultraface.om` ★ | **NPU 轻量人脸检测**（UltraFace RFB-320） | 320×240 BGR uint8（AIPP） | stride=3 表情识别第一步，**13× 快于 Haar** |
| `lethe_sec_fer2013_resnet18.om` | 表情分类（7 类，FER2013 训练） | 48×48 灰度（TenCrop batch=10） | 表情识别第二步 |

## 表情标签顺序

默认标签（从模型 logits 索引到字符串）：

```text
angry / disgust / fear / happy / sad / surprise / neutral
```

如果模型训练顺序不同，新建文件覆盖：

```text
expression_labels_lethe_fer2013.txt
```

每行一个标签，索引顺序对齐模型输出。

## 文件归属（important）

ais_bench 安全检查要求 `.om` 文件**所有者必须是当前进程的运行用户**，否则会报：

```
ValueError: The path:.../yolo26s-pose.om is illegal.
[ERROR] current user isn't path's owner or ownergroup
```

模型文件 scp 过来后通常归 scp 用户名所有，root 跑 app_310b.py 会被拦下。**永远先 chown**：

```bash
chown root:root /home/data/backend_310b1.1/models/*.om
chmod 644 /home/data/backend_310b1.1/models/*.om
```

## NPU 人脸检测模型 (face_detect_ultraface.om) 怎么生成

源 ONNX 是 UltraFace RFB-320，1.1MB，从 GitHub 下：

```
https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB
路径：models/onnx/version-RFB-320.onnx
```

国内镜像：把 `https://github.com/...` 替换成 `https://ghproxy.com/https://github.com/...` 或 `https://bgithub.xyz/...`

转换命令（在 310B / WSL ATC 环境执行，含 AIPP）：

```bash
cd backend_310b1.1
bash tools/convert_face_model.sh
```

脚本内部就跑：

```bash
atc \
    --model=models/version-RFB-320.onnx \
    --framework=5 \
    --output=models/face_detect_ultraface \
    --soc_version=Ascend310B1 \
    --input_format=NCHW \
    --input_shape="input:1,3,240,320" \
    --insert_op_conf=tools/face_aipp.cfg
```

`tools/face_aipp.cfg` 配的是 BGR888 输入 + 内部 RB swap + (x-127)/128 归一化。这样 Python 侧只 `cv2.resize`，**色彩转换 + 归一化 + transpose 都在 NPU 内做**。

> 如果你**没有**用 `convert_face_model.sh`（直接手动 atc 没加 AIPP）：
> - 模型期望 float32 NCHW 输入
> - 把 `config.py` 里 `face_aipp_enabled` 改成 `False`
> - Python 侧 `face_detector_npu.py` 会自动跑软件预处理路径

## 检查 AIPP 是否真的嵌入

```bash
cd backend_310b1.1
bash tools/check_aipp.sh
```

输出会对每个 .om 显示 `>>> AIPP FOUND <<<` 或 `no AIPP — preprocessing must be done on CPU in Python`。

## 故障排查

| 现象 | 原因 |
|---|---|
| `Pose model unavailable` | 模型文件路径错 / 不存在 / owner 不对 |
| `Failed to import Python module ModuleNotFoundError: No module named 'decorator'` | ATC 缺 Python 依赖：`pip install decorator sympy attrs scipy` |
| `check input size mismatch ... 921600 vs 230400` | AIPP 启用状态跟 `face_aipp_enabled` 配置不一致 |
| `ATC run failed ... unsupported input_format` | CANN 版本对 AIPP 配置语法的兼容性问题，调 `tools/face_aipp.cfg` |

建议按这个顺序排查：

1. 跑 `bash tools/check_aipp.sh`
2. 确认 `config.py` 里的 `face_aipp_enabled` 是否和 `.om` 一致
3. 如果仍失败，查看 `/health` 里的 `face.runtime_mode` / `face.runtime_error`
4. 只有在自动探测和降级仍无法恢复时，才重新导出 `face_detect_ultraface.om`
