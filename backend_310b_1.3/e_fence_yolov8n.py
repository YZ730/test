#!/usr/bin/env python3
"""Standalone electronic-fence demo using yolov8n_int8.om on Ascend 310B.

This file is intentionally independent from app_310b.py. It does not reuse the
main pose/heart/expression pipeline, so the existing backend can keep running
unchanged while this small demo serves a separate page and status API.

Run on the 310B:
    cd backend_310b1.1
    python3 e_fence_yolov8n.py --host 0.0.0.0 --port 5010
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from flask import Flask, Response, jsonify
from npu_gate import NpuTaskDropped, npu_infer


CURRENT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = CURRENT_DIR / "models" / "yolov8n_int8.om"
INPUT_SIZE = 640
PERSON_CLASS_ID = 0

try:
    from ais_bench.infer.interface import InferSession
except Exception as exc:  # pragma: no cover - depends on 310B runtime.
    InferSession = None
    AIS_BENCH_IMPORT_ERROR = exc
else:
    AIS_BENCH_IMPORT_ERROR = None


@dataclass
class LetterboxMeta:
    ratio: float
    pad_x: float
    pad_y: float
    original_width: int
    original_height: int


@dataclass
class Detection:
    bbox: Tuple[float, float, float, float]
    score: float
    class_id: int
    foot: Tuple[float, float]
    in_zone: bool = False

    def to_dict(self) -> Dict[str, Any]:
        x1, y1, x2, y2 = self.bbox
        return {
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "confidence": round(float(self.score), 4),
            "class_id": int(self.class_id),
            "foot": [round(float(self.foot[0]), 2), round(float(self.foot[1]), 2)],
            "in_zone": bool(self.in_zone),
        }


class FenceWorker:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.lock = threading.Lock()
        self.frame_ready = threading.Event()
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.latest_jpeg: Optional[bytes] = None
        self.latest_status = self._empty_status("not_started")
        self.model = None

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._run, name="ElectronicFenceWorker", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def snapshot(self) -> Dict[str, Any]:
        self.start()
        with self.lock:
            return dict(self.latest_status)

    def jpeg(self, timeout: float = 2.0) -> Optional[bytes]:
        self.start()
        self.frame_ready.wait(timeout=timeout)
        with self.lock:
            return self.latest_jpeg

    def _empty_status(self, reason: str) -> Dict[str, Any]:
        return {
            "people_count": 0,
            "violation": False,
            "violator_count": 0,
            "zone": None,
            "detections": [],
            "fps": 0.0,
            "frame_id": 0,
            "error": reason,
        }

    def _load_model(self) -> None:
        model_path = Path(self.args.model)
        if InferSession is None:
            raise RuntimeError(f"ais_bench unavailable: {AIS_BENCH_IMPORT_ERROR}")
        if not model_path.exists():
            raise FileNotFoundError(f"model missing: {model_path}")
        self.model = InferSession(int(self.args.device_id), str(model_path))

    def _run(self) -> None:
        cap = None
        frame_id = 0
        last_ts = 0.0
        try:
            self._load_model()
            camera_index = int(self.args.camera_index)
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                raise RuntimeError(f"camera open failed: index={camera_index}")

            while self.running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self._store_status(self._empty_status("camera_read_failed"))
                    time.sleep(0.05)
                    continue

                started = time.time()
                detections = detect_people(
                    self.model,
                    frame,
                    conf_thres=float(self.args.conf_thres),
                    iou_thres=float(self.args.iou_thres),
                )
                zone = resolve_zone(self.args.zone, frame.shape)
                mark_zone(detections, zone)
                status = build_status(detections, zone, frame_id, last_ts, started)
                overlay = draw_overlay(frame, detections, zone, status)

                ok, encoded = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    self._store_frame(encoded.tobytes(), status)
                else:
                    self._store_status({**status, "error": "jpeg_encode_failed"})

                frame_id += 1
                last_ts = started
        except Exception as exc:
            self._store_status(self._empty_status(f"{exc.__class__.__name__}:{exc}"))
            self.running = False
        finally:
            if cap is not None:
                cap.release()

    def _store_frame(self, jpeg: bytes, status: Dict[str, Any]) -> None:
        with self.lock:
            self.latest_jpeg = jpeg
            self.latest_status = status
            self.frame_ready.set()

    def _store_status(self, status: Dict[str, Any]) -> None:
        with self.lock:
            self.latest_status = status


def letterbox(frame: np.ndarray, size: int = INPUT_SIZE) -> Tuple[np.ndarray, LetterboxMeta]:
    height, width = frame.shape[:2]
    ratio = min(size / float(width), size / float(height))
    new_width = int(round(width * ratio))
    new_height = int(round(height * ratio))
    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    left = int(round((size - new_width) / 2.0 - 0.1))
    top = int(round((size - new_height) / 2.0 - 0.1))
    canvas[top : top + new_height, left : left + new_width] = resized
    return canvas, LetterboxMeta(
        ratio=ratio,
        pad_x=float(left),
        pad_y=float(top),
        original_width=width,
        original_height=height,
    )


def preprocess(frame: np.ndarray) -> Tuple[np.ndarray, LetterboxMeta]:
    padded, meta = letterbox(frame, INPUT_SIZE)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(np.ascontiguousarray(tensor), axis=0), meta


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -50.0, 50.0)))


def candidate_rows(outputs: Sequence[np.ndarray]) -> np.ndarray:
    rows: List[np.ndarray] = []
    for output in outputs:
        arr = np.squeeze(np.asarray(output))
        if arr.size == 0:
            continue
        if arr.ndim == 1 and arr.shape[0] >= 5:
            rows.append(arr.reshape(1, -1))
        elif arr.ndim == 2:
            candidate = arr
            if 5 <= candidate.shape[0] <= 256 and candidate.shape[1] > candidate.shape[0]:
                candidate = candidate.T
            elif candidate.shape[0] >= 5 and candidate.shape[1] < 5:
                candidate = candidate.T
            if candidate.shape[1] >= 5:
                rows.append(candidate.astype(np.float32, copy=False))
        elif arr.ndim > 2:
            last_dim = arr.shape[-1]
            if last_dim >= 5:
                rows.append(arr.reshape(-1, last_dim).astype(np.float32, copy=False))
            elif arr.shape[0] >= 5:
                rows.append(arr.reshape(arr.shape[0], -1).T.astype(np.float32, copy=False))
    if not rows:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(rows, axis=0)


def score_and_class(row: np.ndarray) -> Tuple[float, int]:
    if row.shape[0] == 5:
        return float(row[4]), PERSON_CLASS_ID
    if row.shape[0] == 6:
        return float(row[4]), int(round(float(row[5])))

    class_scores = row[4:].astype(np.float32, copy=False)
    if class_scores.size == 0:
        return 0.0, PERSON_CLASS_ID
    if np.nanmax(class_scores) > 1.0 or np.nanmin(class_scores) < 0.0:
        class_scores = sigmoid(class_scores)
    class_id = int(np.nanargmax(class_scores))
    return float(class_scores[class_id]), class_id


def decode_box(row: np.ndarray, meta: LetterboxMeta) -> Optional[Tuple[float, float, float, float]]:
    cx, cy, width, height = [float(value) for value in row[:4]]
    if max(abs(cx), abs(cy), abs(width), abs(height)) <= 2.0:
        cx *= INPUT_SIZE
        cy *= INPUT_SIZE
        width *= INPUT_SIZE
        height *= INPUT_SIZE

    x1 = (cx - width / 2.0 - meta.pad_x) / meta.ratio
    y1 = (cy - height / 2.0 - meta.pad_y) / meta.ratio
    x2 = (cx + width / 2.0 - meta.pad_x) / meta.ratio
    y2 = (cy + height / 2.0 - meta.pad_y) / meta.ratio

    x1 = max(0.0, min(float(meta.original_width - 1), x1))
    y1 = max(0.0, min(float(meta.original_height - 1), y1))
    x2 = max(0.0, min(float(meta.original_width - 1), x2))
    y2 = max(0.0, min(float(meta.original_height - 1), y2))

    if x2 <= x1 or y2 <= y1 or (x2 - x1) < 3.0 or (y2 - y1) < 3.0:
        return None
    return x1, y1, x2, y2


def detect_people(
    model: Any,
    frame: np.ndarray,
    conf_thres: float,
    iou_thres: float,
    cfg: Optional[Dict[str, Any]] = None,
    task_name: str = "safety_yolo",
    drop_if_busy: bool = False,
) -> Optional[List[Detection]]:
    tensor, meta = preprocess(frame)
    try:
        outputs = npu_infer(
            model,
            [tensor],
            cfg=cfg,
            task_name=task_name,
            drop_if_busy=drop_if_busy,
        )
    except NpuTaskDropped:
        return None
    if isinstance(outputs, np.ndarray):
        outputs = [outputs]

    detections: List[Detection] = []
    for row in candidate_rows(outputs):
        if row.shape[0] < 5 or not np.all(np.isfinite(row[:5])):
            continue
        score, class_id = score_and_class(row)
        if class_id != PERSON_CLASS_ID or score < conf_thres:
            continue
        bbox = decode_box(row, meta)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        detections.append(
            Detection(
                bbox=bbox,
                score=score,
                class_id=class_id,
                foot=((x1 + x2) / 2.0, y2),
            )
        )
    return nms(detections, iou_thres)


def nms(detections: Sequence[Detection], iou_thres: float) -> List[Detection]:
    ordered = sorted(detections, key=lambda item: item.score, reverse=True)
    kept: List[Detection] = []
    for det in ordered:
        if all(iou(det.bbox, other.bbox) <= iou_thres for other in kept):
            kept.append(det)
    return kept


def iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def parse_zone(value: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if not value:
        return None
    parts = [float(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--zone must be x1,y1,x2,y2")
    x1, y1, x2, y2 = parts
    if x2 <= x1 or y2 <= y1:
        raise argparse.ArgumentTypeError("--zone requires x2>x1 and y2>y1")
    return x1, y1, x2, y2


def resolve_zone(zone_arg: Optional[Tuple[float, float, float, float]], frame_shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    if zone_arg is None:
        return int(width * 0.65), int(height * 0.55), width - 1, height - 1

    x1, y1, x2, y2 = zone_arg
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    return (
        int(max(0, min(width - 1, round(x1)))),
        int(max(0, min(height - 1, round(y1)))),
        int(max(0, min(width - 1, round(x2)))),
        int(max(0, min(height - 1, round(y2)))),
    )


def mark_zone(detections: Sequence[Detection], zone: Tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = zone
    for det in detections:
        fx, fy = det.foot
        det.in_zone = bool(x1 <= fx <= x2 and y1 <= fy <= y2)


def build_status(
    detections: Sequence[Detection],
    zone: Tuple[int, int, int, int],
    frame_id: int,
    last_ts: float,
    now: float,
) -> Dict[str, Any]:
    violators = [det for det in detections if det.in_zone]
    fps = 1.0 / max(now - last_ts, 1e-6) if last_ts else 0.0
    return {
        "people_count": int(len(detections)),
        "violation": bool(violators),
        "violator_count": int(len(violators)),
        "zone": {"x1": zone[0], "y1": zone[1], "x2": zone[2], "y2": zone[3]},
        "detections": [det.to_dict() for det in detections],
        "fps": round(float(fps), 2),
        "frame_id": int(frame_id),
        "error": "",
    }


def draw_overlay(
    frame: np.ndarray,
    detections: Sequence[Detection],
    zone: Tuple[int, int, int, int],
    status: Dict[str, Any],
) -> np.ndarray:
    image = frame.copy()
    zx1, zy1, zx2, zy2 = zone
    violation = bool(status.get("violation"))
    zone_color = (0, 0, 255) if violation else (0, 180, 255)
    cv2.rectangle(image, (zx1, zy1), (zx2, zy2), zone_color, 3)
    cv2.putText(image, "FORBIDDEN ZONE", (zx1 + 8, max(28, zy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, zone_color, 2)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        color = (0, 0, 255) if det.in_zone else (0, 220, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.circle(image, (int(round(det.foot[0])), int(round(det.foot[1]))), 5, color, -1)
        cv2.putText(image, f"person {det.score:.2f}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    panel_color = (0, 0, 180) if violation else (20, 90, 20)
    cv2.rectangle(image, (14, 14), (390, 104), panel_color, -1)
    cv2.putText(image, f"PEOPLE:{status['people_count']}", (28, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(image, f"FORBIDDEN:{'YES' if violation else 'NO'}", (28, 88), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return image


def html_page() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>310B Electronic Fence</title>
  <style>
    html, body { margin: 0; height: 100%; background: #0b1117; color: #edf3f8; font-family: Arial, "Microsoft YaHei", sans-serif; }
    .layout { min-height: 100%; display: grid; grid-template-columns: minmax(0, 1fr) 280px; }
    .video { width: 100%; height: 100vh; object-fit: contain; background: #000; }
    aside { border-left: 1px solid #223042; padding: 18px; background: #111b26; }
    h1 { margin: 0 0 18px; font-size: 22px; }
    .metric { margin: 0 0 14px; padding: 12px; border: 1px solid #2c3f55; border-radius: 8px; background: #172433; }
    .label { color: #91a7bb; font-size: 12px; text-transform: uppercase; }
    .value { margin-top: 6px; font-size: 28px; font-weight: 800; }
    .safe { color: #5ee08a; }
    .danger { color: #ff625f; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; color: #b9c7d5; font-size: 12px; }
    @media (max-width: 760px) { .layout { grid-template-columns: 1fr; } .video { height: 68vh; } aside { border-left: 0; border-top: 1px solid #223042; } }
  </style>
</head>
<body>
  <main class="layout">
    <img class="video" src="/video_feed" alt="electronic fence stream">
    <aside>
      <h1>310B 电子围栏</h1>
      <section class="metric"><div class="label">当前人数</div><div id="people" class="value">0</div></section>
      <section class="metric"><div class="label">违禁区状态</div><div id="violation" class="value safe">NO</div></section>
      <section class="metric"><div class="label">进入人数</div><div id="violators" class="value">0</div></section>
      <section class="metric"><div class="label">FPS</div><div id="fps" class="value">0.0</div></section>
      <pre id="raw"></pre>
    </aside>
  </main>
  <script>
    async function tick() {
      try {
        const res = await fetch("/api/status", { cache: "no-store" });
        const data = await res.json();
        people.textContent = data.people_count ?? 0;
        violators.textContent = data.violator_count ?? 0;
        fps.textContent = data.fps ?? "0.0";
        violation.textContent = data.violation ? "YES" : "NO";
        violation.className = "value " + (data.violation ? "danger" : "safe");
        raw.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        raw.textContent = String(err);
      }
    }
    setInterval(tick, 500);
    tick();
  </script>
</body>
</html>"""


def create_app(args: argparse.Namespace) -> Flask:
    app = Flask(__name__)
    worker = FenceWorker(args)

    @app.after_request
    def add_cors(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        return response

    @app.route("/")
    def index():
        worker.start()
        return Response(html_page(), mimetype="text/html; charset=utf-8")

    @app.route("/api/status")
    def api_status():
        return jsonify(worker.snapshot())

    @app.route("/video_feed")
    def video_feed():
        def stream():
            while True:
                jpeg = worker.jpeg(timeout=2.0)
                if jpeg is None:
                    time.sleep(0.1)
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

        return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone 310B YOLOv8n electronic fence demo")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5010)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--conf-thres", type=float, default=0.35)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--zone", type=parse_zone, default=None, help="Forbidden zone x1,y1,x2,y2; relative 0..1 or pixels.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[e-fence] model={args.model}", flush=True)
    print(f"[e-fence] camera={args.camera_index} device={args.device_id}", flush=True)
    print(f"[e-fence] zone={args.zone or 'default:right-bottom'}", flush=True)
    app = create_app(args)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
