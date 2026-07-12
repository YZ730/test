#!/usr/bin/env python3
"""
Smoke-test and benchmark models/yolov8n_int8.om on an Ascend 310B device.

Run on the 310B:

    cd /mnt/d/work/demo1/backend_310b1.1
    python3 tools/test_yolov8n_int8.py --frames 100 --warmup 10

With a real image:

    python3 tools/test_yolov8n_int8.py --image ../pictures/1.png --json-out outputs/yolov8n_int8_test.json

With a camera:

    python3 tools/test_yolov8n_int8.py --camera 0 --frames 100 --csv-out outputs/yolov8n_int8_test.csv
"""

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = CURRENT_DIR / "models" / "yolov8n_int8.om"
DEFAULT_INPUT_SIZE = 640
PERSON_CLASS_ID = 0

cv2 = None
np = None


@dataclass
class LetterboxMeta:
    original_width: int
    original_height: int
    input_width: int
    input_height: int
    scale: float
    pad_x: float
    pad_y: float


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int


def load_runtime_modules():
    global cv2, np
    if cv2 is None:
        import cv2 as cv2_module

        cv2 = cv2_module
    if np is None:
        import numpy as np_module

        np = np_module


def load_infer_session():
    try:
        from ais_bench.infer.interface import InferSession
    except ImportError as exc:
        print("ERROR: ais_bench is not available:", exc)
        print("Run this script on the 310B after sourcing the CANN environment.")
        sys.exit(1)
    return InferSession


def percentile(values, p):
    if not values:
        return 0.0
    return float(np.percentile(values, p))


def stats(values):
    values = [float(value) for value in values]
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": float(statistics.mean(values)),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": float(max(values)),
    }


def tensor_info(tensor):
    shape = getattr(tensor, "shape", None)
    dtype = getattr(tensor, "dtype", None)
    nbytes = getattr(tensor, "nbytes", 0)
    return {
        "shape": list(shape) if shape is not None else [],
        "dtype": str(dtype) if dtype is not None else type(tensor).__name__,
        "nbytes": int(nbytes or 0),
        "mb": float(nbytes or 0) / (1024.0 * 1024.0),
    }


def tensor_list_info(tensors):
    items = list(tensors) if isinstance(tensors, (list, tuple)) else [tensors]
    details = [tensor_info(item) for item in items]
    total_nbytes = sum(item["nbytes"] for item in details)
    return {
        "count": len(details),
        "total_nbytes": int(total_nbytes),
        "total_mb": float(total_nbytes) / (1024.0 * 1024.0),
        "tensors": details,
    }


def letterbox(frame, input_size):
    height, width = frame.shape[:2]
    scale = min(float(input_size) / float(width), float(input_size) / float(height))
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))
    pad_x = (input_size - resized_width) / 2.0
    pad_y = (input_size - resized_height) / 2.0

    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))
    canvas[top : top + resized_height, left : left + resized_width] = resized

    meta = LetterboxMeta(
        original_width=width,
        original_height=height,
        input_width=input_size,
        input_height=input_size,
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
    )
    return canvas, meta


def preprocess(frame, input_size):
    boxed, meta = letterbox(frame, input_size)
    rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    tensor = np.expand_dims(tensor, axis=0)
    return np.ascontiguousarray(tensor), meta


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-value))


def candidate_rows(outputs):
    tensors = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
    for tensor in tensors:
        arr = np.asarray(tensor)
        arr = np.squeeze(arr)
        if arr.ndim == 1:
            continue
        if arr.ndim == 2:
            if arr.shape[0] in (84, 85) and arr.shape[1] > arr.shape[0]:
                arr = arr.T
            elif arr.shape[0] < arr.shape[1] and arr.shape[1] not in (84, 85):
                arr = arr.T
            for row in arr:
                if row.shape[0] >= 6:
                    yield row
            continue
        if arr.ndim == 3:
            if arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim == 2:
                if arr.shape[0] in (84, 85) and arr.shape[1] > arr.shape[0]:
                    arr = arr.T
                for row in arr:
                    if row.shape[0] >= 6:
                        yield row


def score_and_class(row):
    if row.shape[0] >= 85:
        objectness = float(row[4])
        class_scores = row[5:]
        class_id = int(np.argmax(class_scores))
        return objectness * float(class_scores[class_id]), class_id

    class_scores = row[4:]
    class_id = int(np.argmax(class_scores))
    score = float(class_scores[class_id])
    if score < 0.0 or score > 1.0:
        score = float(sigmoid(score))
    return score, class_id


def decode_box(row, meta):
    cx, cy, width, height = [float(value) for value in row[:4]]
    x1 = (cx - width / 2.0 - meta.pad_x) / meta.scale
    y1 = (cy - height / 2.0 - meta.pad_y) / meta.scale
    x2 = (cx + width / 2.0 - meta.pad_x) / meta.scale
    y2 = (cy + height / 2.0 - meta.pad_y) / meta.scale
    x1 = max(0.0, min(float(meta.original_width - 1), x1))
    y1 = max(0.0, min(float(meta.original_height - 1), y1))
    x2 = max(0.0, min(float(meta.original_width - 1), x2))
    y2 = max(0.0, min(float(meta.original_height - 1), y2))
    return x1, y1, x2, y2


def iou(left, right):
    inter_x1 = max(left.x1, right.x1)
    inter_y1 = max(left.y1, right.y1)
    inter_x2 = min(left.x2, right.x2)
    inter_y2 = min(left.y2, right.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    left_area = max(0.0, left.x2 - left.x1) * max(0.0, left.y2 - left.y1)
    right_area = max(0.0, right.x2 - right.x1) * max(0.0, right.y2 - right.y1)
    denom = left_area + right_area - inter_area
    return inter_area / denom if denom > 0.0 else 0.0


def nms(detections, iou_thres):
    ordered = sorted(detections, key=lambda det: det.score, reverse=True)
    kept = []
    while ordered:
        current = ordered.pop(0)
        kept.append(current)
        ordered = [det for det in ordered if iou(current, det) < iou_thres]
    return kept


def parse_people(outputs, meta, conf_thres, iou_thres):
    detections = []
    for row in candidate_rows(outputs):
        score, class_id = score_and_class(row)
        if class_id != PERSON_CLASS_ID or score < conf_thres:
            continue
        x1, y1, x2, y2 = decode_box(row, meta)
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection(x1=x1, y1=y1, x2=x2, y2=y2, score=score, class_id=class_id))
    return nms(detections, iou_thres)


def detection_to_dict(det):
    return {
        "bbox": [round(det.x1, 2), round(det.y1, 2), round(det.x2, 2), round(det.y2, 2)],
        "score": round(float(det.score), 4),
        "class_id": int(det.class_id),
    }


def load_image_frame(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit("could not read image: %s" % path)
    return frame, {"kind": "image", "path": str(path), "shape": list(frame.shape)}


def open_camera(index):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit("could not open camera: %s" % index)
    return cap


def make_synthetic_frame(width, height):
    frame = np.full((height, width, 3), 114, dtype=np.uint8)
    cv2.rectangle(frame, (width // 3, height // 4), (width * 2 // 3, height * 3 // 4), (70, 100, 150), 2)
    return frame, {"kind": "synthetic_bgr", "width": int(width), "height": int(height)}


def write_csv(path, rows):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["frame_index", "read_ms", "preprocess_ms", "infer_ms", "postprocess_ms", "total_ms", "person_count"]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print("wrote csv: %s" % out_path)


def write_json(path, payload):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote json: %s" % out_path)


def read_source_frame(args, cap, static_frame):
    started = time.perf_counter()
    if cap is not None:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("camera read failed")
    else:
        frame = static_frame
    return frame, (time.perf_counter() - started) * 1000.0


def run(args):
    load_runtime_modules()
    InferSession = load_infer_session()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit("model missing: %s" % model_path)
    if model_path.stat().st_size <= 0:
        raise SystemExit("model is empty: %s" % model_path)

    cap = None
    static_frame = None
    try:
        if args.camera is not None:
            cap = open_camera(args.camera)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise SystemExit("camera produced no frame: %s" % args.camera)
            source = {"kind": "camera", "index": int(args.camera), "shape": list(frame.shape)}
            static_frame = frame
        elif args.image:
            static_frame, source = load_image_frame(args.image)
        else:
            static_frame, source = make_synthetic_frame(args.width, args.height)

        first_tensor, first_meta = preprocess(static_frame, args.input_size)
        input_info = tensor_info(first_tensor)

        load_started = time.perf_counter()
        model = InferSession(args.device, str(model_path))
        load_model_ms = (time.perf_counter() - load_started) * 1000.0

        first_infer_started = time.perf_counter()
        first_outputs = model.infer([first_tensor])
        first_infer_ms = (time.perf_counter() - first_infer_started) * 1000.0

        first_post_started = time.perf_counter()
        first_people = parse_people(first_outputs, first_meta, args.conf_thres, args.iou_thres)
        first_postprocess_ms = (time.perf_counter() - first_post_started) * 1000.0

        rows = []
        read_values = []
        preprocess_values = []
        infer_values = []
        postprocess_values = []
        total_values = []
        person_counts = []

        total_iters = int(args.frames) + int(args.warmup)
        for index in range(total_iters):
            total_started = time.perf_counter()
            frame, read_ms = read_source_frame(args, cap, static_frame)

            prep_started = time.perf_counter()
            tensor, meta = preprocess(frame, args.input_size)
            preprocess_ms = (time.perf_counter() - prep_started) * 1000.0

            infer_started = time.perf_counter()
            outputs = model.infer([tensor])
            infer_ms = (time.perf_counter() - infer_started) * 1000.0

            post_started = time.perf_counter()
            people = parse_people(outputs, meta, args.conf_thres, args.iou_thres)
            postprocess_ms = (time.perf_counter() - post_started) * 1000.0
            total_ms = (time.perf_counter() - total_started) * 1000.0

            if index < args.warmup:
                continue

            measured_index = index - args.warmup
            read_values.append(read_ms)
            preprocess_values.append(preprocess_ms)
            infer_values.append(infer_ms)
            postprocess_values.append(postprocess_ms)
            total_values.append(total_ms)
            person_counts.append(len(people))
            rows.append(
                {
                    "frame_index": measured_index,
                    "read_ms": "%.3f" % read_ms,
                    "preprocess_ms": "%.3f" % preprocess_ms,
                    "infer_ms": "%.3f" % infer_ms,
                    "postprocess_ms": "%.3f" % postprocess_ms,
                    "total_ms": "%.3f" % total_ms,
                    "person_count": len(people),
                }
            )

        total_stats = stats(total_values)
        report = {
            "model_path": str(model_path),
            "model_size_bytes": int(model_path.stat().st_size),
            "device": int(args.device),
            "source": source,
            "frames": int(args.frames),
            "warmup": int(args.warmup),
            "input_size": int(args.input_size),
            "conf_thres": float(args.conf_thres),
            "iou_thres": float(args.iou_thres),
            "load_model_ms": load_model_ms,
            "first_infer_ms": first_infer_ms,
            "first_postprocess_ms": first_postprocess_ms,
            "input_tensor": input_info,
            "output_tensors": tensor_list_info(first_outputs),
            "first_people_count": len(first_people),
            "first_detections": [detection_to_dict(det) for det in first_people[:20]],
            "steady_ms": {
                "read": stats(read_values),
                "preprocess": stats(preprocess_values),
                "infer": stats(infer_values),
                "postprocess": stats(postprocess_values),
                "total": total_stats,
            },
            "steady_fps": 1000.0 / total_stats["mean"] if total_stats["mean"] > 0.0 else 0.0,
            "person_count": {
                "min": int(min(person_counts)) if person_counts else 0,
                "max": int(max(person_counts)) if person_counts else 0,
                "mean": float(statistics.mean(person_counts)) if person_counts else 0.0,
            },
        }

        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.json_out:
            write_json(args.json_out, report)
        if args.csv_out:
            write_csv(args.csv_out, rows)
    finally:
        if cap is not None:
            cap.release()


def parse_args():
    parser = argparse.ArgumentParser(description="Test yolov8n_int8.om with ais_bench InferSession.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to yolov8n_int8.om.")
    parser.add_argument("--device", type=int, default=0, help="Ascend device id.")
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE, help="YOLO input size.")
    parser.add_argument("--frames", type=int, default=100, help="Measured frames.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup frames excluded from statistics.")
    parser.add_argument("--conf-thres", type=float, default=0.35, help="Person confidence threshold.")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--image", help="Optional image path.")
    parser.add_argument("--camera", type=int, help="Optional camera index.")
    parser.add_argument("--width", type=int, default=640, help="Synthetic frame width.")
    parser.add_argument("--height", type=int, default=480, help="Synthetic frame height.")
    parser.add_argument("--json-out", help="Optional JSON report path.")
    parser.add_argument("--csv-out", help="Optional per-frame CSV path.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
