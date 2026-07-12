#!/usr/bin/env python3
"""
Measure pose InferSession.infer() without camera, postprocess, heart, or expression.

Run on the 310B device:

    cd /home/data/backend_310b
    python3 tools/pose_infer_breakdown.py \
      --frames 300 \
      --warmup 30 \
      --device 0 \
      --json-out outputs/pose_infer_breakdown.json \
      --csv-out outputs/pose_infer_breakdown.csv

By default this script uses a synthetic 640x480 BGR frame and runs the same
preprocessed tensor repeatedly. Pass --image if you want a real frame instead.
Use msprof for operator-level detail inside InferSession.infer().
"""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import cv2
import numpy as np

try:
    from ais_bench.infer.interface import InferSession
except ImportError as exc:
    print("ERROR: ais_bench not available:", exc)
    print("This script must run on the 310B with CANN + ais_bench installed.")
    sys.exit(1)

from camera import preprocess_image
from config import build_config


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
    if isinstance(tensors, (list, tuple)):
        items = list(tensors)
    else:
        items = [tensors]
    details = [tensor_info(item) for item in items]
    total_nbytes = sum(item["nbytes"] for item in details)
    return {
        "count": len(details),
        "total_nbytes": int(total_nbytes),
        "total_mb": float(total_nbytes) / (1024.0 * 1024.0),
        "tensors": details,
    }


def load_frame(args):
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit("could not read image: %s" % args.image)
        return frame, {"kind": "image", "path": args.image, "shape": list(frame.shape)}

    frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    return frame, {"kind": "synthetic_bgr", "width": args.width, "height": args.height}


def write_csv(path, rows):
    out_path = Path(path)
    if out_path.parent:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frame_index", "infer_ms"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print("wrote csv: %s" % out_path)


def write_json(path, payload):
    out_path = Path(path)
    if out_path.parent:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote json: %s" % out_path)


def run(args):
    cfg = build_config()
    if args.pose_model:
        cfg["pose_model_path"] = args.pose_model

    pose_path = Path(cfg.get("pose_model_path") or "")
    if not pose_path.exists():
        raise SystemExit("pose model missing: %s" % pose_path)

    frame, source = load_frame(args)
    pre, scale_ratio, pad_size = preprocess_image(frame, cfg)
    input_info = tensor_info(pre)

    load_started = time.perf_counter()
    model = InferSession(args.device, str(pose_path))
    load_model_ms = (time.perf_counter() - load_started) * 1000.0

    first_started = time.perf_counter()
    first_outputs = model.infer([pre])
    first_infer_ms = (time.perf_counter() - first_started) * 1000.0
    output_info = tensor_list_info(first_outputs)

    rows = []
    values = []
    total_iters = args.frames + args.warmup
    for index in range(total_iters):
        started = time.perf_counter()
        model.infer([pre])
        infer_ms = (time.perf_counter() - started) * 1000.0
        if index >= args.warmup:
            measured_index = index - args.warmup
            values.append(infer_ms)
            rows.append({"frame_index": measured_index, "infer_ms": "%.3f" % infer_ms})

    steady = stats(values)
    steady_fps = 1000.0 / steady["mean"] if steady["mean"] > 0 else 0.0

    report = {
        "pose_model_path": str(pose_path),
        "device": int(args.device),
        "source": source,
        "frames": int(args.frames),
        "warmup": int(args.warmup),
        "load_model_ms": load_model_ms,
        "first_infer_ms": first_infer_ms,
        "steady_infer_ms": steady,
        "steady_fps": steady_fps,
        "infer_input_list_count": 1,
        "pose_input": input_info,
        "pose_output_parse_ready": output_info,
        "preprocess_meta": {
            "scale_ratio": scale_ratio,
            "pad_size": list(pad_size) if isinstance(pad_size, (list, tuple)) else pad_size,
        },
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print()
    print("Read this:")
    print("  - If steady_infer_ms.mean is still about 30 ms, the pose .om/runtime is the bottleneck.")
    print("  - If this is much faster than benchmark.py pose_infer, check runtime contention or input handling.")
    print("  - Use tools/run_msprof.sh for operator and memcpy detail inside InferSession.infer().")

    if args.csv_out:
        write_csv(args.csv_out, rows)
    if args.json_out:
        write_json(args.json_out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=300, help="measured infer calls")
    parser.add_argument("--warmup", type=int, default=30, help="unmeasured warm-up infer calls")
    parser.add_argument("--device", type=int, default=0, help="NPU device id")
    parser.add_argument("--pose-model", default=None, help="override config pose_model_path")
    parser.add_argument("--image", default=None, help="optional image path; default uses a synthetic BGR frame")
    parser.add_argument("--width", type=int, default=640, help="synthetic source width")
    parser.add_argument("--height", type=int, default=480, help="synthetic source height")
    parser.add_argument("--csv-out", default=None)
    parser.add_argument("--json-out", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
