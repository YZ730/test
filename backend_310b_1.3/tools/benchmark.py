#!/usr/bin/env python3
"""
backend_310b1.1/tools/benchmark.py

Per-stage latency microbenchmark for the 310B inference pipeline.
Run on the 310B device (needs CANN + ais_bench installed):

    cd backend_310b1.1
    python3 tools/benchmark.py --frames 200 --camera 0
    # or against a static image (no camera needed):
    python3 tools/benchmark.py --frames 200 --image tools/sample.jpg
    # pose-only detail view:
    python3 tools/benchmark.py --camera 0 --frames 200 --no-heart \
        --no-expression --no-overlay --pose-detail

Stages timed (each per frame, ms):
    capture            cv2.VideoCapture.read()
    pose_preprocess    letterbox + transpose + /255 + BGR2RGB (CPU)
    pose_infer         InferSession.infer([img])  (NPU)
    pose_postprocess   parse_pose_output (NMS + decode)
    heart_total        hand_pose infer + heart judging
    expression_total   face detect + crop + resize + resnet18 infer
    fusion             fuse_interaction
    overlay_draw       debug putText
    jpeg_encode        cv2.imencode(".jpg", ...)
    frame_total        sum of all above

Output:
    - Stdout table with mean/p50/p95/p99/max for each stage
    - Bottleneck summary: NPU% vs CPU%
    - Optional pose tensor detail (--pose-detail)
    - Optional CSV (--report path.csv) with per-frame raw samples
"""

import argparse
import csv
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
except ImportError as e:
    print("ERROR: ais_bench not available:", e)
    print("This benchmark must run on the 310B with CANN + ais_bench installed.")
    sys.exit(1)

from camera import normalize_stride_offset, preprocess_image, should_refresh_on_frame
from config import build_config
from recognizers.action.heart_action_detect import HeartActionDetector
from recognizers.action.pose_utils1 import parse_pose_output
from recognizers.expression.expression_recognizer import (
    ExpressionRecognizer,
    recognize_expression,
)
from recognizers.fusion.interaction_fusion import fuse_interaction


STAGES = [
    "capture",
    "pose_preprocess",
    "pose_infer",
    "pose_postprocess",
    "heart_total",
    "expression_total",
    "fusion",
    "overlay_draw",
    "jpeg_encode",
    "frame_total",
]


def percentile(values, p):
    if not values:
        return 0.0
    return float(np.percentile(values, p))


def fmt_row(stage, samples):
    if not samples:
        return f"{stage:<22} {'-':>6} {'-':>10} {'-':>10} {'-':>10} {'-':>10} {'-':>10}"
    n = len(samples)
    mn = statistics.mean(samples)
    p50 = percentile(samples, 50)
    p95 = percentile(samples, 95)
    p99 = percentile(samples, 99)
    mx = max(samples)
    return f"{stage:<22} {n:>6} {mn:>9.2f}ms {p50:>8.2f}ms {p95:>8.2f}ms {p99:>8.2f}ms {mx:>8.2f}ms"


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


def print_pose_detail_report(samples, pose_detail, args):
    print()
    print("=" * 80)
    print("POSE DETAIL")
    print("-" * 80)

    input_info = pose_detail.get("input") or {}
    output_info = pose_detail.get("output") or {}
    print(
        "pose_input_shape=%s dtype=%s mb=%.3f"
        % (input_info.get("shape", []), input_info.get("dtype", ""), input_info.get("mb", 0.0))
    )
    print(
        "pose_output_parse_ready tensors=%d total_mb=%.3f"
        % (output_info.get("count", 0), output_info.get("total_mb", 0.0))
    )
    for index, item in enumerate(output_info.get("tensors", [])):
        print(
            "  output[%d] shape=%s dtype=%s mb=%.3f"
            % (index, item.get("shape", []), item.get("dtype", ""), item.get("mb", 0.0))
        )

    infer_samples = samples.get("pose_infer", [])
    if infer_samples:
        print(fmt_row("pose_infer_total", infer_samples))

    frame_samples = samples.get("frame_total", [])
    is_pose_only = bool(args.no_heart and args.no_expression and args.no_overlay)
    if frame_samples and is_pose_only:
        total = statistics.mean(frame_samples)
        print("pose_only_fps        = %.2f" % (1000.0 / total if total > 0 else 0.0))
    elif frame_samples:
        print("pose_only_fps        = n/a (use --no-heart --no-expression --no-overlay)")
    print("=" * 80)


def run(args):
    cfg = build_config()

    pose_path = cfg.get("pose_model_path")
    if not pose_path or not Path(pose_path).exists():
        sys.exit(f"pose model missing: {pose_path}")

    print(f"loading pose model: {pose_path}")
    pose_model = InferSession(args.device, str(pose_path))

    heart = None
    if not args.no_heart:
        print("loading heart (hand_pose) detector")
        heart = HeartActionDetector(
            pose_model_path=cfg.get("pose_model_path"),
            hand_model_path=cfg.get("hand_model_path"),
            device_id=args.device,
            load_pose=False,
        )

    expr = None
    if not args.no_expression:
        print("loading expression recognizer")
        expr = ExpressionRecognizer(
            cfg.get("expression_model_path"),
            cfg.get("expression_labels_path"),
            cfg=cfg,
        )

    # Source: static image or camera
    static_img = None
    cap = None
    if args.image:
        static_img = cv2.imread(args.image)
        if static_img is None:
            sys.exit(f"could not read image {args.image}")
        print(f"using static image {args.image} ({static_img.shape})")
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            sys.exit(f"could not open camera {args.camera}")
        # Optional warm-up
        for _ in range(5):
            cap.read()
        print(f"using camera {args.camera}")

    samples = {s: [] for s in STAGES}
    pose_detail = {"input": None, "output": None}

    # Honour stride config from cfg unless --no-stride is passed.
    # CLI flags override config values.
    heart_stride = max(1, args.heart_stride if args.heart_stride is not None
                       else int(cfg.get("heart_stride", 1)))
    expr_stride = max(1, args.expression_stride if args.expression_stride is not None
                      else int(cfg.get("expression_stride", 1)))
    heart_offset = args.heart_stride_offset if args.heart_stride_offset is not None else int(cfg.get("heart_stride_offset", 0))
    expr_offset = args.expression_stride_offset if args.expression_stride_offset is not None else int(cfg.get("expression_stride_offset", 0))
    if args.no_stride:
        heart_stride = 1
        expr_stride = 1
    heart_offset = normalize_stride_offset(heart_stride, heart_offset)
    expr_offset = normalize_stride_offset(expr_stride, expr_offset)
    cached_heart = None
    cached_expr = None
    print(
        f"using strides: heart={heart_stride}@{heart_offset}  "
        f"expression={expr_stride}@{expr_offset}"
    )

    print(f"\nrunning {args.frames} frames (warm-up {args.warmup} extra)...")
    total_iters = args.frames + args.warmup
    for i in range(total_iters):
        recording = i >= args.warmup

        t_frame = time.perf_counter()

        # 1) capture
        t0 = time.perf_counter()
        if cap is None:
            frame = static_img.copy()
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
        if recording:
            samples["capture"].append((time.perf_counter() - t0) * 1000)

        # 2) pose preprocess
        t0 = time.perf_counter()
        pre, sr, ps = preprocess_image(frame, cfg)
        if recording:
            samples["pose_preprocess"].append((time.perf_counter() - t0) * 1000)

        # 3) pose inference (NPU)
        t0 = time.perf_counter()
        pose_outputs = pose_model.infer([pre])
        infer_ms = (time.perf_counter() - t0) * 1000
        out = pose_outputs[0]
        if recording:
            samples["pose_infer"].append(infer_ms)
            if args.pose_detail and pose_detail["input"] is None:
                pose_detail["input"] = tensor_info(pre)
                pose_detail["output"] = tensor_list_info(pose_outputs)

        # 4) pose postprocess
        t0 = time.perf_counter()
        img_pred, kpts = parse_pose_output(out, frame, cfg, sr, ps)
        people = len(kpts)
        if recording:
            samples["pose_postprocess"].append((time.perf_counter() - t0) * 1000)

        # 5) heart (hand_pose infer + judging) — gated by heart_stride.
        # Skipped frames record near-zero (cache lookup only) so the mean
        # reflects production cost, matching what infer_frame_with_vis does.
        if heart is not None:
            t0 = time.perf_counter()
            if should_refresh_on_frame(i, heart_stride, heart_offset):
                try:
                    cached_heart = heart.detect_with_pose(frame, kpts)
                except Exception as exc:
                    print(f"  heart error frame {i}: {exc}")
            # else: reuse cached_heart, near-zero cost.
            if recording:
                samples["heart_total"].append((time.perf_counter() - t0) * 1000)

        # 6) expression — gated by expression_stride.
        if expr is not None:
            t0 = time.perf_counter()
            if should_refresh_on_frame(i, expr_stride, expr_offset):
                try:
                    cached_expr = recognize_expression(frame, expr)
                except Exception as exc:
                    print(f"  expression error frame {i}: {exc}")
            # else: reuse cached_expr, near-zero cost.
            if recording:
                samples["expression_total"].append((time.perf_counter() - t0) * 1000)

        # 7) fusion
        t0 = time.perf_counter()
        source = {
            "wave": {"active": False, "confidence": 0.0},
            "heart": {"active": False, "confidence": 0.0},
            "expression": {"label": "neutral", "confidence": 0.0, "available": False, "face": None},
        }
        fuse_interaction(source, people, cfg)
        if recording:
            samples["fusion"].append((time.perf_counter() - t0) * 1000)

        # 8) overlay draw (representative cost)
        if not args.no_overlay:
            t0 = time.perf_counter()
            cv2.rectangle(img_pred, (10, 10), (640, 60), (0, 0, 0), -1)
            cv2.putText(
                img_pred,
                f"PEOPLE:{people}  FPS:{1000.0/((time.perf_counter()-t_frame)*1000+1e-6):.1f}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 0),
                2,
            )
            if recording:
                samples["overlay_draw"].append((time.perf_counter() - t0) * 1000)

        # 9) jpeg encode
        t0 = time.perf_counter()
        cv2.imencode(".jpg", img_pred)
        if recording:
            samples["jpeg_encode"].append((time.perf_counter() - t0) * 1000)

        if recording:
            samples["frame_total"].append((time.perf_counter() - t_frame) * 1000)

    if cap is not None:
        cap.release()

    # ===== Report =====
    print()
    print("=" * 80)
    print(f"{'stage':<22} {'count':>6} {'mean':>11} {'p50':>10} {'p95':>10} {'p99':>10} {'max':>10}")
    print("-" * 80)
    for stage in STAGES:
        print(fmt_row(stage, samples[stage]))
    print("=" * 80)

    # Bottleneck split
    if samples["frame_total"]:
        total = statistics.mean(samples["frame_total"])
        npu_mean = statistics.mean(samples["pose_infer"]) if samples["pose_infer"] else 0.0
        # Approximate: heart + expression contain both NPU infer and CPU pre/post.
        # We treat those totals as mixed; NPU% here is the lower bound from pose alone.
        cpu_components = (
            (statistics.mean(samples["pose_preprocess"]) if samples["pose_preprocess"] else 0.0)
            + (statistics.mean(samples["pose_postprocess"]) if samples["pose_postprocess"] else 0.0)
            + (statistics.mean(samples["fusion"]) if samples["fusion"] else 0.0)
            + (statistics.mean(samples["overlay_draw"]) if samples["overlay_draw"] else 0.0)
            + (statistics.mean(samples["jpeg_encode"]) if samples["jpeg_encode"] else 0.0)
            + (statistics.mean(samples["capture"]) if samples["capture"] else 0.0)
        )
        mixed = (
            (statistics.mean(samples["heart_total"]) if samples["heart_total"] else 0.0)
            + (statistics.mean(samples["expression_total"]) if samples["expression_total"] else 0.0)
        )
        print()
        print(f"avg frame_total  = {total:7.2f} ms  ({1000.0/total:.1f} fps)")
        print(f"  pose NPU       = {npu_mean:7.2f} ms  ({100 * npu_mean / total:5.1f}%)")
        print(f"  CPU (clear)    = {cpu_components:7.2f} ms  ({100 * cpu_components / total:5.1f}%)")
        print(f"  heart+expr     = {mixed:7.2f} ms  ({100 * mixed / total:5.1f}%)  (mixed NPU+CPU)")
        print()
        # Pointed advice
        if cpu_components > npu_mean and cpu_components > 0:
            print("HINT: CPU stages dominate. Likely wins:")
            print("  - Enable AIPP on the .om (move /255 + BGR2RGB + resize to NPU)")
            print("  - Use DVPP for MJPEG encode if you stream the same frame to many clients")
            print("  - Lower stream_fps or camera resolution")
        else:
            print("HINT: NPU inference dominates. Possible wins:")
            print("  - Quantize pose model (FP16 -> INT8 via ATC --quant)")
            print("  - Skip frames for expression / heart (run them every 2-3 frames)")
            print("  - Consider a smaller pose model variant")

    if args.report:
        report_path = Path(args.report)
        if report_path.parent:
            report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame_index"] + STAGES)
            n = len(samples["frame_total"])
            for i in range(n):
                row = [i]
                for s in STAGES:
                    row.append(f"{samples[s][i]:.3f}" if i < len(samples[s]) else "")
                w.writerow(row)
        print(f"\nwrote csv: {report_path}")

    if args.pose_detail:
        print_pose_detail_report(samples, pose_detail, args)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=int, default=200, help="number of measured frames (default 200)")
    p.add_argument("--warmup", type=int, default=20, help="extra warm-up frames not counted (default 20)")
    p.add_argument("--camera", type=int, default=0, help="camera index (ignored if --image)")
    p.add_argument("--image", help="static image path; if set, replays this image instead of capturing")
    p.add_argument("--device", type=int, default=0, help="NPU device id (default 0)")
    p.add_argument("--no-heart", action="store_true", help="skip heart (hand_pose) detector entirely")
    p.add_argument("--no-expression", action="store_true", help="skip expression recognizer entirely")
    p.add_argument("--no-overlay", action="store_true", help="skip debug overlay drawing")
    p.add_argument("--no-stride", action="store_true",
                   help="force every frame to run heart+expression (disables cfg-driven stride)")
    p.add_argument("--heart-stride", type=int, default=None,
                   help="override cfg.heart_stride; run heart every Nth frame")
    p.add_argument("--expression-stride", type=int, default=None,
                   help="override cfg.expression_stride; run expression every Nth frame")
    p.add_argument("--heart-stride-offset", type=int, default=None,
                   help="override cfg.heart_stride_offset; run heart on this frame phase")
    p.add_argument("--expression-stride-offset", type=int, default=None,
                   help="override cfg.expression_stride_offset; run expression on this frame phase")
    p.add_argument("--pose-detail", action="store_true",
                   help="print pose input/output tensor info and pose-only FPS hints")
    p.add_argument("--report", help="write per-frame CSV here")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
