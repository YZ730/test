#!/usr/bin/env python3
"""
backend_310b1.1/tools/expression_breakdown.py

Drill into expression_total to see which inner step is slow. Run on the 310B:

    cd backend_310b1.1
    python3 tools/expression_breakdown.py --frames 200 --camera 0

Stages (per frame, ms):
    haar_face_detect      cv2.CascadeClassifier.detectMultiScale (CPU, full frame scan)
    crop_face             expand box with padding + slice (CPU, cheap)
    preprocess_tencrop    BGR2GRAY + resize 48x48 + TenCrop assembly (CPU)
    resnet18_infer        InferSession.infer with batch=10 (NPU)
    parse_softmax         output reshape + softmax + argmax (CPU)
    expression_total      sum of the above

This is what's inside ExpressionRecognizer.recognize() in
recognizers/expression/expression_recognizer.py.
"""

import argparse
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
    sys.exit(1)

from config import build_config
from recognizers.expression.expression_utils import (
    EXPRESSION_LABELS,
    crop_face_for_expression,
    detect_largest_face,
    load_face_detector,
    parse_expression_output,
    preprocess_expression_face,
)
from recognizers.expression.face_detector_npu import (
    NpuFaceDetectorRuntimeError,
    try_load_npu_face_detector,
)


STAGES = [
    "face_detect",          # was "haar_face_detect" — now generic; backend chosen by --face-detector
    "crop_face",
    "preprocess_tencrop",
    "resnet18_infer",
    "parse_softmax",
    "expression_total",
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


def run(args):
    cfg = build_config()

    expr_path = cfg.get("expression_model_path")
    if not expr_path or not Path(expr_path).exists():
        sys.exit(f"expression model missing: {expr_path}")

    backend = args.face_detector
    npu_detector = None
    haar_detector = None
    if backend in ("npu", "auto"):
        npu_detector = try_load_npu_face_detector(cfg)
        if npu_detector is not None:
            print(f"loaded NPU face detector: {cfg.get('_npu_face_path', '')}")
        elif backend == "npu":
            sys.exit("failed to load NPU face detector: %s"
                     % cfg.get("_npu_face_status", "unknown"))
        else:
            print(f"NPU face detector unavailable ({cfg.get('_npu_face_status', 'n/a')}); will try Haar")
    if npu_detector is None:
        print(f"loading face detector (Haar cascade)")
        haar_detector = load_face_detector(cfg)
        if haar_detector is None:
            sys.exit("failed to load Haar cascade — check cv2 install")

    print(f"loading expression model: {expr_path}")
    model = InferSession(args.device, str(expr_path))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"could not open camera {args.camera}")
    for _ in range(5):
        cap.read()  # warm-up
    print(f"using camera {args.camera}")

    samples = {s: [] for s in STAGES}
    no_face_count = 0

    print(f"\nrunning {args.frames} frames (warm-up {args.warmup} extra)...")
    total_iters = args.frames + args.warmup
    for i in range(total_iters):
        recording = i >= args.warmup

        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        t_total = time.perf_counter()

        # 1) face detection (NPU if available, else Haar)
        t0 = time.perf_counter()
        if npu_detector is not None:
            try:
                face_box = npu_detector.detect_largest_face(frame, cfg)
            except NpuFaceDetectorRuntimeError as exc:
                if backend == "npu":
                    sys.exit(_npu_runtime_exit_message(cfg, exc))
                print("[face-detector] NPU runtime failed; falling back to Haar: %s" % exc)
                cfg["_npu_face_disabled_after_runtime_failure"] = True
                npu_detector = None
                backend = "haar"
                if haar_detector is None:
                    print("loading face detector (Haar cascade)")
                    haar_detector = load_face_detector(cfg)
                    if haar_detector is None:
                        sys.exit("failed to load Haar cascade after NPU runtime failure")
                face_box = detect_largest_face(frame, cfg, haar_detector)
        else:
            face_box = detect_largest_face(frame, cfg, haar_detector)
        if recording:
            samples["face_detect"].append((time.perf_counter() - t0) * 1000)
        if face_box is None:
            if recording:
                no_face_count += 1
                samples["expression_total"].append((time.perf_counter() - t_total) * 1000)
            continue

        # 2) crop face (with padding)
        t0 = time.perf_counter()
        face_roi = crop_face_for_expression(frame, face_box, cfg)
        if recording:
            samples["crop_face"].append((time.perf_counter() - t0) * 1000)
        if face_roi is None:
            continue

        # 3) preprocess (BGR2GRAY + resize + TenCrop)
        t0 = time.perf_counter()
        blob = preprocess_expression_face(face_roi, cfg)
        if recording:
            samples["preprocess_tencrop"].append((time.perf_counter() - t0) * 1000)
        if blob is None:
            continue

        # 4) resnet18 inference (NPU, batch=10 due to TenCrop)
        t0 = time.perf_counter()
        try:
            output = model.infer([blob])[0]
        except Exception as exc:
            print(f"  infer error frame {i}: {exc}")
            continue
        if recording:
            samples["resnet18_infer"].append((time.perf_counter() - t0) * 1000)

        # 5) softmax + argmax + label lookup
        t0 = time.perf_counter()
        parse_expression_output(output, cfg)
        if recording:
            samples["parse_softmax"].append((time.perf_counter() - t0) * 1000)

        if recording:
            samples["expression_total"].append((time.perf_counter() - t_total) * 1000)

    cap.release()

    print()
    print("=" * 80)
    print(f"{'stage':<22} {'count':>6} {'mean':>11} {'p50':>10} {'p95':>10} {'p99':>10} {'max':>10}")
    print("-" * 80)
    for stage in STAGES:
        print(fmt_row(stage, samples[stage]))
    print("=" * 80)

    if samples["expression_total"]:
        total = statistics.mean(samples["expression_total"])
        haar = statistics.mean(samples["face_detect"]) if samples["face_detect"] else 0.0
        crop = statistics.mean(samples["crop_face"]) if samples["crop_face"] else 0.0
        pre = statistics.mean(samples["preprocess_tencrop"]) if samples["preprocess_tencrop"] else 0.0
        infer = statistics.mean(samples["resnet18_infer"]) if samples["resnet18_infer"] else 0.0
        parse_ = statistics.mean(samples["parse_softmax"]) if samples["parse_softmax"] else 0.0

        backend_label = "NPU" if npu_detector is not None else "Haar"
        print()
        print(f"avg expression_total = {total:.2f} ms  (face detector backend: {backend_label})")
        if total > 0:
            print(f"  face_detect ({backend_label:<4}) {haar:6.2f} ms  ({100 * haar / total:5.1f}%)")
            print(f"  crop_face            {crop:6.2f} ms  ({100 * crop / total:5.1f}%)")
            print(f"  preprocess_tencrop   {pre:6.2f} ms  ({100 * pre / total:5.1f}%)")
            print(f"  resnet18_infer       {infer:6.2f} ms  ({100 * infer / total:5.1f}%)")
            print(f"  parse_softmax        {parse_:6.2f} ms  ({100 * parse_ / total:5.1f}%)")

        print()
        print(f"frames with no detected face: {no_face_count} / {args.frames}")
        print()
        print("HINTS:")
        if backend_label == "Haar" and haar > total * 0.4:
            print("  ! Haar dominates. Convert UltraFace to .om and rerun with --face-detector npu:")
            print("      bash tools/convert_face_model.sh")
            print("      python3 tools/expression_breakdown.py --face-detector npu")
        if infer > total * 0.4:
            print("  ! resnet18 inference is heavy. preprocess uses TenCrop (batch=10).")
            print("    Drop to batch=1 (centre crop only) for ~10x speedup, -1-2% accuracy.")
        if pre > 5:
            print("  - TenCrop assembly inflates preprocess; dropping it removes both.")
        print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--face-detector", choices=("auto", "npu", "haar"), default="auto",
                   help="Which face detector to benchmark. 'auto' tries NPU then falls back to Haar.")
    args = p.parse_args()
    run(args)


def _npu_runtime_exit_message(cfg, exc):
    detail = str(exc)
    if getattr(exc, "input_mismatch", False):
        return (
            "NPU face detector input format mismatch. "
            "Current .om input expectation does not match face_aipp_enabled=%s. "
            "Run 'bash tools/check_aipp.sh' and confirm whether face_detect_ultraface.om "
            "expects AIPP uint8 HWC or CPU-preprocessed float32 NCHW. "
            "detail=%s"
        ) % (cfg.get("face_aipp_enabled"), detail)
    return "NPU face detector runtime failure: %s" % detail


if __name__ == "__main__":
    main()
