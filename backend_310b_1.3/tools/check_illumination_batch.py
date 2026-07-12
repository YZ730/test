#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch-check illumination analysis and adaptive preprocessing.

This tool is intentionally separate from the service runtime. It reuses the
same preprocessing classes used by camera.py, then writes a human summary,
per-frame CSV metrics, and side-by-side preview images.
"""

import argparse
import csv
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_CONFIG  # noqa: E402
from preprocessing.adaptive_preprocess import AdaptivePreprocessor  # noqa: E402
from preprocessing.light_quality import LightQualityAnalyzer  # noqa: E402


CSV_FIELDS = [
    "source",
    "frame_index",
    "timestamp_sec",
    "illumination_state",
    "raw_mean_brightness",
    "enhanced_mean_brightness",
    "raw_brightness_std",
    "enhanced_brightness_std",
    "raw_entropy",
    "enhanced_entropy",
    "raw_dark_ratio",
    "enhanced_dark_ratio",
    "raw_overexposed_ratio",
    "enhanced_overexposed_ratio",
    "brightness_in_range",
    "analyze_ms",
    "enhance_ms",
    "total_ms",
    "preview_path",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch illumination/preprocessing acceptance check.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Input image/video file or directory.")
    parser.add_argument("--output", default="./illumination_report", help="Output report directory.")
    parser.add_argument("--sample-every", type=int, default=5, help="Save one preview every N frames.")
    parser.add_argument("--max-frames", type=int, default=300, help="Max frames per video; 0 means unlimited.")
    parser.add_argument("--image-exts", default="jpg,jpeg,png,bmp", help="Comma-separated image extensions.")
    parser.add_argument("--video-exts", default="mp4,avi,mov,mkv", help="Comma-separated video extensions.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit("input path does not exist: %s" % input_path)

    output_dir = Path(args.output)
    preview_dir = output_dir / "previews"
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    image_exts = normalize_exts(args.image_exts)
    video_exts = normalize_exts(args.video_exts)
    sources = discover_sources(input_path, image_exts, video_exts)

    cfg = dict(DEFAULT_CONFIG)
    rows = []
    failures = []
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")

    for source in sources:
        try:
            if source["kind"] == "image":
                process_image(source["path"], cfg, args, output_dir, preview_dir, rows, failures)
            else:
                process_video(source["path"], cfg, args, output_dir, preview_dir, rows, failures)
        except Exception as exc:
            failures.append("%s: %s:%s" % (source["path"], exc.__class__.__name__, exc))

    metrics_path = output_dir / "metrics.csv"
    write_metrics(metrics_path, rows)

    summary_path = output_dir / "summary.txt"
    write_summary(
        summary_path=summary_path,
        rows=rows,
        failures=failures,
        started_at=started_at,
        input_path=input_path,
        output_dir=output_dir,
        source_count=len(sources),
        cfg=cfg,
    )

    print("wrote summary: %s" % summary_path)
    print("wrote metrics: %s" % metrics_path)
    print("wrote previews: %s" % preview_dir)
    if failures:
        print("failures: %d" % len(failures))
    return 0 if rows else 1


def normalize_exts(raw):
    return {("." + item.strip().lower().lstrip(".")) for item in str(raw or "").split(",") if item.strip()}


def discover_sources(input_path, image_exts, video_exts):
    if input_path.is_file():
        kind = classify_file(input_path, image_exts, video_exts)
        if kind is None:
            raise SystemExit("unsupported input file extension: %s" % input_path)
        return [{"kind": kind, "path": input_path}]

    sources = []
    for path in sorted(item for item in input_path.rglob("*") if item.is_file()):
        kind = classify_file(path, image_exts, video_exts)
        if kind:
            sources.append({"kind": kind, "path": path})
    if not sources:
        raise SystemExit("no supported image/video files found under: %s" % input_path)
    return sources


def classify_file(path, image_exts, video_exts):
    ext = path.suffix.lower()
    if ext in image_exts:
        return "image"
    if ext in video_exts:
        return "video"
    return None


def process_image(path, cfg, args, output_dir, preview_dir, rows, failures):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        failures.append("%s: image_read_failed" % path)
        rows.append(error_row(path, 1, 0.0, "image_read_failed"))
        return

    analyzer = LightQualityAnalyzer(cfg)
    preprocessor = AdaptivePreprocessor(cfg)
    row, enhanced = process_frame(
        frame=frame,
        frame_index=1,
        timestamp_sec=0.0,
        source_name=str(path),
        analyzer=analyzer,
        preprocessor=preprocessor,
        cfg=cfg,
    )
    if not row.get("error"):
        row["preview_path"] = save_preview(path, 1, frame, enhanced, output_dir, preview_dir)
    rows.append(row)


def process_video(path, cfg, args, output_dir, preview_dir, rows, failures):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        failures.append("%s: video_open_failed" % path)
        rows.append(error_row(path, 0, 0.0, "video_open_failed"))
        cap.release()
        return

    analyzer = LightQualityAnalyzer(cfg)
    preprocessor = AdaptivePreprocessor(cfg)
    max_frames = max(0, int(args.max_frames))
    sample_every = max(1, int(args.sample_every))
    frame_index = 0

    try:
        while True:
            if max_frames and frame_index >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_index += 1
            timestamp_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            row, enhanced = process_frame(
                frame=frame,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                source_name=str(path),
                analyzer=analyzer,
                preprocessor=preprocessor,
                cfg=cfg,
            )
            if not row.get("error") and frame_index % sample_every == 0:
                row["preview_path"] = save_preview(path, frame_index, frame, enhanced, output_dir, preview_dir)
            rows.append(row)
    finally:
        cap.release()

    if frame_index == 0:
        failures.append("%s: no_valid_frames" % path)
        rows.append(error_row(path, 0, 0.0, "no_valid_frames"))


def process_frame(frame, frame_index, timestamp_sec, source_name, analyzer, preprocessor, cfg):
    total_started = time.perf_counter()
    row = base_row(source_name, frame_index, timestamp_sec)
    enhanced = frame
    try:
        raw_metrics = frame_metrics(frame, cfg)
        analyze_started = time.perf_counter()
        light_state = analyzer.analyze(frame)
        analyze_ms = elapsed_ms(analyze_started)

        enhance_started = time.perf_counter()
        enhanced = preprocessor.process(frame, light_state)
        enhance_ms = elapsed_ms(enhance_started)
        enhanced_metrics = frame_metrics(enhanced, cfg)

        row.update({
            "illumination_state": normalize_state(light_state.get("state", "normal")),
            "raw_mean_brightness": fmt(raw_metrics["mean"]),
            "enhanced_mean_brightness": fmt(enhanced_metrics["mean"]),
            "raw_brightness_std": fmt(raw_metrics["std"]),
            "enhanced_brightness_std": fmt(enhanced_metrics["std"]),
            "raw_entropy": fmt(raw_metrics["entropy"]),
            "enhanced_entropy": fmt(enhanced_metrics["entropy"]),
            "raw_dark_ratio": fmt(raw_metrics["dark_ratio"]),
            "enhanced_dark_ratio": fmt(enhanced_metrics["dark_ratio"]),
            "raw_overexposed_ratio": fmt(raw_metrics["over_ratio"]),
            "enhanced_overexposed_ratio": fmt(enhanced_metrics["over_ratio"]),
            "brightness_in_range": str(brightness_in_range(enhanced_metrics["mean"], cfg)).lower(),
            "analyze_ms": fmt(analyze_ms),
            "enhance_ms": fmt(enhance_ms),
            "total_ms": fmt(elapsed_ms(total_started)),
        })
    except Exception as exc:
        row["error"] = "%s:%s" % (exc.__class__.__name__, exc)
        row["total_ms"] = fmt(elapsed_ms(total_started))
    return row, enhanced


def frame_metrics(frame, cfg):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark_threshold = int(cfg.get("illum_dark_pixel_val", 15))
    over_threshold = int(cfg.get("illum_over_pixel_val", 240))
    total = float(gray.size or 1)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / max(float(hist.sum()), 1.0)
    nonzero = prob[prob > 0]
    entropy = float(-(nonzero * np.log2(nonzero)).sum())
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "entropy": entropy,
        "dark_ratio": float(np.count_nonzero(gray < dark_threshold) / total),
        "over_ratio": float(np.count_nonzero(gray > over_threshold) / total),
    }


def brightness_in_range(mean_brightness, cfg):
    return (
        float(cfg.get("illum_dark_thresh", 80)) <= float(mean_brightness) <=
        float(cfg.get("illum_bright_thresh", 180))
    )


def save_preview(source_path, frame_index, raw, enhanced, output_dir, preview_dir):
    raw_view, enhanced_view = resize_pair(raw, enhanced)
    combined = np.hstack([raw_view, enhanced_view])
    label(combined, "raw", (12, 28))
    label(combined, "preprocessed", (raw_view.shape[1] + 12, 28))
    filename = "%s_frame_%06d.jpg" % (safe_stem(source_path), int(frame_index))
    out_path = preview_dir / filename
    cv2.imwrite(str(out_path), combined, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    try:
        return str(out_path.relative_to(output_dir))
    except ValueError:
        return str(out_path)


def resize_pair(raw, enhanced):
    target_h = min(360, int(raw.shape[0]))
    if target_h <= 0:
        target_h = 360
    def resize(frame):
        h, w = frame.shape[:2]
        if h == target_h:
            return frame.copy()
        target_w = max(1, int(round(w * (target_h / float(h)))))
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    left = resize(raw)
    right = resize(enhanced)
    if left.shape[0] != right.shape[0]:
        target_h2 = min(left.shape[0], right.shape[0])
        left = cv2.resize(left, (left.shape[1], target_h2), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, (right.shape[1], target_h2), interpolation=cv2.INTER_AREA)
    return left, right


def label(image, text, org):
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)


def safe_stem(path):
    stem = Path(path).stem
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem) or "source"


def base_row(source_name, frame_index, timestamp_sec):
    return {
        "source": source_name,
        "frame_index": int(frame_index),
        "timestamp_sec": fmt(timestamp_sec),
        "illumination_state": "",
        "raw_mean_brightness": "",
        "enhanced_mean_brightness": "",
        "raw_brightness_std": "",
        "enhanced_brightness_std": "",
        "raw_entropy": "",
        "enhanced_entropy": "",
        "raw_dark_ratio": "",
        "enhanced_dark_ratio": "",
        "raw_overexposed_ratio": "",
        "enhanced_overexposed_ratio": "",
        "brightness_in_range": "",
        "analyze_ms": "",
        "enhance_ms": "",
        "total_ms": "",
        "preview_path": "",
        "error": "",
    }


def error_row(source_name, frame_index, timestamp_sec, error):
    row = base_row(str(source_name), frame_index, timestamp_sec)
    row["error"] = error
    return row


def write_metrics(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary(summary_path, rows, failures, started_at, input_path, output_dir, source_count, cfg):
    valid_rows = [row for row in rows if not row.get("error")]
    by_source = defaultdict(list)
    for row in valid_rows:
        by_source[row["source"]].append(row)

    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write("310B illumination batch acceptance report\n")
        fp.write("=========================================\n\n")
        fp.write("Overall\n")
        fp.write("-------\n")
        fp.write("test_time: %s\n" % started_at)
        fp.write("input_path: %s\n" % input_path)
        fp.write("output_path: %s\n" % output_dir)
        fp.write("source_count: %d\n" % int(source_count))
        fp.write("valid_frame_count: %d\n\n" % len(valid_rows))

        fp.write("Preprocessing\n")
        fp.write("-------------\n")
        fp.write("analyzer = %s\n" % LightQualityAnalyzer.__name__)
        fp.write("preprocessor = %s\n" % AdaptivePreprocessor.__name__)
        fp.write("brightness_min = %s\n" % cfg.get("illum_dark_thresh", 80))
        fp.write("brightness_max = %s\n" % cfg.get("illum_bright_thresh", 180))
        fp.write("dark_threshold = %s\n" % cfg.get("illum_dark_pixel_val", 15))
        fp.write("overexposed_threshold = %s\n\n" % cfg.get("illum_over_pixel_val", 240))

        fp.write("Sources\n")
        fp.write("-------\n")
        if by_source:
            for source, source_rows in sorted(by_source.items()):
                write_source_summary(fp, source, source_rows)
        else:
            fp.write("no valid sources\n\n")

        fp.write("Failures\n")
        fp.write("--------\n")
        if failures:
            for failure in failures:
                fp.write("- %s\n" % failure)
        else:
            fp.write("none\n")
        frame_errors = [row for row in rows if row.get("error")]
        if frame_errors:
            fp.write("\nFrame errors\n")
            for row in frame_errors[:100]:
                fp.write("- %s frame=%s error=%s\n" % (row.get("source"), row.get("frame_index"), row.get("error")))
            if len(frame_errors) > 100:
                fp.write("- ... %d more\n" % (len(frame_errors) - 100))
        fp.write("\n")

        fp.write("Conclusion\n")
        fp.write("----------\n")
        fp.write(conclusion(rows, failures))
        fp.write("\n")


def write_source_summary(fp, source, rows):
    states = Counter(row.get("illumination_state", "") for row in rows)
    fp.write("source: %s\n" % source)
    fp.write("valid_frames: %d\n" % len(rows))
    fp.write("state_distribution: %s\n" % dict(states))
    fp.write("avg_raw_brightness: %s\n" % avg_field(rows, "raw_mean_brightness"))
    fp.write("avg_enhanced_brightness: %s\n" % avg_field(rows, "enhanced_mean_brightness"))
    fp.write("avg_raw_brightness_std: %s\n" % avg_field(rows, "raw_brightness_std"))
    fp.write("avg_enhanced_brightness_std: %s\n" % avg_field(rows, "enhanced_brightness_std"))
    fp.write("avg_raw_entropy: %s\n" % avg_field(rows, "raw_entropy"))
    fp.write("avg_enhanced_entropy: %s\n" % avg_field(rows, "enhanced_entropy"))
    fp.write("avg_dark_ratio: %s\n" % avg_field(rows, "raw_dark_ratio"))
    fp.write("avg_overexposed_ratio: %s\n" % avg_field(rows, "raw_overexposed_ratio"))
    fp.write("brightness_in_range_ratio: %s\n" % bool_ratio(rows, "brightness_in_range"))
    fp.write("analyze_ms_avg/max: %s / %s\n" % (avg_field(rows, "analyze_ms"), max_field(rows, "analyze_ms")))
    fp.write("enhance_ms_avg/max: %s / %s\n" % (avg_field(rows, "enhance_ms"), max_field(rows, "enhance_ms")))
    fp.write("total_ms_avg/max: %s / %s\n\n" % (avg_field(rows, "total_ms"), max_field(rows, "total_ms")))


def conclusion(rows, failures):
    valid_rows = [row for row in rows if not row.get("error")]
    if not valid_rows:
        return "FAIL: no valid frames/images were processed."
    if failures or any(row.get("error") for row in rows):
        return "WARN: some inputs or frames failed; inspect Failures and metrics.csv error column."
    in_range_ratio = bool_ratio_value(valid_rows, "brightness_in_range")
    total_avg = numeric_avg(valid_rows, "total_ms")
    states = Counter(row.get("illumination_state", "") for row in valid_rows)
    abnormal_ratio = float(states.get("dark", 0) + states.get("backlight", 0)) / float(len(valid_rows))
    if abnormal_ratio > 0.5 or in_range_ratio < 0.5 or total_avg > 50.0:
        return "WARN: samples are processable, but lighting distribution or runtime needs attention."
    return "PASS: all samples are processable, runtime is stable, and brightness range looks acceptable."


def avg_field(rows, field):
    value = numeric_avg(rows, field)
    return "n/a" if value is None else fmt(value)


def max_field(rows, field):
    values = numeric_values(rows, field)
    return "n/a" if not values else fmt(max(values))


def bool_ratio(rows, field):
    value = bool_ratio_value(rows, field)
    return "n/a" if value is None else fmt(value)


def bool_ratio_value(rows, field):
    values = [str(row.get(field, "")).lower() for row in rows if str(row.get(field, ""))]
    if not values:
        return None
    return float(sum(1 for value in values if value == "true")) / float(len(values))


def numeric_avg(rows, field):
    values = numeric_values(rows, field)
    if not values:
        return None
    return float(statistics.mean(values))


def numeric_values(rows, field):
    values = []
    for row in rows:
        try:
            value = float(row.get(field))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def normalize_state(state):
    state = str(state or "normal").lower()
    return state if state in ("normal", "dark", "bright", "backlight") else "normal"


def elapsed_ms(started):
    return (time.perf_counter() - started) * 1000.0


def fmt(value):
    try:
        return "%.4f" % float(value)
    except (TypeError, ValueError):
        return ""


if __name__ == "__main__":
    raise SystemExit(main())
