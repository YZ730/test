#!/usr/bin/env python3
"""
Probe CPU, memory, camera read, and health-exposed stream counters.

Examples:
    python3 tools/probe_resources.py --pid 1234 --health-url http://127.0.0.1:5000/health --samples 300
    python3 tools/probe_resources.py --camera 0 --samples 200 --csv-out outputs/camera_read.csv
"""

import argparse
import csv
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(len(ordered) * p / 100))
    return float(ordered[index])


def stats(values):
    values = [float(value) for value in values if value is not None]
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


def read_proc_stat_total():
    try:
        parts = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
        return sum(float(part) for part in parts)
    except Exception:
        return None


def read_process_cpu_ticks(pid):
    try:
        text = Path("/proc/%d/stat" % pid).read_text(encoding="utf-8")
        # The command name is wrapped in parentheses and may contain spaces.
        after = text.rsplit(")", 1)[1].strip().split()
        utime = float(after[11])
        stime = float(after[12])
        return utime + stime
    except Exception:
        return None


def read_process_rss_mb(pid):
    try:
        statm = Path("/proc/%d/statm" % pid).read_text(encoding="utf-8").split()
        pages = float(statm[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except Exception:
        return None


def fetch_health(url, timeout):
    if not url:
        return {}
    try:
        req = urllib.request.Request(url, headers={"Cache-Control": "no-store", "User-Agent": "probe_resources/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return {}


def open_camera(index):
    try:
        import cv2
    except Exception as exc:
        raise SystemExit("cv2 unavailable: %s" % exc)
    cap = cv2.VideoCapture(index)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    if not cap.isOpened():
        raise SystemExit("could not open camera %s" % index)
    return cap


def read_camera(cap):
    started = time.perf_counter()
    ok, frame = cap.read()
    read_ms = (time.perf_counter() - started) * 1000.0
    shape = ""
    if ok and frame is not None:
        shape = "%dx%dx%d" % (frame.shape[1], frame.shape[0], frame.shape[2] if len(frame.shape) > 2 else 1)
    return ok and frame is not None, read_ms, shape


def flatten_health_camera(payload):
    camera = payload.get("camera", {}) if isinstance(payload, dict) else {}
    perf = payload.get("performance", {}) if isinstance(payload, dict) else {}
    return {
        "health_camera_level": camera.get("level", ""),
        "health_camera_opened": camera.get("opened", ""),
        "health_capture_seq": camera.get("capture_seq", ""),
        "health_inference_seq": camera.get("inference_seq", ""),
        "health_capture_fps": camera.get("capture_fps", ""),
        "health_inference_fps": perf.get("fps", ""),
        "health_estimated_drop_rate": camera.get("estimated_drop_rate", ""),
        "health_read_ms": camera.get("latest_read_ms", ""),
    }


def summarize(rows):
    camera_rows = [row for row in rows if row.get("camera_read_ok") != ""]
    read_total = len(camera_rows)
    read_ok = sum(1 for row in camera_rows if row.get("camera_read_ok") is True)
    cpu_values = [row.get("cpu_percent") for row in rows]
    rss_values = [row.get("rss_mb") for row in rows]
    read_values = [row.get("camera_read_ms") for row in camera_rows if row.get("camera_read_ok") is True]
    interval_values = [row.get("camera_interval_ms") for row in camera_rows if row.get("camera_interval_ms") is not None]
    health_drop_rates = [
        row.get("health_estimated_drop_rate")
        for row in rows
        if isinstance(row.get("health_estimated_drop_rate"), (int, float))
    ]
    return {
        "samples": len(rows),
        "cpu_percent": stats(cpu_values),
        "rss_mb": stats(rss_values),
        "camera_read": {
            "samples": read_total,
            "ok": read_ok,
            "success_rate": read_ok / read_total if read_total else None,
            "read_ms": stats(read_values),
            "interval_ms": stats(interval_values),
        },
        "health_estimated_drop_rate": stats(health_drop_rates),
    }


def write_csv(path, rows):
    fieldnames = [
        "sample_index",
        "ts",
        "cpu_percent",
        "rss_mb",
        "camera_read_ok",
        "camera_read_ms",
        "camera_interval_ms",
        "camera_shape",
        "health_camera_level",
        "health_camera_opened",
        "health_capture_seq",
        "health_inference_seq",
        "health_capture_fps",
        "health_inference_fps",
        "health_estimated_drop_rate",
        "health_read_ms",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def run(args):
    cap = open_camera(args.camera) if args.camera is not None else None
    previous_camera_at = None
    previous_proc_ticks = read_process_cpu_ticks(args.pid) if args.pid else None
    previous_total_ticks = read_proc_stat_total() if args.pid else None
    rows = []

    try:
        for index in range(args.samples):
            row = {"sample_index": index, "ts": time.time()}
            if args.pid:
                current_proc_ticks = read_process_cpu_ticks(args.pid)
                current_total_ticks = read_proc_stat_total()
                row["rss_mb"] = read_process_rss_mb(args.pid)
                row["cpu_percent"] = None
                if (
                    previous_proc_ticks is not None
                    and previous_total_ticks is not None
                    and current_proc_ticks is not None
                    and current_total_ticks is not None
                    and current_total_ticks > previous_total_ticks
                ):
                    cpu_count = os.cpu_count() or 1
                    row["cpu_percent"] = (
                        (current_proc_ticks - previous_proc_ticks)
                        / (current_total_ticks - previous_total_ticks)
                        * 100.0
                        * cpu_count
                    )
                previous_proc_ticks = current_proc_ticks
                previous_total_ticks = current_total_ticks

            if cap is not None:
                now = time.perf_counter()
                ok, read_ms, shape = read_camera(cap)
                row["camera_read_ok"] = ok
                row["camera_read_ms"] = read_ms
                row["camera_shape"] = shape
                row["camera_interval_ms"] = ((now - previous_camera_at) * 1000.0) if previous_camera_at else None
                previous_camera_at = now
            else:
                row["camera_read_ok"] = ""

            row.update(flatten_health_camera(fetch_health(args.health_url, args.timeout)))
            rows.append(row)
            if args.interval > 0 and index < args.samples - 1:
                time.sleep(args.interval)
    finally:
        if cap is not None:
            cap.release()

    summary = summarize(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.csv_out:
        write_csv(args.csv_out, rows)
        print("wrote csv: %s" % args.csv_out)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote json: %s" % args.json_out)

    failed = False
    cpu_mean = summary["cpu_percent"]["mean"]
    cpu_peak = summary["cpu_percent"]["max"]
    rss_peak = summary["rss_mb"]["max"]
    camera_success = summary["camera_read"]["success_rate"]
    if summary["cpu_percent"]["count"] and (cpu_mean > args.max_cpu_mean or cpu_peak > args.max_cpu_peak):
        failed = True
    if summary["rss_mb"]["count"] and rss_peak > args.max_rss_mb:
        failed = True
    if camera_success is not None and camera_success < args.min_camera_success_rate:
        failed = True
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pid", type=int, help="Backend process PID to sample from /proc.")
    parser.add_argument("--health-url", default="")
    parser.add_argument("--camera", type=int, default=None, help="Open a camera directly and measure cv2.VideoCapture.read().")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=2.5)
    parser.add_argument("--max-cpu-mean", type=float, default=70.0)
    parser.add_argument("--max-cpu-peak", type=float, default=90.0)
    parser.add_argument("--max-rss-mb", type=float, default=3072.0)
    parser.add_argument("--min-camera-success-rate", type=float, default=0.99)
    parser.add_argument("--csv-out")
    parser.add_argument("--json-out")
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
