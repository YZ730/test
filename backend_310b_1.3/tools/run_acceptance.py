#!/usr/bin/env python3
"""
Aggregate acceptance evidence into one PASS/WARN/FAIL report.

This runner consumes generated result files and can also launch lightweight live
probes. Browser-only interaction latency is produced by frontend_pc/interaction_latency.html
and can be passed in with --interaction-json.
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def load_json(path):
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(len(ordered) * p / 100))
    return float(ordered[index])


def stats(values):
    values = [float(value) for value in values if value not in ("", None)]
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def run_command(command, cwd, log_path):
    result = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True)
    Path(log_path).write_text(
        "COMMAND: %s\nEXIT: %s\n\nSTDOUT:\n%s\n\nSTDERR:\n%s\n"
        % (" ".join(command), result.returncode, result.stdout, result.stderr),
        encoding="utf-8",
    )
    return result.returncode


def benchmark_from_csv(path):
    if not path:
        return None
    frame_total = []
    with Path(path).open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = row.get("frame_total")
            if value:
                frame_total.append(float(value))
    latency = stats(frame_total)
    fps = 1000.0 / latency["mean"] if latency["mean"] > 0 else 0.0
    return {"latency_ms": latency, "fps": fps}


def interaction_from_json(path):
    rows = load_json(path) if path else None
    if not rows:
        return None
    if isinstance(rows, dict):
        rows = rows.get("rows") or rows.get("samples") or []
    if not isinstance(rows, list):
        return None
    rows = [row for row in rows if isinstance(row, dict)]
    ok_rows = [row for row in rows if row.get("ok")]
    values = [row.get("visual_start_ms") for row in ok_rows if row.get("visual_start_ms") is not None]
    return {
        "samples": len(rows),
        "ok": len(ok_rows),
        "success_rate": len(ok_rows) / len(rows) if rows else 0.0,
        "visual_start_ms": stats(values),
    }


def add_check(checks, name, passed, value=None, target=None):
    checks.append({
        "name": name,
        "pass": bool(passed),
        "value": value,
        "target": target,
    })


def evaluate(report):
    checks = []
    benchmark = report.get("benchmark")
    if benchmark:
        latency = benchmark["latency_ms"]
        add_check(checks, "fps", benchmark["fps"] >= 15.0, benchmark["fps"], ">=15")
        add_check(checks, "mean_latency", latency["mean"] <= 70.0, latency["mean"], "<=70ms")
        add_check(checks, "p95_latency", latency["p95"] <= 120.0, latency["p95"], "<=120ms")
        add_check(checks, "p99_latency", latency["p99"] <= 150.0, latency["p99"], "<=150ms")

    stability = report.get("stability")
    if stability:
        for endpoint in stability.get("endpoints", []):
            add_check(
                checks,
                "api_success_rate:%s" % endpoint.get("endpoint"),
                endpoint.get("success_rate", 0.0) >= 0.99,
                endpoint.get("success_rate"),
                ">=0.99",
            )

    resources = report.get("resources")
    if resources:
        cpu = resources.get("cpu_percent", {})
        rss = resources.get("rss_mb", {})
        camera = resources.get("camera_read", {})
        if cpu.get("count"):
            add_check(checks, "cpu_mean", cpu.get("mean", 0.0) <= 70.0, cpu.get("mean"), "<=70%")
            add_check(checks, "cpu_peak", cpu.get("max", 0.0) <= 90.0, cpu.get("max"), "<=90%")
        if rss.get("count"):
            add_check(checks, "rss_peak", rss.get("max", 0.0) <= 3072.0, rss.get("max"), "<=3072MB")
        if camera.get("success_rate") is not None:
            add_check(checks, "camera_read_success", camera.get("success_rate", 0.0) >= 0.99, camera.get("success_rate"), ">=0.99")

    interaction = report.get("interaction")
    if interaction:
        visual = interaction.get("visual_start_ms", {})
        add_check(checks, "interaction_success_rate", interaction.get("success_rate", 0.0) >= 0.99, interaction.get("success_rate"), ">=0.99")
        add_check(checks, "interaction_p95", visual.get("p95", 0.0) <= 300.0, visual.get("p95"), "<=300ms")
        add_check(checks, "interaction_p99", visual.get("p99", 0.0) <= 500.0, visual.get("p99"), "<=500ms")

    accuracy = report.get("accuracy")
    if accuracy:
        add_check(checks, "people_accuracy", accuracy["people"]["accuracy"] >= 0.90, accuracy["people"]["accuracy"], ">=0.90")
        add_check(checks, "people_mae", accuracy["people"]["mae"] <= 0.5, accuracy["people"]["mae"], "<=0.5")
        add_check(checks, "wave_f1", accuracy["wave"]["f1"] >= 0.90, accuracy["wave"]["f1"], ">=0.90")
        add_check(checks, "heart_f1", accuracy["heart"]["f1"] >= 0.85, accuracy["heart"]["f1"], ">=0.85")
        add_check(checks, "expression_accuracy", accuracy["expression"]["accuracy"] >= 0.80, accuracy["expression"]["accuracy"], ">=0.80")
        add_check(checks, "expression_macro_f1", accuracy["expression"]["macro_f1"] >= 0.75, accuracy["expression"]["macro_f1"], ">=0.75")

    report["checks"] = checks
    report["pass"] = bool(checks) and all(item["pass"] for item in checks)
    return report


def run(args):
    out_dir = Path(args.output_dir or ("outputs/acceptance/%s" % time.strftime("%Y%m%d_%H%M%S")))
    if not out_dir.is_absolute():
        out_dir = ROOT.parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"output_dir": str(out_dir), "generated_at": time.time()}

    if args.run_stability:
        stability_json = out_dir / "stability.json"
        stability_csv = out_dir / "stability.csv"
        run_command(
            [
                sys.executable,
                "tools/probe_stability.py",
                "--base-url",
                args.base_url,
                "--samples",
                str(args.samples),
                "--json-out",
                str(stability_json),
                "--csv-out",
                str(stability_csv),
            ],
            ROOT,
            out_dir / "stability.log",
        )
        report["stability"] = load_json(stability_json) if stability_json.exists() else None

    if args.run_resources:
        resources_json = out_dir / "resources.json"
        resources_csv = out_dir / "resources.csv"
        command = [
            sys.executable,
            "tools/probe_resources.py",
            "--samples",
            str(args.samples),
            "--json-out",
            str(resources_json),
            "--csv-out",
            str(resources_csv),
        ]
        if args.pid:
            command.extend(["--pid", str(args.pid)])
        if args.health_url:
            command.extend(["--health-url", args.health_url])
        if args.camera is not None:
            command.extend(["--camera", str(args.camera)])
        run_command(command, ROOT, out_dir / "resources.log")
        report["resources"] = load_json(resources_json) if resources_json.exists() else None

    if args.manifest:
        accuracy_json = out_dir / "accuracy.json"
        command = [
            sys.executable,
            "tools/eval_accuracy.py",
            "--manifest",
            str(Path(args.manifest).resolve()),
            "--json-out",
            str(accuracy_json),
        ]
        if args.predictions:
            command.extend(["--predictions", str(Path(args.predictions).resolve())])
        run_command(command, ROOT, out_dir / "accuracy.log")
        report["accuracy"] = load_json(accuracy_json) if accuracy_json.exists() else None

    report["benchmark"] = benchmark_from_csv(args.benchmark_csv)
    report["interaction"] = interaction_from_json(args.interaction_json)
    report["video"] = load_json(args.video_json) if args.video_json else None
    report = evaluate(report)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("wrote summary: %s" % summary_path)
    return 0 if report["pass"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir")
    parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    parser.add_argument("--health-url", default="http://127.0.0.1:5000/health")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--run-stability", action="store_true")
    parser.add_argument("--run-resources", action="store_true")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--benchmark-csv")
    parser.add_argument("--interaction-json")
    parser.add_argument("--video-json")
    parser.add_argument("--manifest")
    parser.add_argument("--predictions")
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
