#!/usr/bin/env python3
"""
Probe backend API stability over time.

Examples:
    python3 tools/probe_stability.py --base-url http://127.0.0.1:5000 --samples 300
    python3 tools/probe_stability.py --base-url http://192.168.137.100:5000 --json-out outputs/stability.json
"""

import argparse
import csv
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_ENDPOINTS = ("/api/action", "/health", "/api/safety")


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(len(ordered) * p / 100))
    return float(ordered[index])


def summarize_latency(samples):
    values = [sample["latency_ms"] for sample in samples if sample.get("ok")]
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


def validate_payload(endpoint, payload):
    if not isinstance(payload, dict):
        return "payload_not_object"
    if endpoint == "/api/action":
        required = ("status", "action", "confidence", "id", "ts", "people")
        missing = [key for key in required if key not in payload]
        if missing:
            return "missing:" + ",".join(missing)
        if payload.get("status") != "ok":
            return "status_not_ok"
        return ""
    if endpoint == "/health":
        required = ("status", "service", "models", "action")
        missing = [key for key in required if key not in payload]
        if missing:
            return "missing:" + ",".join(missing)
        return ""
    if endpoint == "/api/safety":
        required = ("levels", "people_count", "people_count_valid", "people_count_status", "violation", "camera_count", "cameras", "updated_at")
        missing = [key for key in required if key not in payload]
        if missing:
            return "missing:" + ",".join(missing)
        return ""
    return ""


def fetch_json(url, timeout):
    started = time.perf_counter()
    req = urllib.request.Request(url, headers={"Cache-Control": "no-store", "User-Agent": "probe_stability/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read()
            latency_ms = (time.perf_counter() - started) * 1000.0
            payload = json.loads(body.decode("utf-8"))
            return {
                "http_status": int(response.status),
                "latency_ms": latency_ms,
                "bytes": len(body),
                "payload": payload,
                "error": "",
            }
    except urllib.error.HTTPError as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        return {"http_status": int(exc.code), "latency_ms": latency_ms, "bytes": 0, "payload": None, "error": "http_error"}
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        return {
            "http_status": 0,
            "latency_ms": latency_ms,
            "bytes": 0,
            "payload": None,
            "error": "%s:%s" % (exc.__class__.__name__, exc),
        }


def endpoint_summary(endpoint, samples):
    total = len(samples)
    ok = sum(1 for sample in samples if sample.get("ok"))
    structure_errors = sum(1 for sample in samples if sample.get("structure_error"))
    http_errors = sum(1 for sample in samples if sample.get("http_status", 0) < 200 or sample.get("http_status", 0) >= 300)
    success_rate = ok / total if total else 0.0
    return {
        "endpoint": endpoint,
        "samples": total,
        "ok": ok,
        "success_rate": success_rate,
        "http_errors": http_errors,
        "structure_errors": structure_errors,
        "latency": summarize_latency(samples),
    }


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_index",
                "endpoint",
                "ok",
                "http_status",
                "latency_ms",
                "bytes",
                "structure_error",
                "error",
                "action",
                "people",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in writer.fieldnames})


def run(args):
    base = args.base_url.rstrip("/")
    endpoints = [item.strip() for item in args.endpoints.split(",") if item.strip()]
    rows = []
    by_endpoint = {endpoint: [] for endpoint in endpoints}

    for index in range(args.samples):
        for endpoint in endpoints:
            url = base + endpoint
            result = fetch_json(url, args.timeout)
            payload = result.pop("payload", None)
            structure_error = "" if result["error"] else validate_payload(endpoint, payload)
            ok = (
                not result["error"]
                and 200 <= result["http_status"] < 300
                and not structure_error
            )
            row = {
                "sample_index": index,
                "endpoint": endpoint,
                "ok": ok,
                "structure_error": structure_error,
                "action": payload.get("action") if isinstance(payload, dict) else "",
                "people": payload.get("people") if isinstance(payload, dict) else "",
                **result,
            }
            rows.append(row)
            by_endpoint[endpoint].append(row)
        if args.interval > 0 and index < args.samples - 1:
            time.sleep(args.interval)

    summaries = [endpoint_summary(endpoint, by_endpoint[endpoint]) for endpoint in endpoints]
    summary = {
        "base_url": base,
        "samples_per_endpoint": args.samples,
        "endpoints": summaries,
        "pass": all(item["success_rate"] >= args.min_success_rate for item in summaries),
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.csv_out:
        write_csv(args.csv_out, rows)
        print("wrote csv: %s" % args.csv_out)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote json: %s" % args.json_out)
    return 0 if summary["pass"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    parser.add_argument("--endpoints", default=",".join(DEFAULT_ENDPOINTS))
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=2.5)
    parser.add_argument("--min-success-rate", type=float, default=0.99)
    parser.add_argument("--csv-out")
    parser.add_argument("--json-out")
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
