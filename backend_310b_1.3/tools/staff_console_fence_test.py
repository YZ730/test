#!/usr/bin/env python3
"""
Collect Staff Console safety/fence acceptance evidence.

The script polls /health, /api/safety, and the selected camera fence endpoint,
then writes CSV + JSONL evidence. It does not modify backend state.
"""

import argparse
import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


CAPTURE_DEGRADED_MS = 1500.0
CAPTURE_STALE_MS = 3000.0
DETECTION_DEGRADED_MS = 4000.0
DETECTION_STALE_MS = 7000.0
SERVER_CLOCK_SKEW_TOLERANCE_MS = 60000.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Poll Staff Console safety fields and summarize fence accuracy/degradation reasons."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:5000", help="Backend base URL.")
    parser.add_argument(
        "--camera-id",
        default="auto",
        help="Safety camera id to evaluate. Use auto for the first discovered camera or all for every camera.",
    )
    parser.add_argument("--list-cameras", action="store_true", help="Print discovered camera ids and exit.")
    parser.add_argument("--seconds", type=float, default=60.0, help="Sampling duration.")
    parser.add_argument("--interval", type=float, default=1.0, help="Sampling interval.")
    parser.add_argument("--label", default="", help="Scenario label, for example outside_static or inside_static.")
    parser.add_argument("--expected-people", type=int, default=None, help="Expected people count for this run.")
    parser.add_argument("--expected-violators", type=int, default=None, help="Expected violator count for this run.")
    parser.add_argument(
        "--out-dir",
        default="staff_console_evidence",
        help="Output directory for CSV/JSONL evidence.",
    )
    parser.add_argument("--fail-on-mismatch", action="store_true", help="Exit non-zero when expected values mismatch.")
    return parser.parse_args()


def main():
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    discovered = discover_cameras(base_url)
    if args.list_cameras:
        print(json.dumps(discovered, ensure_ascii=False, indent=2, sort_keys=True))
        return
    camera_ids = select_camera_ids(args.camera_id, discovered)
    if not camera_ids:
        raise SystemExit(
            "No matching camera id. Requested=%s available=%s"
            % (args.camera_id, ",".join(discovered.get("all_ids") or []))
        )
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_label = _safe_name(args.label or "staff_console")
    camera_slug = _safe_name("all" if len(camera_ids) > 1 else camera_ids[0])
    csv_path = out_dir / ("%s_%s_%s.csv" % (stamp, camera_slug, safe_label))
    jsonl_path = out_dir / ("%s_%s_%s.jsonl" % (stamp, camera_slug, safe_label))
    summary_path = out_dir / ("%s_%s_%s.summary.json" % (stamp, camera_slug, safe_label))

    tracker = DetectionFreshnessTracker()
    rows = []
    started = time.time()
    next_at = started

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file, jsonl_path.open("w", encoding="utf-8") as jsonl:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields())
        writer.writeheader()
        while time.time() - started < args.seconds:
            sleep_for = next_at - time.time()
            if sleep_for > 0:
                time.sleep(sleep_for)
            next_at += args.interval

            for camera_id in camera_ids:
                sample = collect_sample(base_url, camera_id, tracker)
                sample["label"] = args.label
                sample["expected_people"] = args.expected_people
                sample["expected_violators"] = args.expected_violators
                sample["people_match"] = _match_optional(sample.get("people_count"), args.expected_people)
                sample["violators_match"] = _match_optional(sample.get("violator_count"), args.expected_violators)
                rows.append(sample)
                writer.writerow({key: sample.get(key, "") for key in csv_fields()})
                jsonl.write(json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n")
                jsonl.flush()
                print_summary_line(sample)

    summary = build_summary(rows, args)
    summary["camera_ids"] = camera_ids
    summary["discovered_camera_ids"] = discovered.get("all_ids") or []
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n--- summary ---")
    for key, value in summary.items():
        print("%s=%s" % (key, value))
    print("csv=%s" % csv_path)
    print("jsonl=%s" % jsonl_path)
    print("summary_json=%s" % summary_path)

    if args.fail_on_mismatch and not summary.get("expected_pass", True):
        raise SystemExit(1)


class DetectionFreshnessTracker:
    def __init__(self):
        self.marker_at = {}
        self.marker_value = {}

    def update(self, camera_id, safety):
        marker = result_marker(camera_id, safety)
        if not marker:
            return None
        now_ms = time.time() * 1000.0
        server_ms = _float_value(safety.get("detection_updated_at")) * 1000.0
        server_time_usable = server_ms > 0 and abs(now_ms - server_ms) <= SERVER_CLOCK_SKEW_TOLERANCE_MS
        if self.marker_value.get(camera_id) != marker:
            self.marker_value[camera_id] = marker
            self.marker_at[camera_id] = server_ms if server_time_usable else now_ms
        return max(0.0, now_ms - self.marker_at.get(camera_id, now_ms))


def discover_cameras(base_url):
    health_payload, health_error = fetch_json(base_url + "/health")
    safety_payload, safety_error = fetch_json(base_url + "/api/safety")
    health_ids = [str(item.get("id")) for item in health_cameras(health_payload) if item.get("id") is not None]
    safety_ids = [str(item.get("id")) for item in safety_cameras(safety_payload) if item.get("id") is not None]
    all_ids = []
    for camera_id in health_ids + safety_ids:
        if camera_id and camera_id not in all_ids:
            all_ids.append(camera_id)
    return {
        "health_error": health_error,
        "safety_error": safety_error,
        "health_ids": health_ids,
        "safety_ids": safety_ids,
        "all_ids": all_ids,
    }


def select_camera_ids(requested, discovered):
    all_ids = discovered.get("all_ids") or []
    requested = str(requested or "auto")
    if requested == "all":
        return all_ids
    if requested == "auto":
        return all_ids[:1]
    return [requested] if requested in all_ids else []


def collect_sample(base_url, camera_id, tracker):
    now = time.time()
    health_payload, health_error = fetch_json(base_url + "/health")
    safety_payload, safety_error = fetch_json(base_url + "/api/safety")
    fences_payload, fences_error = fetch_json(
        base_url + "/api/safety/cameras/%s/fences" % urllib.parse.quote(camera_id)
    )

    health = find_health_camera(health_payload, camera_id)
    safety = find_safety_camera(safety_payload, camera_id)
    detection_age_ms = tracker.update(camera_id, safety or {})
    capture_status, capture_reason = derive_capture_status(health)
    detection_status, detection_reason = derive_detection_status(safety, detection_age_ms)
    degradation_reasons = derive_degradation_reasons(capture_status, detection_status, safety)

    return {
        "sample_time": now,
        "camera_id": camera_id,
        "health_error": health_error,
        "safety_error": safety_error,
        "fences_error": fences_error,
        "opened": _get(health, "opened"),
        "first_frame_ok": _get(health, "first_frame_ok"),
        "last_frame_age_ms": _get(health, "last_frame_age_ms"),
        "capture_status": capture_status,
        "capture_reason": capture_reason,
        "people_count": _get(safety, "people_count"),
        "violator_count": _get(safety, "violator_count"),
        "violation": _get(safety, "violation"),
        "level": _get(safety, "level"),
        "detection_seq": _get(safety, "detection_seq"),
        "detection_updated_at": _get(safety, "detection_updated_at"),
        "detection_age_ms": round(detection_age_ms, 1) if detection_age_ms is not None else "",
        "detection_status": detection_status,
        "detection_reason": detection_reason,
        "error": _get(safety, "error"),
        "error_kind": _get(safety, "error_kind"),
        "degraded": _get(safety, "degraded"),
        "fence_ids": ",".join(collect_fence_ids(safety)),
        "fence_count": len((fences_payload or {}).get("fences") or []),
        "degradation_reasons": ",".join(degradation_reasons),
    }


def fetch_json(url):
    try:
        with urllib.request.urlopen(url, timeout=3.0) as response:
            return json.loads(response.read().decode("utf-8")), ""
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError, TimeoutError) as exc:
        return {}, str(exc)


def find_health_camera(payload, camera_id):
    return next((item for item in health_cameras(payload) if str(item.get("id")) == str(camera_id)), {})


def find_safety_camera(payload, camera_id):
    return next((item for item in safety_cameras(payload) if str(item.get("id")) == str(camera_id)), {})


def health_cameras(payload):
    cameras = ((payload or {}).get("cameras") or {}).get("safety") or []
    if isinstance(cameras, dict):
        cameras = [{"id": key, **(value or {})} for key, value in cameras.items()]
    return cameras if isinstance(cameras, list) else []


def safety_cameras(payload):
    cameras = (payload or {}).get("cameras") or []
    if isinstance(cameras, dict):
        cameras = [{"id": key, **(value or {})} for key, value in cameras.items()]
    return cameras if isinstance(cameras, list) else []


def result_marker(camera_id, safety):
    if not safety:
        return ""
    if safety.get("detection_seq") is not None:
        return "%s|%s" % (camera_id, safety.get("detection_seq"))
    return "%s|%s|%s|%s|%s" % (
        camera_id,
        safety.get("detection_updated_at") or safety.get("updated_at") or "",
        safety.get("people_count") or 0,
        safety.get("violator_count") or 0,
        json.dumps(safety.get("detections") or [], sort_keys=True),
    )


def derive_capture_status(health):
    if not health:
        return "undeclared", "camera missing from /health"
    if health.get("opened") is False:
        return "offline", "opened=false"
    if health.get("first_frame_ok") is False:
        return "waiting_first_frame", "first_frame_ok=false"
    age = _float_value(health.get("last_frame_age_ms"), default=None)
    if age is None:
        return "waiting_frame", "last_frame_age_ms missing"
    if age <= CAPTURE_DEGRADED_MS:
        return "normal", "frame fresh"
    if age <= CAPTURE_STALE_MS:
        return "degraded", "last_frame_age_ms > %.0f" % CAPTURE_DEGRADED_MS
    return "stale", "last_frame_age_ms > %.0f" % CAPTURE_STALE_MS


def derive_detection_status(safety, detection_age_ms):
    if not safety:
        return "waiting", "camera missing from /api/safety"
    if detection_age_ms is None:
        return "waiting", "no detection marker"
    if detection_age_ms <= DETECTION_DEGRADED_MS and safety.get("error_kind") == "performance":
        return "degraded", "error_kind=performance"
    if detection_age_ms <= DETECTION_DEGRADED_MS:
        return "normal", "detection fresh"
    if detection_age_ms <= DETECTION_STALE_MS:
        return "degraded", "detection age > %.0f" % DETECTION_DEGRADED_MS
    return "stale", "detection age > %.0f" % DETECTION_STALE_MS


def derive_degradation_reasons(capture_status, detection_status, safety):
    reasons = []
    error_kind = (safety or {}).get("error_kind") or ""
    if capture_status == "degraded":
        reasons.append("capture_slow")
    elif capture_status in ("offline", "stale", "undeclared"):
        reasons.append("capture_unavailable")
    if detection_status == "degraded":
        reasons.append("detection_slow_or_performance")
    elif detection_status == "stale":
        reasons.append("detection_stale")
    if error_kind == "performance":
        reasons.append("performance")
    elif error_kind in ("camera", "model", "data"):
        reasons.append("system_error_%s" % error_kind)
    return sorted(set(reasons))


def collect_fence_ids(safety):
    result = []
    for detection in (safety or {}).get("detections") or []:
        for fence_id in detection.get("fence_ids") or []:
            fence_id = str(fence_id or "").strip()
            if fence_id and fence_id not in result:
                result.append(fence_id)
    return result


def build_summary(rows, args):
    reason_counts = {}
    seq_values = []
    people_mismatches = 0
    violator_mismatches = 0
    for row in rows:
        if row.get("detection_seq") not in ("", None):
            seq_values.append(row.get("detection_seq"))
        for reason in str(row.get("degradation_reasons") or "").split(","):
            if reason:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if args.expected_people is not None and not row.get("people_match"):
            people_mismatches += 1
        if args.expected_violators is not None and not row.get("violators_match"):
            violator_mismatches += 1

    unique_seq = len(set(seq_values))
    expected_pass = people_mismatches == 0 and violator_mismatches == 0
    return {
        "samples": len(rows),
        "unique_detection_seq": unique_seq,
        "degradation_reasons": json.dumps(reason_counts, ensure_ascii=False, sort_keys=True),
        "people_mismatches": people_mismatches,
        "violator_mismatches": violator_mismatches,
        "expected_pass": expected_pass,
    }


def print_summary_line(row):
    print(
        "t={time:.0f} camera={camera} seq={seq} age_ms={age} people={people} violators={violators} "
        "violation={violation} capture={capture} detection={detection} error_kind={error_kind} reasons={reasons}".format(
            time=row.get("sample_time", 0),
            camera=row.get("camera_id", ""),
            seq=row.get("detection_seq", ""),
            age=row.get("detection_age_ms", ""),
            people=row.get("people_count", ""),
            violators=row.get("violator_count", ""),
            violation=row.get("violation", ""),
            capture=row.get("capture_status", ""),
            detection=row.get("detection_status", ""),
            error_kind=row.get("error_kind", ""),
            reasons=row.get("degradation_reasons", ""),
        ),
        flush=True,
    )


def csv_fields():
    return [
        "sample_time",
        "label",
        "camera_id",
        "health_error",
        "safety_error",
        "fences_error",
        "opened",
        "first_frame_ok",
        "last_frame_age_ms",
        "capture_status",
        "capture_reason",
        "people_count",
        "expected_people",
        "people_match",
        "violator_count",
        "expected_violators",
        "violators_match",
        "violation",
        "level",
        "detection_seq",
        "detection_updated_at",
        "detection_age_ms",
        "detection_status",
        "detection_reason",
        "error",
        "error_kind",
        "degraded",
        "fence_ids",
        "fence_count",
        "degradation_reasons",
    ]


def _get(value, key):
    return (value or {}).get(key, "")


def _float_value(value, default=0.0):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _match_optional(actual, expected):
    if expected is None:
        return ""
    return int(actual or 0) == int(expected)


def _safe_name(value):
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))[:80]


if __name__ == "__main__":
    main()
