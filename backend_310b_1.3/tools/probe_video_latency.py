#!/usr/bin/env python3
"""
backend_310b1.1/tools/probe_video_latency.py

Measure end-to-end MJPEG latency for /video_feed or /ar_video_feed.

Run on the PC (so the WiFi/Ethernet hop is included, just like the browser):

    python3 tools/probe_video_latency.py http://192.168.137.100:5000/ar_video_feed
    python3 tools/probe_video_latency.py http://192.168.137.100:5000/ar_video_feed 200

How it works:
  - The server's make_camera_stream() in camera.py tags every multipart part
    with "X-Capture-Ts: <unix_secs>" (the moment the frame was read off the
    camera by the capture thread).
  - This script connects to the MJPEG URL, parses each part, and computes
    (arrival_time - capture_time) in milliseconds.
  - It also computes inter-frame interval, which is effectively client-side
    FPS (how often a fresh frame actually shows up at the consumer).

Outputs:
  server -> client latency      mean / p50 / p95 / p99 / max  (ms)
  inter-frame interval          mean / p50 / p95 / p99 / max  (ms)
  effective fps

Note: This does NOT include the camera hardware/USB pre-buffer time (~30 ms
for a USB UVC) or browser decode/render (~16 ms). Combine with the physical
"phone-stopwatch in front of camera" test for full user-perceived latency.
"""

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path


HEADER_RE = re.compile(rb"^([A-Za-z0-9\-]+):\s*(.+?)\s*$")
BOUNDARY_RE = re.compile(rb"boundary=(\S+)")


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(len(s) * p / 100))
    return s[idx]


def fmt_stats(name, samples, unit="ms"):
    if not samples:
        return "  %-26s  no samples" % name
    n = len(samples)
    mn = statistics.mean(samples)
    p50 = percentile(samples, 50)
    p95 = percentile(samples, 95)
    p99 = percentile(samples, 99)
    return ("  %-26s  n=%-4d  mean %7.1f %s   p50 %7.1f   p95 %7.1f   p99 %7.1f   max %7.1f"
            % (name, n, mn, unit, p50, p95, p99, max(samples)))


def stats_dict(samples):
    if not samples:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(samples),
        "mean": statistics.mean(samples),
        "p50": percentile(samples, 50),
        "p95": percentile(samples, 95),
        "p99": percentile(samples, 99),
        "max": max(samples),
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("url", help="MJPEG URL, e.g. http://192.168.137.100:5000/ar_video_feed")
    p.add_argument("frames", type=int, default=100, nargs="?",
                   help="number of frames to sample (default 100)")
    p.add_argument("--quiet", action="store_true", help="don't print per-frame progress lines")
    p.add_argument("--json-out", help="write machine-readable summary JSON")
    args = p.parse_args()

    print("connecting to %s" % args.url)
    req = urllib.request.Request(args.url, headers={"User-Agent": "probe_video_latency/1.0"})
    try:
        resp = urllib.request.urlopen(req, timeout=10.0)
    except Exception as exc:
        sys.exit("could not open URL: %s" % exc)

    content_type = resp.headers.get("Content-Type", "")
    boundary_match = BOUNDARY_RE.search(content_type.encode())
    if not boundary_match:
        sys.exit("Content-Type missing boundary: %s" % content_type)
    boundary = b"--" + boundary_match.group(1)
    print("multipart boundary: %r" % boundary)

    latencies_ms = []
    intervals_ms = []
    last_arrival = None
    frames_seen = 0
    no_ts_warned = False

    print("\nsampling %d frames..." % args.frames)
    sample_started = time.time()

    buf = b""
    while frames_seen < args.frames:
        chunk = resp.read(8192)
        if not chunk:
            break
        buf += chunk

        # Process as many complete parts as we already have buffered.
        while True:
            idx = buf.find(boundary)
            if idx < 0:
                break

            after_bnd = idx + len(boundary)
            # Skip CRLF after boundary line
            while after_bnd < len(buf) and buf[after_bnd:after_bnd + 1] in (b"\r", b"\n"):
                after_bnd += 1

            hdr_end = buf.find(b"\r\n\r\n", after_bnd)
            if hdr_end < 0:
                break  # need more data

            headers_blob = buf[after_bnd:hdr_end]
            body_start = hdr_end + 4

            content_length = None
            capture_ts = None
            for line in headers_blob.split(b"\r\n"):
                m = HEADER_RE.match(line)
                if not m:
                    continue
                name = m.group(1).lower()
                value = m.group(2)
                if name == b"content-length":
                    try:
                        content_length = int(value)
                    except ValueError:
                        pass
                elif name == b"x-capture-ts":
                    try:
                        capture_ts = float(value)
                    except ValueError:
                        pass

            # Determine where the JPEG body ends.
            if content_length is not None:
                if len(buf) < body_start + content_length:
                    break  # need more data
                body_end = body_start + content_length
            else:
                next_bnd = buf.find(boundary, body_start)
                if next_bnd < 0:
                    break  # need more data
                body_end = next_bnd
                while body_end > body_start and buf[body_end - 1:body_end] in (b"\r", b"\n"):
                    body_end -= 1

            # We now have one complete frame.
            arrival = time.time()

            lat_ms = None
            if capture_ts is not None:
                lat_ms = (arrival - capture_ts) * 1000.0
                latencies_ms.append(lat_ms)
            elif not no_ts_warned:
                print("warning: server is not emitting X-Capture-Ts. Latency measurement")
                print("         disabled. Update camera.py: make_camera_stream must add the")
                print("         X-Capture-Ts header per part.")
                no_ts_warned = True

            if last_arrival is not None:
                intervals_ms.append((arrival - last_arrival) * 1000.0)
            last_arrival = arrival

            frames_seen += 1
            if not args.quiet and frames_seen % 10 == 0:
                age = lat_ms if lat_ms is not None else 0.0
                interval = intervals_ms[-1] if intervals_ms else 0.0
                print("  frame %3d  age %6.1f ms  interval %6.1f ms" %
                      (frames_seen, age, interval))

            buf = buf[body_end:]
            if frames_seen >= args.frames:
                break

    elapsed_total = time.time() - sample_started
    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(fmt_stats("server->client latency", latencies_ms))
    print(fmt_stats("inter-frame interval", intervals_ms))
    if intervals_ms:
        avg_int = statistics.mean(intervals_ms)
        if avg_int > 0:
            print("  effective client fps      %.1f  (over %.1f s wall)" %
                  (1000.0 / avg_int, elapsed_total))
    print("=" * 80)

    summary = {
        "url": args.url,
        "frames_requested": args.frames,
        "frames_seen": frames_seen,
        "elapsed_seconds": elapsed_total,
        "server_to_client_latency_ms": stats_dict(latencies_ms),
        "inter_frame_interval_ms": stats_dict(intervals_ms),
        "effective_fps": (1000.0 / statistics.mean(intervals_ms)) if intervals_ms and statistics.mean(intervals_ms) > 0 else 0.0,
    }

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote json: %s" % args.json_out)

    if latencies_ms:
        m = statistics.mean(latencies_ms)
        print()
        if m < 100:
            print("VERDICT: server->client < 100 ms. Combined with browser ~16ms render,")
            print("         end-to-end should feel near-instant. Confirm with the")
            print("         phone-stopwatch test for the truly user-perceived number.")
        elif m < 250:
            print("VERDICT: 100-250 ms. Some delay but generally usable.")
        else:
            print("VERDICT: > 250 ms. Still queueing somewhere. Check:")
            print("  - is stream_fps in cfg too low?")
            print("  - is CAP_PROP_BUFFERSIZE=1 actually honoured by your camera driver?")
            print("  - is the network path adding latency? (try probing from 310B itself)")


if __name__ == "__main__":
    main()
