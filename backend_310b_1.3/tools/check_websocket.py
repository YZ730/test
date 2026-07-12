#!/usr/bin/env python3
import argparse
import json
import statistics
import time


def parse_args():
    parser = argparse.ArgumentParser(description="Check Bear IP WebSocket push stream.")
    parser.add_argument("--url", default="", help="Full WebSocket URL, for example ws://127.0.0.1:5000/ws?role=display")
    parser.add_argument("--role", choices=("display", "staff"), default="display")
    parser.add_argument("--seconds", type=float, default=10.0)
    return parser.parse_args()


def main():
    args = parse_args()
    url = args.url or "ws://127.0.0.1:5000/ws?role=%s" % args.role
    try:
        import websocket
    except ImportError as exc:
        raise SystemExit("websocket-client is required: %s" % exc)

    started = time.time()
    received_at = []
    message_count = 0
    error_count = 0
    disconnected = False
    display_mode_plan = ["ar", "action"] if args.role == "display" else []
    pending_mode_command = None
    completed_modes = []
    latest_mode = ""
    staff_forbidden_request = None
    staff_forbidden_seen = False

    print("connecting %s" % url, flush=True)
    ws = websocket.create_connection(url, timeout=3)
    ws.settimeout(0.5)

    try:
        if args.role == "display" and display_mode_plan:
            next_mode = display_mode_plan.pop(0)
            pending_mode_command = {
                "request_id": _send_command(ws, "set_mode", {"mode": next_mode}),
                "mode": next_mode,
                "acked": False,
            }
        elif args.role == "staff":
            staff_forbidden_request = _send_command(ws, "set_mode", {"mode": "action"})

        next_ping = time.time() + 2.0
        while time.time() - started < args.seconds:
            if time.time() >= next_ping:
                ws.send(json.dumps({"type": "ping", "ts": int(time.time() * 1000)}))
                next_ping = time.time() + 5.0
            try:
                raw = ws.recv()
            except Exception as exc:
                if "timed out" in str(exc).lower() or exc.__class__.__name__.lower().endswith("timeout"):
                    continue
                disconnected = True
                print("disconnected: %s" % exc, flush=True)
                break

            now = time.time()
            received_at.append(now)
            message_count += 1
            try:
                payload = json.loads(raw)
            except ValueError:
                error_count += 1
                print("bad-json bytes=%d" % len(raw), flush=True)
                continue

            if payload.get("type") == "error":
                data = payload.get("data") or {}
                if (
                    payload.get("request_id") == staff_forbidden_request
                    and data.get("code") == "forbidden"
                ):
                    staff_forbidden_seen = True
                else:
                    error_count += 1
            _print_summary_line(payload)

            mode = _extract_mode(payload)
            if mode:
                latest_mode = mode

            if args.role == "display" and pending_mode_command:
                if (
                    payload.get("type") == "ack"
                    and payload.get("request_id") == pending_mode_command["request_id"]
                ):
                    pending_mode_command["acked"] = True
                if pending_mode_command["acked"] and latest_mode == pending_mode_command["mode"]:
                    completed_modes.append(pending_mode_command["mode"])
                    if display_mode_plan:
                        next_mode = display_mode_plan.pop(0)
                        pending_mode_command = {
                            "request_id": _send_command(ws, "set_mode", {"mode": next_mode}),
                            "mode": next_mode,
                            "acked": False,
                        }
                    else:
                        pending_mode_command = None
    finally:
        try:
            ws.close()
        except Exception:
            pass

    intervals_ms = [
        (received_at[i] - received_at[i - 1]) * 1000.0
        for i in range(1, len(received_at))
    ]
    avg_interval = statistics.mean(intervals_ms) if intervals_ms else 0.0
    print("--- summary ---")
    print("messages=%d" % message_count)
    print("avg_interval_ms=%.2f" % avg_interval)
    print("disconnected=%s" % disconnected)
    print("errors=%d" % error_count)
    if args.role == "display":
        print("completed_modes=%s" % ",".join(completed_modes))
        print("pending_mode=%s" % (pending_mode_command["mode"] if pending_mode_command else ""))
    if args.role == "staff":
        print("staff_set_mode_forbidden=%s" % staff_forbidden_seen)
    if message_count == 0 or disconnected or error_count:
        raise SystemExit(1)
    if args.role == "display" and (pending_mode_command or display_mode_plan or completed_modes != ["ar", "action"]):
        raise SystemExit(1)
    if args.role == "staff" and not staff_forbidden_seen:
        raise SystemExit(1)


def _send_command(ws, command_type, data):
    request_id = "%s_%d" % (command_type, int(time.time() * 1000))
    ws.send(json.dumps({"type": command_type, "request_id": request_id, "data": data}))
    return request_id


def _print_summary_line(payload):
    data = payload.get("data") or {}
    main = data.get("main") or {}
    mode = _extract_mode(payload)
    people = main.get("people", data.get("people", ""))
    action = main.get("action", data.get("action", ""))
    print(
        "type=%s seq=%s mode=%s people=%s action=%s"
        % (payload.get("type"), payload.get("seq"), mode, people, action),
        flush=True,
    )


def _extract_mode(payload):
    data = payload.get("data") or {}
    display = data.get("display") or {}
    mode = data.get("mode") or display.get("screen") or ""
    return mode if mode in ("action", "story", "ar", "idle") else ""


if __name__ == "__main__":
    main()
