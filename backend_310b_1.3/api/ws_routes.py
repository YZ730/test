import json
import time

from flask import request

from config import (
    WS_ALLOWED_ROLES,
    WS_DISPLAY_PUSH_HZ,
    WS_MAX_IDLE_SECONDS,
    WS_STAFF_PUSH_HZ,
)
from core.result_cache import ensure_result_cache, resolve_cfg
from schemas.ws_message import (
    VALID_MODES,
    make_ack,
    make_display_state,
    make_error,
    make_pong,
    make_staff_state,
    make_ws_message,
)


COMMAND_TYPES = {"set_mode", "set_display", "set_fence", "clear_fence"}
CLIENT_CLOSED = object()


def register_ws_routes(sock, ctx):
    cfg = resolve_cfg(ctx)
    ensure_result_cache(ctx)

    @sock.route("/ws")
    def ws_handler(ws):
        role = str(request.args.get("role") or "").lower()
        if role not in WS_ALLOWED_ROLES:
            _send(ws, make_error(code="invalid_role", message="role must be staff or display"))
            _close(ws)
            return

        _maybe_start_camera_worker(ctx)
        _send(ws, make_ws_message("hello", role=role, data={"message": "connected", "role": role}))

        push_hz = WS_STAFF_PUSH_HZ if role == "staff" else WS_DISPLAY_PUSH_HZ
        push_interval = 1.0 / max(float(push_hz), 1.0)
        next_push = 0.0
        last_client_message = time.monotonic()

        while True:
            now = time.monotonic()
            if now >= next_push:
                message = make_staff_state(ctx) if role == "staff" else make_display_state(ctx)
                if not _send(ws, message):
                    return
                next_push = now + push_interval

            incoming = _receive(ws, timeout=0.01)
            if incoming is CLIENT_CLOSED:
                return
            if incoming is not None:
                last_client_message = time.monotonic()
                response = _handle_client_message(role, incoming, ctx)
                if response is not None and not _send(ws, response):
                    return

            if time.monotonic() - last_client_message > WS_MAX_IDLE_SECONDS:
                _send(ws, make_error(code="idle_timeout", message="websocket idle timeout"))
                _close(ws)
                return

            time.sleep(0.005)

    cfg["_ws_registered"] = True
    return sock


def _handle_client_message(role, raw_message, ctx):
    try:
        if isinstance(raw_message, bytes):
            raw_message = raw_message.decode("utf-8")
        payload = json.loads(raw_message or "{}")
    except (TypeError, ValueError, UnicodeDecodeError):
        return make_error(code="bad_json", message="message must be valid JSON")

    msg_type = str(payload.get("type") or "")
    request_id = payload.get("request_id")
    data = payload.get("data") or {}

    if msg_type == "ping":
        return make_pong(payload.get("ts"))
    if msg_type not in COMMAND_TYPES:
        return make_error(request_id, code="unknown_type", message="unsupported message type")
    if msg_type == "set_mode" and role != "display":
        return make_error(request_id, code="forbidden", message="display role required")
    if msg_type in {"set_display", "set_fence", "clear_fence"} and role != "staff":
        return make_error(request_id, code="forbidden", message="staff role required")

    try:
        if msg_type == "set_mode":
            return _set_mode(ctx, request_id, data)
        if msg_type == "set_display":
            return _set_display(ctx, request_id, data)
        if msg_type == "set_fence":
            return _set_fence(ctx, request_id, data)
        if msg_type == "clear_fence":
            return _clear_fence(ctx, request_id, data)
    except (ValueError, OSError) as exc:
        return make_ack(request_id, False, str(exc), action=msg_type, camera_id=str(data.get("camera_id") or ""), error=str(exc))
    return make_error(request_id, code="bad_request", message="unsupported command")


def _set_mode(ctx, request_id, data):
    mode = str((data or {}).get("mode") or "").lower()
    cfg = resolve_cfg(ctx)
    available_modes = cfg.get("available_modes") or VALID_MODES
    if mode not in available_modes:
        raise ValueError("invalid mode")
    cache = ensure_result_cache(ctx)
    cfg["current_mode"] = mode
    display_state = dict(cfg.get("latest_display_state") or cache.get_display_state())
    display_state["screen"] = mode
    cfg["latest_display_state"] = display_state
    cache.update_display_state(display_state)
    return make_ack(request_id, True, "mode updated")


def _set_display(ctx, request_id, data):
    data = data or {}
    screen = str(data.get("screen") or "").lower()
    if screen and screen not in VALID_MODES:
        raise ValueError("invalid display screen")
    cfg = resolve_cfg(ctx)
    cache = ensure_result_cache(ctx)
    state = dict(cfg.get("latest_display_state") or cache.get_display_state())
    if screen:
        state["screen"] = screen
    if "message" in data:
        state["message"] = str(data.get("message") or "")
    if "show_safety_banner" in data:
        state["show_safety_banner"] = bool(data.get("show_safety_banner"))
    if "crowd_threshold" in data:
        try:
            threshold = int(data.get("crowd_threshold"))
        except (TypeError, ValueError):
            raise ValueError("crowd_threshold must be an integer")
        state["crowd_threshold"] = max(1, threshold)
    cfg["latest_display_state"] = state
    cache.update_display_state(state)
    return make_ack(request_id, True, "display updated")


def _set_fence(ctx, request_id, data):
    data = data or {}
    camera_id = str(data.get("camera_id") or "").strip()
    if not camera_id:
        raise ValueError("camera_id required")
    fences = data.get("fences")
    if fences is None:
        fence = data.get("fence")
        if fence is not None:
            fences = [fence]
    if fences is None:
        points = data.get("points")
        if not _valid_points(points):
            raise ValueError("points must be a list of [x,y] pairs")
        fences = [{
            "id": data.get("fence_id") or "danger_zone_1",
            "name": data.get("name") or "禁入区 A",
            "type": "polygon",
            "enabled": True,
            "points": [{"x": float(x), "y": float(y)} for x, y in points],
        }]
    from safety import set_safety_camera_fences
    normalized = set_safety_camera_fences(resolve_cfg(ctx), camera_id, fences)
    if normalized is None:
        raise ValueError("unknown_camera")
    return make_ack(request_id, True, "fence updated", action="set_fence", camera_id=camera_id)


def _clear_fence(ctx, request_id, data):
    data = data or {}
    camera_id = str(data.get("camera_id") or "").strip()
    if not camera_id:
        raise ValueError("camera_id required")
    cfg = resolve_cfg(ctx)
    from safety import set_safety_camera_fences
    if set_safety_camera_fences(cfg, camera_id, []) is None:
        raise ValueError("unknown_camera")
    return make_ack(request_id, True, "fence cleared", action="clear_fence", camera_id=camera_id)


def _valid_points(points):
    if not isinstance(points, list) or len(points) < 3:
        return False
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return False
        try:
            float(point[0])
            float(point[1])
        except (TypeError, ValueError):
            return False
    return True


def _maybe_start_camera_worker(ctx):
    cfg = resolve_cfg(ctx)
    if cfg.get("_ws_camera_worker_started"):
        return
    model = None
    if isinstance(ctx, dict):
        model = ctx.get("pose_model") or ctx.get("model")
    if model is None:
        return
    try:
        from camera import ensure_camera_worker

        ensure_camera_worker(model, cfg)
        cfg["_ws_camera_worker_started"] = True
    except Exception as exc:  # pragma: no cover - depends on camera/runtime
        cfg["_ws_camera_worker_error"] = "%s:%s" % (exc.__class__.__name__, exc)


def _send(ws, message):
    try:
        ws.send(json.dumps(message, ensure_ascii=False, separators=(",", ":")))
        return True
    except Exception:
        return False


def _receive(ws, timeout=0.01):
    try:
        return ws.receive(timeout=timeout)
    except TimeoutError:
        return None
    except TypeError:
        return None
    except Exception as exc:
        if "timeout" in str(exc).lower():
            return None
        return CLIENT_CLOSED


def _close(ws):
    try:
        ws.close()
    except Exception:
        pass
