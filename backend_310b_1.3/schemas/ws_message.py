import time

from core.result_cache import ensure_result_cache, resolve_cfg


VALID_MODES = ("action", "story", "ar", "idle")


def now_ms():
    return int(time.time() * 1000)


def make_ws_message(type, role=None, data=None, seq=None):
    return {
        "type": type,
        "role": role or "system",
        "seq": seq,
        "ts": now_ms() / 1000.0,
        "data": data or {},
    }


def make_ack(request_id, ok=True, message="", action="", camera_id="", error=""):
    payload = make_ws_message(
        "ack",
        role="system",
        data={"ok": bool(ok), "message": message or ""},
    )
    payload["request_id"] = request_id
    payload["action"] = action or ""
    payload["camera_id"] = camera_id or ""
    payload["status"] = "ok" if ok else "error"
    if error:
        payload["error"] = str(error)
    return payload


def make_error(request_id=None, code="bad_request", message=""):
    payload = make_ws_message(
        "error",
        role="system",
        data={"code": code or "bad_request", "message": message or ""},
    )
    payload["request_id"] = request_id
    return payload


def make_pong(ts=None):
    return make_ws_message("pong", role="system", data={"ts": ts if ts is not None else now_ms()})


def make_staff_state(ctx):
    cfg = resolve_cfg(ctx)
    cache = ensure_result_cache(ctx)
    snapshot = cache.snapshot()
    main = snapshot["main"]
    safety = snapshot["safety"]
    display = dict(snapshot.get("display_state") or {})
    data = {
        "mode": _normalize_mode(snapshot.get("mode")),
        "main": {
            "action": main.get("action", "idle"),
            "confidence": float(main.get("confidence", 0.0) or 0.0),
            "id": int(main.get("id", 0) or 0),
            "people": int(main.get("people", 0) or 0),
            "source": main.get("source") or {},
        },
        "safety": safety,
        "display": {
            "screen": _normalize_mode(display.get("screen") or snapshot.get("mode")),
            "message": str(display.get("message") or ""),
            "show_safety_banner": bool(display.get("show_safety_banner", False)),
            "crowd_threshold": int(display.get("crowd_threshold", cfg.get("safety_people_warning_threshold", 6)) or 6),
        },
        "camera": {
            "main_online": _main_camera_online(cfg),
            "safety_online": bool(cfg.get("safety_online", True)),
        },
        "performance": {
            "fps": round(float(cfg.get("_latest_fps", cfg.get("_camera_capture_fps", 0.0)) or 0.0), 3),
            "latency_ms": round(float(cfg.get("_camera_latest_read_ms", 0.0) or 0.0), 3),
        },
    }
    return make_ws_message("staff_state", role="staff", data=data, seq=cache.next_seq())


def make_display_state(ctx):
    cfg = resolve_cfg(ctx)
    cache = ensure_result_cache(ctx)
    snapshot = cache.snapshot()
    mode = _normalize_mode(snapshot.get("mode"))
    display = dict(snapshot.get("display_state") or {})
    safety = snapshot.get("safety") or {}
    safety_levels = list(safety.get("levels") or ["normal"])
    safety_visible = bool(display.get("show_safety_banner")) or "warning" in safety_levels or "danger" in safety_levels
    data = {
        "mode": mode,
        "display": {
            "screen": _normalize_mode(display.get("screen") or mode),
            "message": str(display.get("message") or ""),
            "show_safety_banner": bool(display.get("show_safety_banner", False)),
            "crowd_threshold": int(display.get("crowd_threshold", cfg.get("safety_people_warning_threshold", 6)) or 6),
        },
        "main": _display_main(snapshot.get("main") or {}),
        "safety": _display_safety(safety),
        "safety_banner": {
            "visible": safety_visible,
            "levels": safety_levels,
            "text": _safety_text(safety, display),
        },
    }
    return make_ws_message("display_state", role="display", data=data, seq=cache.next_seq())


def _display_main(main):
    return {
        "action": str(main.get("action") or "idle"),
        "confidence": float(main.get("confidence", 0.0) or 0.0),
        "id": int(main.get("id", 0) or 0),
        "people": int(main.get("people", 0) or 0),
        "source": main.get("source") or {},
    }


def _display_safety(safety):
    return {
        "levels": list(safety.get("levels") or ["normal"]),
        "people_count": int(safety.get("people_count", 0) or 0),
        "people_count_valid": bool(safety.get("people_count_valid", False)),
        "people_count_status": str(safety.get("people_count_status") or "missing"),
        "all_safety_people": int(safety.get("all_safety_people", 0) or 0),
        "fence_violation": bool(safety.get("fence_violation", safety.get("violation", False))),
        "violator_count": int(safety.get("violator_count", 0) or 0),
        "fence_ids": list(safety.get("fence_ids") or []),
        "fence_names": list(safety.get("fence_names") or []),
        "cameras": list(safety.get("cameras") or []),
    }


def _main_camera_online(cfg):
    if cfg.get("_camera_latest_error") or cfg.get("_camera_error"):
        return False
    if cfg.get("_camera_opened"):
        return True
    return bool(cfg.get("_camera_capture_seq", 0) or cfg.get("latest_action_payload"))


def _normalize_mode(mode):
    mode = str(mode or "action")
    return mode if mode in VALID_MODES else "action"


def _safety_text(safety, display):
    if display.get("message") and display.get("show_safety_banner"):
        return str(display.get("message"))
    levels = list(safety.get("levels") or ["normal"])
    if "danger" in levels:
        return "安全风险较高，请听从工作人员引导"
    if "warning" in levels:
        return "人流较密集，请注意安全"
    return ""
