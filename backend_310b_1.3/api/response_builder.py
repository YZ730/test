import time
from pathlib import Path

from core.result_cache import ensure_result_cache
from npu_gate import get_npu_gate
from safety import build_safety_response


def build_action_response(cfg):
    payload = cfg.get("latest_action_payload")
    if payload is None:
        payload = {
            "status": "ok",
            "action": "idle",
            "confidence": 0.0,
            "id": 0,
            "ts": time.time(),
            "people": cfg.get("latest_people_count", 0),
            "source": cfg.get("latest_action_source") or _default_action_source(),
        }
    payload = dict(payload)
    payload["people"] = int(cfg.get("latest_people_count", payload.get("people", 0)) or 0)
    payload["source"] = _normalize_action_source(payload.get("source") or _default_action_source())
    return payload


def _default_action_source():
    return {
        "wave": {
            "active": False,
            "confidence": 0.0,
            "people": 0,
            "amplitude": 0.0,
            "amplitude_level": None,
        },
        "heart": {"active": False, "confidence": 0.0, "people": 0, "stale": False, "detail": {}},
        "thumb": {"active": False, "confidence": 0.0, "people": 0, "stale": False, "detail": {}},
        "expression": {"label": "neutral", "confidence": 0.0, "available": False, "face": None},
    }


def build_health_response(cfg):
    expression = cfg.get("_expression_recognizer")
    heart = cfg.get("_heart_detector")
    camera_worker = cfg.get("_camera_worker")
    main_camera_health = (
        camera_worker.health()
        if camera_worker is not None and hasattr(camera_worker, "health")
        else _default_main_camera_health(cfg)
    )
    safety_response = build_safety_response(cfg)
    display_state = ensure_result_cache(cfg).get_display_state()
    return {
        "status": "ok",
        "service": "backend_310b",
        "models": {
            "pose": _model_status(
                cfg.get("pose_model_path"),
                cfg.get("_pose_model_error"),
                cfg.get("_pose_model_error_detail"),
            ),
            "hand": _model_status(
                cfg.get("hand_model_path"),
                cfg.get("_hand_model_error"),
                cfg.get("_hand_model_error_detail"),
            ),
            "expression": _model_status(
                cfg.get("expression_model_path"),
                cfg.get("_expression_model_error"),
                cfg.get("_expression_model_error_detail"),
            ),
        },
        "heart": {
            "hand_loaded": bool(getattr(heart, "hand_loaded", False)),
            "hand_model_error": getattr(heart, "hand_model_error", cfg.get("_hand_model_error", "")),
            "pose_reused": True,
            "status": cfg.get("_heart_status", ""),
            "hand_box_count": cfg.get("_heart_hand_box_count", 0),
            "pose_confidence": cfg.get("_heart_pose_confidence", 0.0),
            "hand_confidence": cfg.get("_heart_hand_confidence", 0.0),
            "chest_region": cfg.get("_heart_chest_region"),
            "latest": cfg.get(
                "_latest_heart",
                {"action": "none", "confidence": 0.0, "detail": {"reason": "not_run"}},
            ),
        },
        "thumb": {
            "status": cfg.get("_thumb_status", ""),
            "class_ids": cfg.get("thumb_class_ids", [16]),
            "min_score": cfg.get("thumb_min_score", 0.55),
            "latest": cfg.get(
                "_latest_thumb",
                {"action": "none", "confidence": 0.0, "detail": {"reason": "not_run"}},
            ),
        },
        "expression": {
            "recognizer_available": bool(getattr(expression, "available", False)),
            "model_loaded": bool(getattr(expression, "model_loaded", False)),
            "face_loaded": bool(getattr(expression, "face_loaded", False)),
            "labels": cfg.get("expression_labels", []),
            "status": cfg.get("_expression_status", ""),
            "latest": cfg.get(
                "_latest_expression",
                {"label": "neutral", "confidence": 0.0, "available": False, "face": None},
            ),
        },
        "face": {
            "status": cfg.get("_face_status", ""),
            "cascade_path": cfg.get("_face_cascade_path", ""),
            "count": cfg.get("_face_count", 0),
            "box": cfg.get("_face_box"),
            "boxes": cfg.get("_face_boxes", []),
            "crop": cfg.get("_face_crop"),
            "subject": cfg.get("_expression_subject"),
        },
        "camera_index": cfg.get("camera_index"),
        "cameras": {
            "main": main_camera_health,
            "safety": [
                _safety_camera_health(item)
                for item in safety_response.get("cameras", [])
            ],
        },
        "npu": get_npu_gate(cfg).snapshot(),
        "mode": _mode_status(cfg),
        "websocket": {
            "registered": bool(cfg.get("_ws_registered", False)),
            "error": cfg.get("_websocket_error", ""),
            "current_mode": cfg.get("current_mode", "action"),
        },
        "display_state": display_state,
        "illumination": cfg.get(
            "_illumination",
            {
                "state": "unknown" if cfg.get("illum_enabled", True) else "disabled",
                "mean_brightness": 0.0,
                "dark_ratio": 0.0,
                "over_ratio": 0.0,
            },
        ),
        "illumination_error": cfg.get("_illumination_error", ""),
        "safety_overlay_error": cfg.get("_safety_overlay_error", ""),
        "safety": safety_response,
        "people": cfg.get("latest_people_count", 0),
        "hands": cfg.get("latest_hand_count", 0),
        "action": build_action_response(cfg),
    }


def _model_status(path, error=None, detail=None):
    model_path = Path(path) if path else None
    status = {
        "path": str(model_path) if model_path else "",
        "exists": bool(model_path and model_path.exists()),
        "loaded": bool(model_path and model_path.exists() and error in (None, "")),
        "error": error or "",
    }
    if detail:
        status["detail"] = detail
    return status


def _mode_status(cfg):
    current = str(cfg.get("current_mode") or "action").lower()
    available = list(cfg.get("available_modes") or ["action", "story", "ar", "idle"])
    if current not in available:
        current = "action"
    tasks = cfg.get("mode_main_tasks") or {}
    policies = cfg.get("mode_main_policies") or {}
    return {
        "current": current,
        "available": available,
        "main_task": tasks.get(current, current),
        "main_inference_enabled": current in ("action", "story"),
        "safety_inference_enabled": bool(cfg.get("safety_enabled", True)),
        "main_policy": policies.get(current, ""),
        "safety_policy": "low_freq_always_on",
        "action_enable_expression": bool(cfg.get("action_enable_expression", False)),
        "action_enable_face": bool(cfg.get("action_enable_face", False)),
    }


def _default_main_camera_health(cfg):
    source_info = cfg.get("_camera_source_info") or {}
    probe = cfg.get("_camera_probe") or {}
    return {
        "id": (cfg.get("main_camera") or {}).get("id", "main"),
        "index": cfg.get("camera_index"),
        "source": source_info.get("raw", cfg.get("interaction_source")),
        "resolved_source": source_info.get("value", ""),
        "source_type": source_info.get("type", ""),
        "enabled": bool((cfg.get("main_camera") or {}).get("enabled", True)),
        "opened": bool(cfg.get("_camera_opened", False)),
        "fps": 0.0,
        "width": probe.get("width", 0.0),
        "height": probe.get("height", 0.0),
        "first_frame_ok": bool(cfg.get("_camera_first_frame_ok", False)),
        "inference_fps": round(float(cfg.get("_latest_fps", 0.0) or 0.0), 2),
        "error": cfg.get("_camera_error", ""),
        "last_frame_age_ms": None,
        "capture_seq": 0,
        "inference_seq": 0,
    }


def _safety_camera_health(camera):
    return {
        "id": camera.get("id"),
        "index": camera.get("index"),
        "source": camera.get("source", "usb"),
        "source_type": camera.get("source_type", camera.get("source", "usb")),
        "uri": camera.get("uri", ""),
        "opened": bool(camera.get("opened", False)),
        "fps": round(float(camera.get("fps", 0.0) or 0.0), 2),
        "width": camera.get("width", 0.0),
        "height": camera.get("height", 0.0),
        "first_frame_ok": bool(camera.get("first_frame_ok", False)),
        "error": camera.get("error", ""),
        "last_frame_age_ms": camera.get("last_frame_age_ms"),
        "level": camera.get("level", "normal"),
        "violation": bool(camera.get("violation", False)),
        "people_count": int(camera.get("people_count", 0) or 0),
    }


def _normalize_action_source(source):
    default = _default_action_source()
    source = dict(source or {})
    for name in ("wave", "heart", "thumb"):
        item = dict(source.get(name) or {})
        default[name].update(item)
        default[name]["active"] = bool(default[name].get("active"))
        default[name]["confidence"] = _as_float(default[name].get("confidence"), 0.0)
        default[name]["people"] = _as_int(default[name].get("people"), 0)
    default["wave"]["amplitude"] = _as_float(default["wave"].get("amplitude"), 0.0)
    level = default["wave"].get("amplitude_level")
    default["wave"]["amplitude_level"] = level if level in ("high", "low") else None
    default["heart"]["stale"] = bool(default["heart"].get("stale"))
    default["thumb"]["stale"] = bool(default["thumb"].get("stale"))
    expression = dict(source.get("expression") or {})
    default["expression"].update(expression)
    default["expression"]["label"] = str(default["expression"].get("label") or "neutral")
    default["expression"]["confidence"] = _as_float(default["expression"].get("confidence"), 0.0)
    default["expression"]["available"] = bool(default["expression"].get("available"))
    return default


def _as_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
