import copy
import threading
import time


def resolve_cfg(ctx=None):
    if isinstance(ctx, dict) and isinstance(ctx.get("cfg"), dict):
        return ctx["cfg"]
    if hasattr(ctx, "cfg") and isinstance(ctx.cfg, dict):
        return ctx.cfg
    return ctx if isinstance(ctx, dict) else {}


def default_action_source():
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
        "expression": {
            "label": "neutral",
            "confidence": 0.0,
            "available": False,
            "face": None,
        },
    }


def default_main_result(cfg=None):
    cfg = cfg or {}
    return {
        "status": "ok",
        "action": "idle",
        "confidence": 0.0,
        "id": 0,
        "ts": time.time(),
        "people": int(cfg.get("latest_people_count", 0) or 0),
        "source": copy.deepcopy(cfg.get("latest_action_source") or default_action_source()),
    }


def default_safety_result(cfg=None):
    cfg = cfg or {}
    return {
        "levels": ["normal"],
        "people_count": 0,
        "people_count_valid": False,
        "people_count_status": "missing",
        "all_safety_people": 0,
        "crowd": {},
        "fence": copy.deepcopy(cfg.get("latest_fence_state") or {}),
        "events": [],
    }


def default_display_state(cfg=None):
    cfg = cfg or {}
    mode = str(cfg.get("current_mode") or "action")
    return {
        "screen": mode if mode in ("action", "story", "ar", "idle") else "action",
        "message": "",
        "show_safety_banner": False,
        "crowd_threshold": int(cfg.get("default_crowd_threshold", cfg.get("safety_people_warning_threshold", 6)) or 6),
    }


class ResultCache:
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self._lock = threading.Lock()
        self.latest_main_result = None
        self.latest_safety_result = None
        self.latest_display_state = None
        self.latest_health = None
        self._seq = 0

    def next_seq(self):
        with self._lock:
            self._seq += 1
            return self._seq

    def update_main(self, result):
        with self._lock:
            self.latest_main_result = copy.deepcopy(result or default_main_result(self.cfg))
            return copy.deepcopy(self.latest_main_result)

    def get_main(self):
        with self._lock:
            cached = copy.deepcopy(self.latest_main_result)
        if cached is None:
            cached = copy.deepcopy(self.cfg.get("latest_action_payload") or default_main_result(self.cfg))
        return _normalize_main(cached, self.cfg)

    def update_safety(self, result):
        with self._lock:
            self.latest_safety_result = copy.deepcopy(result or default_safety_result(self.cfg))
            return copy.deepcopy(self.latest_safety_result)

    def get_safety(self):
        with self._lock:
            cached = copy.deepcopy(self.latest_safety_result)
        if cached is None:
            cached = copy.deepcopy(self.cfg.get("latest_safety_result") or default_safety_result(self.cfg))
        return _normalize_safety(cached, self.cfg)

    def update_display_state(self, state):
        with self._lock:
            self.latest_display_state = copy.deepcopy(state or default_display_state(self.cfg))
            return copy.deepcopy(self.latest_display_state)

    def get_display_state(self):
        with self._lock:
            cached = copy.deepcopy(self.latest_display_state)
        if cached is None:
            cached = copy.deepcopy(self.cfg.get("latest_display_state") or default_display_state(self.cfg))
        return _normalize_display_state(cached, self.cfg)

    def update_health(self, health):
        with self._lock:
            self.latest_health = copy.deepcopy(health or {})
            return copy.deepcopy(self.latest_health)

    def snapshot(self):
        with self._lock:
            seq = self._seq
        return {
            "seq": seq,
            "mode": str(self.cfg.get("current_mode") or "action"),
            "main": self.get_main(),
            "safety": self.get_safety(),
            "display_state": self.get_display_state(),
            "health": copy.deepcopy(self.latest_health),
        }


def ensure_result_cache(ctx=None):
    if isinstance(ctx, ResultCache):
        return ctx
    cfg = resolve_cfg(ctx)
    if hasattr(ctx, "result_cache") and isinstance(ctx.result_cache, ResultCache):
        return ctx.result_cache
    if isinstance(ctx, dict) and isinstance(ctx.get("result_cache"), ResultCache):
        return ctx["result_cache"]
    if isinstance(cfg, dict):
        cache = cfg.get("_result_cache")
        if isinstance(cache, ResultCache):
            if isinstance(ctx, dict):
                ctx["result_cache"] = cache
            return cache
        cache = ResultCache(cfg)
        cfg["_result_cache"] = cache
        if isinstance(ctx, dict):
            ctx["result_cache"] = cache
        return cache
    return ResultCache({})


_default_cache = ResultCache({})


def update_main(result):
    return _default_cache.update_main(result)


def get_main():
    return _default_cache.get_main()


def update_safety(result):
    return _default_cache.update_safety(result)


def get_safety():
    return _default_cache.get_safety()


def update_display_state(state):
    return _default_cache.update_display_state(state)


def get_display_state():
    return _default_cache.get_display_state()


def snapshot():
    return _default_cache.snapshot()


def _normalize_main(payload, cfg):
    payload = dict(payload or default_main_result(cfg))
    payload["status"] = payload.get("status") or "ok"
    payload["action"] = str(payload.get("action") or "idle")
    payload["confidence"] = _float(payload.get("confidence"), 0.0)
    payload["id"] = _int(payload.get("id"), 0)
    payload["ts"] = _float(payload.get("ts"), time.time())
    payload["people"] = _int(cfg.get("latest_people_count", payload.get("people", 0)), 0)
    source = copy.deepcopy(payload.get("source") or cfg.get("latest_action_source") or {})
    payload["source"] = _normalize_source(source)
    return payload


def _normalize_source(source):
    default = default_action_source()
    source = dict(source or {})
    for name in ("wave", "heart", "thumb"):
        item = dict(source.get(name) or {})
        default[name].update(item)
        default[name]["active"] = bool(default[name].get("active"))
        default[name]["confidence"] = _float(default[name].get("confidence"), 0.0)
        default[name]["people"] = _int(default[name].get("people"), 0)
    default["wave"]["amplitude"] = _float(default["wave"].get("amplitude"), 0.0)
    level = default["wave"].get("amplitude_level")
    default["wave"]["amplitude_level"] = level if level in ("high", "low") else None
    default["heart"]["stale"] = bool(default["heart"].get("stale"))
    default["thumb"]["stale"] = bool(default["thumb"].get("stale"))
    expression = dict(source.get("expression") or {})
    default["expression"].update(expression)
    default["expression"]["label"] = str(default["expression"].get("label") or "neutral")
    default["expression"]["confidence"] = _float(default["expression"].get("confidence"), 0.0)
    default["expression"]["available"] = bool(default["expression"].get("available"))
    return default


def _normalize_safety(payload, cfg):
    payload = dict(payload or default_safety_result(cfg))
    raw_levels = payload.get("levels") or ["normal"]
    levels = [item for item in (str(value).lower() for value in raw_levels) if item in ("danger", "warning")]
    payload["levels"] = levels or ["normal"]
    cameras = payload.get("cameras") or []
    payload["people_count"] = max(0, _int(payload.get("people_count"), 0))
    payload["people_count_valid"] = bool(payload.get("people_count_valid", False))
    payload["people_count_status"] = str(payload.get("people_count_status") or "missing")
    payload["all_safety_people"] = max(0, _int(payload.get("all_safety_people"), sum(_int((camera or {}).get("people_count", 0), 0) for camera in cameras)))
    payload["fence_violation"] = bool(payload.get("fence_violation", payload.get("violation", False)))
    payload["violator_count"] = _int(payload.get("violator_count", 0), 0)
    payload["fence_ids"] = list(payload.get("fence_ids") or [])
    payload["fence_names"] = list(payload.get("fence_names") or [])
    crowd = dict(payload.get("crowd") or {})
    if isinstance(cameras, list):
        crowd.setdefault("camera_count", _int(payload.get("camera_count", len(cameras)), len(cameras)))
        crowd.setdefault("trigger_camera_ids", list(payload.get("trigger_camera_ids") or []))
        crowd.setdefault("violation", bool(payload.get("violation", False)))
    payload["crowd"] = crowd
    payload["fence"] = copy.deepcopy(payload.get("fence") or cfg.get("latest_fence_state") or {})
    events = payload.get("events") or []
    payload["events"] = events if isinstance(events, list) else []
    return payload


def _normalize_display_state(state, cfg):
    state = dict(state or default_display_state(cfg))
    screen = str(state.get("screen") or cfg.get("current_mode") or "action")
    state["screen"] = screen if screen in ("action", "story", "ar", "idle") else "action"
    state["message"] = str(state.get("message") or "")
    state["show_safety_banner"] = bool(state.get("show_safety_banner", False))
    try:
        threshold = int(state.get("crowd_threshold", cfg.get("default_crowd_threshold", cfg.get("safety_people_warning_threshold", 6))))
    except (TypeError, ValueError):
        threshold = 6
    state["crowd_threshold"] = max(1, threshold)
    return state


def _int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
