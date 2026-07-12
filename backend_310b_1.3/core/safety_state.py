def safety_1_people_status(camera, now, stale_after_default=3.0):
    if camera is None:
        return 0, False, "missing"
    error_kind = str(camera.get("error_kind") or "")
    if error_kind == "model":
        return 0, False, "model_error"
    if error_kind == "data":
        return 0, False, "data_error"
    if error_kind == "camera" or camera.get("opened") is False or camera.get("first_frame_ok") is False:
        return 0, False, "camera_unavailable"
    if not camera.get("detection_updated_at"):
        return 0, False, "waiting"
    stale_after = float(camera.get("stale_after_seconds", stale_after_default) or stale_after_default)
    updated_at = float(camera.get("updated_at", 0.0) or 0.0)
    if not updated_at or now - updated_at > stale_after:
        return 0, False, "stale"
    try:
        people_count = int(camera.get("people_count"))
    except (TypeError, ValueError):
        return 0, False, "data_error"
    if people_count < 0:
        return 0, False, "data_error"
    return people_count, True, "valid"


def build_safety_levels(danger_active, warning_active):
    levels = []
    if danger_active:
        levels.append("danger")
    if warning_active:
        levels.append("warning")
    if not levels:
        levels.append("normal")
    return levels
