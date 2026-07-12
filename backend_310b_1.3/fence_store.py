import json
import os
import tempfile
import threading
from pathlib import Path


DEFAULT_FENCE_PATH = Path(__file__).resolve().parent / "data" / "fence" / "fence_area.json"
_LOCK = threading.RLock()


def _camera_map(payload):
    if not isinstance(payload, dict):
        return {}
    source = payload.get("cameras") if isinstance(payload.get("cameras"), dict) else payload
    result = {}
    for camera_id, entry in source.items():
        if camera_id in ("version", "cameras") or not isinstance(entry, dict):
            continue
        fences = entry.get("fences")
        if fences is None and entry.get("points") is not None:
            fences = [{
                "id": entry.get("id") or "danger_zone_1",
                "name": entry.get("name") or "禁入区 A",
                "type": "polygon",
                "enabled": True,
                "points": entry.get("points") or [],
            }]
        result[str(camera_id)] = {"fences": fences if isinstance(fences, list) else []}
    return result


def load_all_fences(path=DEFAULT_FENCE_PATH):
    path = Path(path)
    with _LOCK:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as stream:
            return _camera_map(json.load(stream))


def get_camera_fences(camera_id, path=DEFAULT_FENCE_PATH):
    return list((load_all_fences(path).get(str(camera_id)) or {}).get("fences") or [])


def save_camera_fences(camera_id, fences, path=DEFAULT_FENCE_PATH):
    path = Path(path)
    with _LOCK:
        cameras = load_all_fences(path)
        cameras[str(camera_id)] = {"fences": list(fences or [])}
        _atomic_write(path, {"version": 1, "cameras": cameras})
        return list(cameras[str(camera_id)]["fences"])


def clear_camera_fences(camera_id, path=DEFAULT_FENCE_PATH):
    return save_camera_fences(camera_id, [], path)


def _atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
