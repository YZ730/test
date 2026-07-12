import os
from pathlib import Path
from urllib.parse import urlparse

import cv2


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
NETWORK_PREFIXES = ("rtsp://", "http://", "https://")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def resolve_video_source(source, base_dir=None):
    """Normalize a configured video source into a cv2.VideoCapture target."""
    raw_source = 0 if source in (None, "") else source
    base_path = Path(base_dir or Path(__file__).resolve().parent)

    if isinstance(raw_source, int):
        return _info(raw_source, raw_source, "usb")

    text = str(raw_source).strip()
    if text.isdigit():
        return _info(raw_source, int(text), "usb")

    lowered = text.lower()
    if lowered.startswith(NETWORK_PREFIXES):
        parsed = urlparse(text)
        if lowered.startswith("rtsp://"):
            source_type = "rtsp" if parsed.hostname in LOCAL_HOSTS else "ip_camera"
        else:
            source_type = "network_stream"
        return _info(raw_source, text, source_type)

    if text.startswith("/dev/video"):
        return _info(raw_source, text, "device_path", exists=Path(text).exists())

    path = Path(text)
    if not path.is_absolute():
        path = base_path / path
    suffix = path.suffix.lower()
    exists = path.exists()
    if suffix in VIDEO_EXTENSIONS:
        error = "" if exists else "video_source_missing:%s" % path
        return _info(raw_source, str(path), "local_video", exists=exists, error=error)

    error = "" if exists else "video_source_unrecognized_or_missing:%s" % text
    return _info(raw_source, str(path), "local_path", exists=exists, error=error)


def open_video_capture(source_info, width=None, height=None, fps=None, fourcc=None):
    """Open a VideoCapture using the best backend for the resolved source."""
    source_type = source_info.get("type")
    value = source_info.get("value")

    if source_type in ("rtsp", "ip_camera", "network_stream"):
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|stimeout;3000000|max_delay;500000",
        )
        cap = cv2.VideoCapture(value, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            cap = cv2.VideoCapture(value)
        _set_low_latency(cap)
        return cap

    if source_type == "usb":
        cap = cv2.VideoCapture(int(value), cv2.CAP_V4L2)
    elif source_type == "device_path":
        cap = cv2.VideoCapture(str(value), cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(str(value))

    _set_low_latency(cap)
    if source_type in ("usb", "device_path"):
        _set_camera_options(cap, width=width, height=height, fps=fps, fourcc=fourcc)
    return cap


def probe_video_capture(cap):
    return {
        "opened": bool(cap is not None and cap.isOpened()),
        "width": _safe_prop(cap, cv2.CAP_PROP_FRAME_WIDTH),
        "height": _safe_prop(cap, cv2.CAP_PROP_FRAME_HEIGHT),
        "fps": _safe_prop(cap, cv2.CAP_PROP_FPS),
    }


def describe_video_source(source_info):
    value = source_info.get("value")
    if source_info.get("type") in ("rtsp", "ip_camera", "network_stream"):
        value = redact_uri(str(value))
    return {
        "raw": str(source_info.get("raw")),
        "value": str(value),
        "type": source_info.get("type"),
        "exists": source_info.get("exists"),
        "error": source_info.get("error", ""),
    }


def redact_uri(uri):
    if not uri or "://" not in uri or "@" not in uri:
        return uri or ""
    scheme, rest = uri.split("://", 1)
    credentials, host = rest.split("@", 1)
    if ":" not in credentials:
        return "%s://***@%s" % (scheme, host)
    user = credentials.split(":", 1)[0]
    return "%s://%s:***@%s" % (scheme, user, host)


def _info(raw, value, source_type, exists=None, error=""):
    return {
        "raw": raw,
        "value": value,
        "type": source_type,
        "exists": exists,
        "error": error,
    }


def _set_low_latency(cap):
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass


def _set_camera_options(cap, width=None, height=None, fps=None, fourcc=None):
    if fourcc:
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(fourcc)[:4]))
        except Exception:
            pass
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    if fps:
        cap.set(cv2.CAP_PROP_FPS, int(fps))


def _safe_prop(cap, prop):
    try:
        value = float(cap.get(prop)) if cap is not None else 0.0
    except Exception:
        return 0.0
    return round(value, 3)
