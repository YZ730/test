import os

import cv2
import numpy as np


EXPRESSION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

DEFAULT_EXPRESSION_ACTION_MAP = {
    "happy": "happy",
    "surprise": "surprise",
    "sad": "sad",
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "neutral": "neutral",
    "unknown": "idle",
}

EXPRESSION_ALIASES = {
    "far": "fear",
    "surprised": "surprise",
    "fearful": "fear",
    "scared": "fear",
    "smile": "happy",
}

_FACE_CASCADE_NAME = "haarcascade_frontalface_default.xml"


def normalize_expression(expression):
    if expression is None:
        return "unknown"
    value = str(expression).strip().lower()
    return EXPRESSION_ALIASES.get(value, value or "unknown")


def expression_to_action(expression, cfg=None):
    expression = normalize_expression(expression)
    if cfg is not None:
        override = cfg.get("expression_action_map", {})
        if expression in override:
            return str(override[expression])
    return DEFAULT_EXPRESSION_ACTION_MAP.get(expression, "idle")


def _face_cascade_candidates(cfg):
    configured = cfg.get("face_cascade_path")
    if configured:
        yield configured

    module_dir = os.path.dirname(os.path.abspath(__file__))
    yield os.path.join(module_dir, _FACE_CASCADE_NAME)

    cv2_data = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if cv2_data:
        yield os.path.join(cv2_data, _FACE_CASCADE_NAME)

    yield os.path.join("/usr/share/opencv4/haarcascades", _FACE_CASCADE_NAME)
    yield os.path.join("/usr/share/opencv/haarcascades", _FACE_CASCADE_NAME)


def load_face_detector(cfg):
    tried = []
    for cascade_path in _face_cascade_candidates(cfg):
        if not cascade_path or cascade_path in tried:
            continue
        tried.append(cascade_path)
        if not os.path.exists(cascade_path):
            continue
        detector = cv2.CascadeClassifier(cascade_path)
        if not detector.empty():
            cfg["_face_status"] = "cascade_loaded"
            cfg["_face_cascade_path"] = cascade_path
            return detector

    cfg["_face_status"] = "cascade_unavailable"
    cfg["_face_cascade_path"] = tried[-1] if tried else ""
    cfg["_face_cascade_tried"] = tried
    return None


def detect_largest_face(frame, cfg, detector=None):
    faces = detect_faces(frame, cfg, detector)
    if not faces:
        return None
    box = max(faces, key=lambda item: int(item[2]) * int(item[3]))
    cfg["_face_box"] = list(box)
    return tuple(box)


def detect_faces(frame, cfg, detector=None):
    detector = detector if detector is not None else cfg.get("_face_detector")
    if detector is None:
        cfg["_face_status"] = "detector_unavailable"
        cfg["_face_count"] = 0
        return []

    if frame is None or frame.size == 0:
        cfg["_face_status"] = "empty_frame"
        cfg["_face_count"] = 0
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    min_size = int(cfg.get("face_min_size", 80))
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=float(cfg.get("face_scale_factor", 1.1)),
        minNeighbors=int(cfg.get("face_min_neighbors", 5)),
        minSize=(min_size, min_size),
    )
    cfg["_face_count"] = int(len(faces))
    if len(faces) == 0:
        cfg["_face_status"] = "no_face"
        return []

    image_h, image_w = frame.shape[:2]
    normalized = []
    for face in faces:
        x, y, w, h = [int(v) for v in face]
        x = int(max(0, min(image_w - 1, x)))
        y = int(max(0, min(image_h - 1, y)))
        w = int(max(1, min(image_w - x, w)))
        h = int(max(1, min(image_h - y, h)))
        normalized.append((x, y, w, h))
    cfg["_face_status"] = "ok"
    cfg["_face_boxes"] = [list(face) for face in normalized]
    cfg["_face_box"] = list(max(normalized, key=lambda box: box[2] * box[3]))
    return normalized


def crop_face_for_expression(frame, box, cfg):
    if frame is None or box is None:
        cfg["_face_crop_status"] = "no_box"
        return None

    x, y, w, h = [int(v) for v in box]
    image_h, image_w = frame.shape[:2]
    padding = float(cfg.get("face_padding", 0.18))
    pad_x = int(round(w * padding))
    pad_y = int(round(h * padding))

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(image_w, x + w + pad_x)
    y2 = min(image_h, y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        cfg["_face_crop_status"] = "invalid_crop"
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        cfg["_face_crop_status"] = "empty_crop"
        return None

    cfg["_face_crop_status"] = "ok"
    cfg["_face_crop"] = [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]
    return crop


def preprocess_expression_face(face_bgr, cfg=None):
    if cfg is None:
        cfg = {}
    if face_bgr is None or face_bgr.size == 0:
        cfg["_expression_preprocess_status"] = "empty_face"
        return None

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if face_bgr.ndim == 3 else face_bgr
    resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    crops = []
    for y, x in ((0, 0), (0, 8), (8, 0), (8, 8), (4, 4)):
        crop = resized[y : y + 40, x : x + 40]
        crops.append(crop)
        crops.append(cv2.flip(crop, 1))

    batch = np.stack(crops).astype(np.float32) / (255.0 * 255.0)
    blob = np.ascontiguousarray(batch[:, None, :, :], dtype=np.float32)
    cfg["_expression_input_shape"] = str(blob.shape)
    cfg["_expression_preprocess_status"] = "ok"
    return blob


def softmax(values):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return values
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    denom = np.sum(exp_values)
    if denom <= 0:
        return np.zeros_like(values, dtype=np.float32)
    return exp_values / denom


def parse_expression_output(output, cfg=None):
    if cfg is None:
        cfg = {}
    labels = list(cfg.get("expression_labels", EXPRESSION_LABELS))
    num_labels = len(labels)

    if isinstance(output, (list, tuple)):
        if not output:
            cfg["_expression_status"] = "empty_output"
            return "unknown", 0.0
        output = output[0]

    pred = np.asarray(output, dtype=np.float32)
    cfg["_expression_output_shape"] = str(pred.shape)
    if pred.size < num_labels:
        cfg["_expression_status"] = "bad_output_size"
        return "unknown", 0.0

    logits = None
    if pred.ndim == 1:
        if pred.size == num_labels:
            logits = pred
        elif pred.size % num_labels == 0:
            logits = pred.reshape(-1, num_labels).mean(axis=0)
    elif pred.ndim == 2:
        if pred.shape[-1] == num_labels:
            logits = pred.mean(axis=0)
        elif pred.shape[0] == num_labels:
            logits = pred.mean(axis=1)
    elif pred.ndim >= 3:
        reshaped = pred.reshape(-1, pred.shape[-1])
        if reshaped.shape[-1] == num_labels:
            logits = reshaped.mean(axis=0)

    if logits is None or logits.size != num_labels:
        cfg["_expression_status"] = "bad_output_shape"
        return "unknown", 0.0

    probs = softmax(logits)
    if probs.size != num_labels:
        cfg["_expression_status"] = "bad_prob_shape"
        return "unknown", 0.0

    index = int(np.argmax(probs))
    expression = normalize_expression(labels[index])
    confidence = float(probs[index])
    cfg["_expression_status"] = "ok"
    cfg["_expression_raw"] = expression
    cfg["_expression_confidence"] = confidence
    return expression, confidence
