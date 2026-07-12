import time
from collections import Counter, deque

from recognizers.expression.expression_mapping import normalize_expression_label


def select_expression_subject(face_boxes, frame_shape, cfg, now=None):
    """Select the interaction subject from face boxes using area + center score."""
    now = time.monotonic() if now is None else float(now)
    boxes = [_normalize_box(box) for box in (face_boxes or [])]
    boxes = [box for box in boxes if box is not None]
    if not boxes or frame_shape is None:
        cfg["_expression_subject"] = _empty_subject(len(boxes))
        return None, cfg["_expression_subject"]

    image_h, image_w = int(frame_shape[0]), int(frame_shape[1])
    if image_w <= 0 or image_h <= 0:
        cfg["_expression_subject"] = _empty_subject(len(boxes))
        return None, cfg["_expression_subject"]

    area_weight = float(cfg.get("expression_subject_area_weight", 0.6))
    center_weight = float(cfg.get("expression_subject_center_weight", 0.4))
    total_weight = max(area_weight + center_weight, 1e-6)
    area_weight /= total_weight
    center_weight /= total_weight

    scored = []
    max_area = max(max(1, box[2] * box[3]) for box in boxes)
    max_dist = ((image_w * 0.5) ** 2 + (image_h * 0.5) ** 2) ** 0.5
    max_dist = max(max_dist, 1e-6)
    for index, box in enumerate(boxes):
        x, y, w, h = box
        area_score = float(w * h) / float(max_area)
        cx = x + w * 0.5
        cy = y + h * 0.5
        dist = ((cx - image_w * 0.5) ** 2 + (cy - image_h * 0.5) ** 2) ** 0.5
        center_score = max(0.0, 1.0 - dist / max_dist)
        score = area_score * area_weight + center_score * center_weight
        scored.append({
            "index": index,
            "box": list(box),
            "score": round(float(score), 4),
            "area_score": round(float(area_score), 4),
            "center_score": round(float(center_score), 4),
        })

    best = max(scored, key=lambda item: item["score"])
    previous = cfg.get("_expression_subject") or {}
    selected = best
    reason = "area_center_weight"
    if _subject_still_present(previous, scored):
        current = _matching_subject(previous, scored)
        margin = float(cfg.get("expression_subject_switch_margin", 0.15))
        hold_seconds = float(cfg.get("expression_subject_hold_seconds", 1.5))
        switched_at = float(previous.get("selected_at_mono", now) or now)
        can_switch = now - switched_at >= hold_seconds
        enough_margin = best["score"] >= current["score"] * (1.0 + margin)
        if current["index"] != best["index"] and not (can_switch and enough_margin):
            selected = current
            reason = "hold_previous_subject"

    subject = dict(selected)
    subject.update({
        "candidate_count": len(scored),
        "candidates": scored,
        "reason": reason,
        "selected_at_mono": now if subject_changed(previous, selected) else previous.get("selected_at_mono", now),
    })
    cfg["_expression_subject"] = subject
    return tuple(subject["box"]), subject


class ExpressionStateMachine:
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else {}
        self.window = deque(maxlen=max(1, int(self.cfg.get("expression_window_size", 5))))
        self.stable_label = "neutral"
        self.stable_confidence = 0.0
        self.available = False
        self.last_seen_mono = 0.0
        self.last_switch_mono = 0.0

    def update(self, raw_expression, now=None):
        now = time.monotonic() if now is None else float(now)
        raw = dict(raw_expression or {})
        raw_label = normalize_expression_label(raw.get("label", "neutral"))
        raw_conf = float(raw.get("confidence", 0.0) or 0.0)
        raw_available = bool(raw.get("available", False))
        min_conf = float(self.cfg.get("expression_min_conf", 0.35))

        if raw_available and raw_conf >= min_conf and raw_label not in ("unknown", ""):
            self.window.append({"label": raw_label, "confidence": raw_conf, "at": now})
            self.last_seen_mono = now

        candidate_label, candidate_conf, stable_count = self._candidate()
        missing_hold = float(self.cfg.get("expression_missing_hold_seconds", 1.0))
        if now - self.last_seen_mono > missing_hold:
            self.stable_label = "neutral"
            self.stable_confidence = 0.0
            self.available = False
            self.window.clear()
        elif candidate_label:
            switch_hold = float(self.cfg.get("expression_switch_hold_seconds", 0.6))
            if self.stable_label == "neutral" or candidate_label == self.stable_label:
                self._switch(candidate_label, candidate_conf, now)
            elif now - self.last_switch_mono >= switch_hold:
                self._switch(candidate_label, candidate_conf, now)

        result = {
            "label": self.stable_label,
            "confidence": round(float(self.stable_confidence), 3),
            "available": bool(self.available),
            "raw_label": raw_label,
            "raw_confidence": round(float(raw_conf), 3),
            "raw_available": raw_available,
            "window_size": self.window.maxlen,
            "stable_count": int(stable_count),
            "face": raw.get("face"),
            "subject": raw.get("subject"),
        }
        self.cfg["_expression_window"] = list(self.window)
        self.cfg["_latest_expression_raw"] = raw
        self.cfg["_latest_expression"] = result
        return result

    def _candidate(self):
        if not self.window:
            return "", 0.0, 0
        counts = Counter(item["label"] for item in self.window)
        best_label = None
        best_count = -1
        best_conf = -1.0
        conf_weight = float(self.cfg.get("expression_confidence_weight", 1.0))
        for label, count in counts.items():
            confidences = [item["confidence"] for item in self.window if item["label"] == label]
            avg_conf = sum(confidences) / max(len(confidences), 1)
            weighted_conf = avg_conf * max(conf_weight, 0.0)
            if count > best_count or (count == best_count and weighted_conf > best_conf):
                best_label = label
                best_count = count
                best_conf = weighted_conf
        return best_label or "", float(best_conf), int(best_count)

    def _switch(self, label, confidence, now):
        if label != self.stable_label:
            self.last_switch_mono = now
        self.stable_label = label
        self.stable_confidence = confidence
        self.available = label not in ("neutral", "unknown", "")


def _normalize_box(box):
    if box is None or len(box) < 4:
        return None
    x, y, w, h = [int(round(float(v))) for v in box[:4]]
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def _empty_subject(candidate_count):
    return {
        "box": None,
        "score": 0.0,
        "area_score": 0.0,
        "center_score": 0.0,
        "candidate_count": int(candidate_count),
        "candidates": [],
        "reason": "no_face",
    }


def _matching_subject(previous, scored):
    previous_box = previous.get("box")
    if previous_box is None:
        return None
    return max(scored, key=lambda item: _iou(previous_box, item["box"]))


def _subject_still_present(previous, scored):
    if not previous or not scored or previous.get("box") is None:
        return False
    return _iou(previous.get("box"), _matching_subject(previous, scored)["box"]) >= 0.3


def subject_changed(previous, selected):
    if not previous or previous.get("box") is None:
        return True
    return _iou(previous.get("box"), selected.get("box")) < 0.3


def _iou(a, b):
    if a is None or b is None:
        return 0.0
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter + 1e-6
    return inter / union
