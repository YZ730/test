#!/usr/bin/env python3
"""Heart action detector for Ascend 310B headless deployments.

The module intentionally does not draw UI text or open OpenCV windows. It only
returns structured results so app_310b.py, camera.py, routes.py, or the frontend
can decide how to display "heart" and the confidence.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from npu_gate import npu_infer


INPUT_SIZE = 640
DEFAULT_MODEL_DIRS = (
    Path("/home/data/backend_310b/backend_310b/models"),
    Path.cwd(),
)
COCO_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


@dataclass
class LetterboxMeta:
    ratio: float
    pad_x: float
    pad_y: float
    original_width: int
    original_height: int
    input_size: int = INPUT_SIZE


@dataclass
class DetectionBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int = 0
    class_scores: Optional[List[float]] = None

    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def area(self) -> float:
        return self.width() * self.height()

    def center(self) -> Tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    def to_dict(self) -> Dict[str, Any]:
        item = {
            "bbox": [
                round(float(self.x1), 2),
                round(float(self.y1), 2),
                round(float(self.x2), 2),
                round(float(self.y2), 2),
            ],
            "confidence": round(float(self.score), 4),
            "class_id": int(self.class_id),
        }
        if self.class_scores is not None:
            item["class_scores"] = [round(float(value), 4) for value in self.class_scores]
        return item


@dataclass
class PoseResult:
    score: float
    bbox: DetectionBox
    keypoints: np.ndarray
    debug: Dict[str, Any]


def _resolve_model_path(model_path: Optional[str], file_name: str) -> str:
    if model_path:
        path = Path(model_path).expanduser()
        if path.exists():
            return str(path)
        raise FileNotFoundError(f"Model file not found: {path}")

    for root in DEFAULT_MODEL_DIRS:
        candidate = root / file_name
        if candidate.exists():
            return str(candidate)

    searched = ", ".join(str((root / file_name)) for root in DEFAULT_MODEL_DIRS)
    raise FileNotFoundError(f"Model file {file_name} not found. Searched: {searched}")


def _load_infer_session(device_id: int, model_path: str) -> Any:
    try:
        from ais_bench.infer.interface import InferSession
    except Exception as exc:  # pragma: no cover - depends on 310B runtime.
        raise RuntimeError(
            "ais_bench is required on Ascend 310B. Install ais_bench and run "
            "this file in the 310B Python environment."
        ) from exc

    return InferSession(device_id, model_path)


def _letterbox(frame: np.ndarray, input_size: int = INPUT_SIZE) -> Tuple[np.ndarray, LetterboxMeta]:
    if frame is None or frame.size == 0:
        raise ValueError("Input frame is empty")

    height, width = frame.shape[:2]
    ratio = min(input_size / float(width), input_size / float(height))
    new_width = int(round(width * ratio))
    new_height = int(round(height * ratio))

    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    pad_x = (input_size - new_width) / 2.0
    pad_y = (input_size - new_height) / 2.0
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))
    canvas[top : top + new_height, left : left + new_width] = resized

    return canvas, LetterboxMeta(
        ratio=ratio,
        pad_x=float(left),
        pad_y=float(top),
        original_width=width,
        original_height=height,
        input_size=input_size,
    )


def _preprocess(frame: np.ndarray, input_size: int = INPUT_SIZE) -> Tuple[np.ndarray, LetterboxMeta]:
    padded, meta = _letterbox(frame, input_size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(tensor, axis=0), meta


def _run_session(session: Any, tensor: np.ndarray) -> List[np.ndarray]:
    outputs = npu_infer(session, [tensor], task_name="main_hand")
    if isinstance(outputs, np.ndarray):
        return [outputs]
    if isinstance(outputs, (tuple, list)):
        return [np.asarray(output) for output in outputs]
    return [np.asarray(outputs)]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-values))


def _as_candidate_rows(outputs: Sequence[np.ndarray]) -> np.ndarray:
    rows: List[np.ndarray] = []
    for output in outputs:
        arr = np.asarray(output)
        arr = np.squeeze(arr)
        if arr.size == 0:
            continue

        if arr.ndim == 1:
            if arr.shape[0] >= 5:
                rows.append(arr.reshape(1, -1))
            continue

        if arr.ndim == 2:
            candidate = arr
        else:
            last_dim = arr.shape[-1]
            if last_dim >= 5:
                candidate = arr.reshape(-1, last_dim)
            elif arr.shape[0] >= 5:
                candidate = arr.reshape(arr.shape[0], -1)
            else:
                continue

        if candidate.ndim != 2:
            continue

        rows_count, cols_count = candidate.shape
        if 5 <= rows_count <= 256 and cols_count > rows_count and cols_count >= 100:
            candidate = candidate.T

        if candidate.shape[1] >= 5:
            rows.append(candidate.astype(np.float32, copy=False))

    if not rows:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(rows, axis=0)


def _output_shapes(outputs: Sequence[np.ndarray]) -> List[List[int]]:
    return [list(np.asarray(output).shape) for output in outputs]


def _clip_box(box: Tuple[float, float, float, float], meta: LetterboxMeta) -> Optional[Tuple[float, float, float, float]]:
    x1, y1, x2, y2 = box
    x1 = (x1 - meta.pad_x) / meta.ratio
    y1 = (y1 - meta.pad_y) / meta.ratio
    x2 = (x2 - meta.pad_x) / meta.ratio
    y2 = (y2 - meta.pad_y) / meta.ratio

    x1 = max(0.0, min(float(meta.original_width - 1), x1))
    y1 = max(0.0, min(float(meta.original_height - 1), y1))
    x2 = max(0.0, min(float(meta.original_width - 1), x2))
    y2 = max(0.0, min(float(meta.original_height - 1), y2))

    if x2 <= x1 or y2 <= y1:
        return None
    if (x2 - x1) < 3.0 or (y2 - y1) < 3.0:
        return None
    return x1, y1, x2, y2


def _row_score_class_scores(row: np.ndarray) -> Tuple[float, int, Optional[List[float]], float]:
    if row.shape[0] == 5:
        score = float(row[4])
        return score, 0, None, score

    if row.shape[0] == 6:
        score = float(row[4])
        class_value = float(row[5])
        class_id = int(round(class_value)) if class_value >= 1.0 else 0
        return score, class_id, None, score

    tail = row[4:]
    if tail.size == 1:
        score = float(tail[0])
        return score, 0, None, score

    objectness = float(tail[0])
    class_scores = tail[1:]
    if class_scores.size == 0:
        return objectness, 0, None, objectness

    if np.nanmax(class_scores) > 1.0 or np.nanmin(class_scores) < 0.0:
        class_scores = _sigmoid(class_scores)
    class_id = int(np.nanargmax(class_scores))
    cls_score = float(class_scores[class_id])

    if 0.0 <= objectness <= 1.0:
        score = objectness * cls_score
    else:
        score = cls_score
    return score, class_id, [float(value) for value in class_scores], cls_score


def _row_score_and_class(row: np.ndarray) -> Tuple[float, int]:
    score, class_id, _, _ = _row_score_class_scores(row)
    return score, class_id


def _decode_box(row: np.ndarray, meta: LetterboxMeta, coord_format: str = "auto") -> Optional[Tuple[float, float, float, float]]:
    a, b, c, d = [float(v) for v in row[:4]]

    if max(abs(a), abs(b), abs(c), abs(d)) <= 2.0:
        a *= meta.input_size
        b *= meta.input_size
        c *= meta.input_size
        d *= meta.input_size

    if coord_format == "xyxy":
        candidates = [(a, b, c, d)]
    elif coord_format == "xywh":
        candidates = [(a - c / 2.0, b - d / 2.0, a + c / 2.0, b + d / 2.0)]
    else:
        candidates = []
        if c > a and d > b:
            candidates.append((a, b, c, d))
        candidates.append((a - c / 2.0, b - d / 2.0, a + c / 2.0, b + d / 2.0))

    best_box: Optional[Tuple[float, float, float, float]] = None
    best_area = -1.0
    for candidate in candidates:
        clipped = _clip_box(candidate, meta)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best_box = clipped
    return best_box


def _decode_keypoints(raw_kpts: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    keypoints = raw_kpts.reshape(17, 3).astype(np.float32).copy()
    if keypoints.size == 0:
        return keypoints

    max_xy = float(np.nanmax(np.abs(keypoints[:, :2])))
    if max_xy <= 2.0:
        keypoints[:, :2] *= float(meta.input_size)

    keypoints[:, 0] = (keypoints[:, 0] - meta.pad_x) / meta.ratio
    keypoints[:, 1] = (keypoints[:, 1] - meta.pad_y) / meta.ratio
    keypoints[:, 0] = np.clip(keypoints[:, 0], 0.0, float(meta.original_width - 1))
    keypoints[:, 1] = np.clip(keypoints[:, 1], 0.0, float(meta.original_height - 1))

    if np.nanmax(keypoints[:, 2]) > 1.0 or np.nanmin(keypoints[:, 2]) < 0.0:
        keypoints[:, 2] = _sigmoid(keypoints[:, 2])
    keypoints[:, 2] = np.clip(keypoints[:, 2], 0.0, 1.0)
    return keypoints


def _keypoint_spread(keypoints: np.ndarray, threshold: float = 0.2) -> Tuple[float, float]:
    valid = keypoints[:, 2] >= threshold
    if int(np.sum(valid)) < 2:
        return 0.0, 0.0
    xs = keypoints[valid, 0]
    ys = keypoints[valid, 1]
    return float(np.max(xs) - np.min(xs)), float(np.max(ys) - np.min(ys))


def _keypoints_near_box_score(keypoints: np.ndarray, bbox: DetectionBox, margin_ratio: float = 0.35) -> float:
    valid = keypoints[:, 2] >= 0.2
    if int(np.sum(valid)) == 0:
        return 0.0
    margin_x = max(25.0, bbox.width() * margin_ratio)
    margin_y = max(25.0, bbox.height() * margin_ratio)
    x1 = bbox.x1 - margin_x
    y1 = bbox.y1 - margin_y
    x2 = bbox.x2 + margin_x
    y2 = bbox.y2 + margin_y
    pts = keypoints[valid]
    inside = (pts[:, 0] >= x1) & (pts[:, 0] <= x2) & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
    return float(np.mean(inside))


def _validate_pose_keypoints(keypoints: np.ndarray, bbox: DetectionBox) -> Tuple[bool, Dict[str, Any]]:
    valid_count = int(np.sum(keypoints[:, 2] >= 0.2))
    spread_x, spread_y = _keypoint_spread(keypoints)
    near_box = _keypoints_near_box_score(keypoints, bbox)
    left_top_count = int(np.sum((keypoints[:, 2] >= 0.2) & (keypoints[:, 0] < 40.0) & (keypoints[:, 1] < 40.0)))
    required_ok = all(_point_valid(keypoints, idx, 0.2) for idx in (5, 6))

    min_spread_x = max(20.0, bbox.width() * 0.10)
    min_spread_y = max(20.0, bbox.height() * 0.10)
    ok = (
        valid_count >= 5
        and spread_x >= min_spread_x
        and spread_y >= min_spread_y
        and near_box >= 0.55
        and left_top_count <= max(1, valid_count // 3)
        and required_ok
    )
    return ok, {
        "valid_keypoint_count": valid_count,
        "keypoint_spread": [round(spread_x, 2), round(spread_y, 2)],
        "keypoint_near_box_ratio": round(near_box, 4),
        "left_top_keypoint_count": left_top_count,
        "required_shoulders_ok": required_ok,
    }


def _pose_score_from_row(row: np.ndarray, keypoint_start: int) -> float:
    if row.shape[0] <= 4:
        return 0.0
    score_values = row[4:keypoint_start]
    if score_values.size == 0:
        score = float(row[4])
    elif score_values.size == 1:
        score = float(score_values[0])
    else:
        finite = score_values[np.isfinite(score_values)]
        if finite.size == 0:
            return 0.0
        score = float(np.nanmax(finite))
    if score > 1.0 or score < 0.0:
        score = float(_sigmoid(np.asarray([score], dtype=np.float32))[0])
    return score


def _candidate_keypoint_starts(row_length: int) -> List[Tuple[int, str]]:
    starts: List[Tuple[int, str]] = []
    last_start = row_length - 17 * 3
    if last_start >= 5:
        starts.append((last_start, "last_51"))
    if row_length >= 56:
        starts.append((5, "offset_5"))
    if row_length >= 57:
        starts.append((6, "offset_6"))

    unique: List[Tuple[int, str]] = []
    seen = set()
    for start, name in starts:
        if start in seen or start < 0 or start + 17 * 3 > row_length:
            continue
        seen.add(start)
        unique.append((start, name))
    return unique


def _iou(a: DetectionBox, b: DetectionBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a.area() + b.area() - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _nms(boxes: Sequence[DetectionBox], iou_threshold: float) -> List[DetectionBox]:
    ordered = sorted(boxes, key=lambda box: box.score, reverse=True)
    kept: List[DetectionBox] = []
    for box in ordered:
        if all(_iou(box, kept_box) <= iou_threshold for kept_box in kept):
            kept.append(box)
    return kept


def _decode_detection_boxes(
    outputs: Sequence[np.ndarray],
    meta: LetterboxMeta,
    conf_threshold: float,
    iou_threshold: float,
    coord_format: str = "auto",
    keep_class_scores: bool = False,
) -> List[DetectionBox]:
    rows = _as_candidate_rows(outputs)
    boxes: List[DetectionBox] = []

    for row in rows:
        if row.shape[0] < 5 or not np.all(np.isfinite(row[:5])):
            continue

        score, class_id, class_scores, _ = _row_score_class_scores(row)
        if not math.isfinite(score):
            continue
        if score > 1.0:
            score = float(_sigmoid(np.asarray([score], dtype=np.float32))[0])
        if score < conf_threshold:
            continue

        decoded = _decode_box(row, meta, coord_format=coord_format)
        if decoded is None:
            continue
        x1, y1, x2, y2 = decoded
        boxes.append(
            DetectionBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                score=score,
                class_id=class_id,
                class_scores=class_scores if keep_class_scores else None,
            )
        )

    return _nms(boxes, iou_threshold)


class _HandBoxDetector:
    """YOLOv10 hand box detector. The OM input is fixed at 1x3x640x640."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device_id: int = 0,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        self.model_path = _resolve_model_path(model_path, "hand_pose.om")
        self.session = _load_infer_session(device_id, self.model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def detect(self, frame: np.ndarray) -> List[DetectionBox]:
        tensor, meta = _preprocess(frame, INPUT_SIZE)
        outputs = _run_session(self.session, tensor)
        return _decode_detection_boxes(
            outputs,
            meta,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            coord_format="auto",
            keep_class_scores=True,
        )


class _PoseDetector:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device_id: int = 0,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        self.model_path = _resolve_model_path(model_path, "yolo26s-pose.om")
        self.session = _load_infer_session(device_id, self.model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.last_debug: Dict[str, Any] = {}

    def detect_best(self, frame: np.ndarray) -> Optional[PoseResult]:
        tensor, meta = _preprocess(frame, INPUT_SIZE)
        outputs = _run_session(self.session, tensor)
        raw_shapes = _output_shapes(outputs)
        rows = _as_candidate_rows(outputs)
        self.last_debug = {
            "raw_output_shapes": raw_shapes,
            "candidate_rows_shape": list(rows.shape),
            "layout_valid": False,
            "pose_layout": "none",
            "keypoint_start": None,
        }
        poses: List[PoseResult] = []

        for row in rows:
            if row.shape[0] < 56 or not np.all(np.isfinite(row[:5])):
                continue

            decoded = _decode_box(row, meta, coord_format="auto")
            if decoded is None:
                continue
            x1, y1, x2, y2 = decoded
            best_candidate: Optional[PoseResult] = None
            best_candidate_score = -1.0

            for keypoint_start, layout_name in _candidate_keypoint_starts(row.shape[0]):
                if not np.all(np.isfinite(row[keypoint_start : keypoint_start + 17 * 3])):
                    continue
                score = _pose_score_from_row(row, keypoint_start)
                if score < self.conf_threshold:
                    continue

                bbox = DetectionBox(x1=x1, y1=y1, x2=x2, y2=y2, score=score, class_id=0)
                raw_kpts = row[keypoint_start : keypoint_start + 17 * 3]
                keypoints = _decode_keypoints(raw_kpts, meta)
                valid, layout_debug = _validate_pose_keypoints(keypoints, bbox)
                debug = {
                    "raw_output_shapes": raw_shapes,
                    "pose_vector_length": int(row.shape[0]),
                    "pose_layout": layout_name,
                    "keypoint_start": int(keypoint_start),
                    "layout_valid": bool(valid),
                }
                debug.update(layout_debug)
                if not valid:
                    continue

                candidate_score = score * max(1.0, bbox.area()) * max(0.1, layout_debug["keypoint_near_box_ratio"])
                if candidate_score > best_candidate_score:
                    best_candidate_score = candidate_score
                    best_candidate = PoseResult(score=score, bbox=bbox, keypoints=keypoints, debug=debug)

            if best_candidate is not None:
                poses.append(best_candidate)

        if not poses:
            return None
        poses.sort(key=lambda pose: pose.score * max(1.0, pose.bbox.area()), reverse=True)
        self.last_debug = dict(poses[0].debug)
        return poses[0]


def _point_valid(keypoints: np.ndarray, index: int, threshold: float) -> bool:
    return keypoints.shape[0] > index and float(keypoints[index, 2]) >= threshold


def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _box_center_in_region(box: DetectionBox, region: Tuple[float, float, float, float]) -> bool:
    cx, cy = box.center()
    x1, y1, x2, y2 = region
    return x1 <= cx <= x2 and y1 <= cy <= y2


def _box_region_overlap(box: DetectionBox, region: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = region
    ix1 = max(box.x1, x1)
    iy1 = max(box.y1, y1)
    ix2 = min(box.x2, x2)
    iy2 = min(box.y2, y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max(1.0, box.area())


def _make_chest_region(pose: PoseResult, frame_shape: Tuple[int, int, int]) -> Optional[Tuple[float, float, float, float]]:
    kpts = pose.keypoints
    if not (_point_valid(kpts, 5, 0.2) and _point_valid(kpts, 6, 0.2)):
        return None

    left_shoulder = (float(kpts[5, 0]), float(kpts[5, 1]))
    right_shoulder = (float(kpts[6, 0]), float(kpts[6, 1]))
    shoulder_width = max(20.0, _distance(left_shoulder, right_shoulder))
    shoulder_mid_x = 0.5 * (left_shoulder[0] + right_shoulder[0])
    shoulder_mid_y = 0.5 * (left_shoulder[1] + right_shoulder[1])

    if _point_valid(kpts, 11, 0.2) and _point_valid(kpts, 12, 0.2):
        hip_mid_y = 0.5 * (float(kpts[11, 1]) + float(kpts[12, 1]))
        torso_height = max(shoulder_width, hip_mid_y - shoulder_mid_y)
    else:
        torso_height = max(shoulder_width * 1.25, pose.bbox.height() * 0.45)

    height, width = frame_shape[:2]
    x1 = max(0.0, shoulder_mid_x - shoulder_width * 0.95)
    x2 = min(float(width - 1), shoulder_mid_x + shoulder_width * 0.95)
    y1 = max(0.0, shoulder_mid_y - torso_height * 0.10)
    y2 = min(float(height - 1), shoulder_mid_y + torso_height * 0.72)
    return x1, y1, x2, y2


def _make_pose_region(pose: PoseResult, frame_shape: Tuple[int, int, int], padding_ratio: float = 0.18) -> Optional[Tuple[float, float, float, float]]:
    height, width = frame_shape[:2]
    box = pose.bbox
    if box.width() <= 0.0 or box.height() <= 0.0:
        return None

    pad_x = max(24.0, box.width() * padding_ratio)
    pad_y = max(24.0, box.height() * padding_ratio)
    return (
        max(0.0, box.x1 - pad_x),
        max(0.0, box.y1 - pad_y),
        min(float(width - 1), box.x2 + pad_x),
        min(float(height - 1), box.y2 + pad_y),
    )


def _pose_heart_debug(pose: PoseResult, chest_region: Optional[Tuple[float, float, float, float]] = None) -> Dict[str, Any]:
    base_debug = dict(getattr(pose, "debug", {}) or {})
    kpts = pose.keypoints
    required = (5, 6, 9, 10)
    if not all(_point_valid(kpts, idx, 0.2) for idx in required):
        base_debug.update({
            "score": 0.0,
            "shoulder_width": 0.0,
            "wrist_distance": 0.0,
            "wrist_mid": None,
            "close_score": 0.0,
            "vertical_score": 0.0,
            "horizontal_score": 0.0,
            "wrist_confidence": 0.0,
            "missing_required_keypoints": [idx for idx in required if not _point_valid(kpts, idx, 0.2)],
        })
        return base_debug

    left_shoulder = (float(kpts[5, 0]), float(kpts[5, 1]))
    right_shoulder = (float(kpts[6, 0]), float(kpts[6, 1]))
    left_wrist = (float(kpts[9, 0]), float(kpts[9, 1]))
    right_wrist = (float(kpts[10, 0]), float(kpts[10, 1]))

    shoulder_width = max(20.0, _distance(left_shoulder, right_shoulder))
    shoulder_mid = (0.5 * (left_shoulder[0] + right_shoulder[0]), 0.5 * (left_shoulder[1] + right_shoulder[1]))
    wrist_mid = (0.5 * (left_wrist[0] + right_wrist[0]), 0.5 * (left_wrist[1] + right_wrist[1]))
    wrist_distance = _distance(left_wrist, right_wrist)

    close_score = np.clip(1.0 - wrist_distance / (shoulder_width * 0.95), 0.0, 1.0)
    vertical_target = shoulder_mid[1] + shoulder_width * 0.35
    vertical_score = np.clip(1.0 - abs(wrist_mid[1] - vertical_target) / (shoulder_width * 0.75), 0.0, 1.0)
    horizontal_score = np.clip(1.0 - abs(wrist_mid[0] - shoulder_mid[0]) / (shoulder_width * 0.85), 0.0, 1.0)

    wrist_conf = min(float(kpts[9, 2]), float(kpts[10, 2]))
    wrists_in_chest = False
    if chest_region is not None:
        x1, y1, x2, y2 = chest_region
        wrists_in_chest = (
            x1 <= left_wrist[0] <= x2
            and y1 <= left_wrist[1] <= y2
            and x1 <= right_wrist[0] <= x2
            and y1 <= right_wrist[1] <= y2
        )

    wrist_distance_ratio = wrist_distance / shoulder_width
    pose_gate = (
        close_score >= 0.50
        and vertical_score >= 0.35
        and horizontal_score >= 0.30
        and wrist_conf >= 0.20
        and wrists_in_chest
    )
    if pose_gate:
        score = float((0.52 * close_score + 0.28 * vertical_score + 0.20 * horizontal_score) * wrist_conf)
    else:
        score = 0.0
    base_debug.update({
        "score": round(score, 4),
        "shoulder_width": round(float(shoulder_width), 2),
        "wrist_distance": round(float(wrist_distance), 2),
        "wrist_distance_ratio": round(float(wrist_distance_ratio), 4),
        "wrist_mid": [round(float(wrist_mid[0]), 2), round(float(wrist_mid[1]), 2)],
        "close_score": round(float(close_score), 4),
        "vertical_score": round(float(vertical_score), 4),
        "horizontal_score": round(float(horizontal_score), 4),
        "wrist_confidence": round(float(wrist_conf), 4),
        "wrists_in_chest": bool(wrists_in_chest),
        "pose_heart_gate": bool(pose_gate),
        "missing_required_keypoints": [],
    })
    return base_debug


def _score_pose_heart(pose: PoseResult) -> float:
    return float(_pose_heart_debug(pose)["score"])


def _score_hand_boxes(
    hand_boxes: Sequence[DetectionBox], chest_region: Tuple[float, float, float, float]
) -> Tuple[float, Dict[str, Any]]:
    scored_boxes: List[Tuple[DetectionBox, float]] = []
    for box in hand_boxes:
        center_inside = _box_center_in_region(box, chest_region)
        overlap = _box_region_overlap(box, chest_region)
        if center_inside or overlap >= 0.08:
            scored_boxes.append((box, overlap))

    if not scored_boxes:
        return 0.0, {
            "chest_overlap": 0.0,
            "chest_hand_box_count": 0,
            "best_single_box_score": 0.0,
            "best_pair_score": 0.0,
            "hand_pair_close_score": 0.0,
            "hand_pair_center_distance": 0.0,
            "hand_heart_gate": False,
        }

    best_overlap = max(overlap for _, overlap in scored_boxes)
    best_single = max(float(box.score) * (0.30 + 0.35 * min(1.0, overlap / 0.45)) for box, overlap in scored_boxes)
    if len(scored_boxes) == 1:
        score = float(min(0.38, best_single))
        return score, {
            "chest_overlap": round(float(best_overlap), 4),
            "chest_hand_box_count": 1,
            "best_single_box_score": round(float(best_single), 4),
            "best_pair_score": 0.0,
            "hand_pair_close_score": 0.0,
            "hand_pair_center_distance": 0.0,
            "hand_heart_gate": False,
        }

    chest_boxes = [box for box, _ in sorted(scored_boxes, key=lambda item: item[0].score, reverse=True)[:4]]
    x1, y1, x2, y2 = chest_region
    region_width = max(20.0, x2 - x1)
    best_pair = 0.0
    best_pair_close = 0.0
    best_pair_distance = 0.0
    for i, left in enumerate(chest_boxes):
        for right in chest_boxes[i + 1 :]:
            center_distance = _distance(left.center(), right.center())
            close_score = np.clip(1.0 - center_distance / (region_width * 0.55), 0.0, 1.0)
            confidence = math.sqrt(max(0.0, left.score * right.score))
            pair_score = float((0.45 * confidence + 0.55 * close_score) if close_score >= 0.45 else 0.0)
            if pair_score > best_pair:
                best_pair = pair_score
                best_pair_close = float(close_score)
                best_pair_distance = float(center_distance)

    hand_gate = bool(best_pair_close >= 0.45)
    score = float(max(min(0.38, best_single), best_pair))
    return score, {
        "chest_overlap": round(float(best_overlap), 4),
        "chest_hand_box_count": len(scored_boxes),
        "best_single_box_score": round(float(best_single), 4),
        "best_pair_score": round(float(best_pair), 4),
        "hand_pair_close_score": round(float(best_pair_close), 4),
        "hand_pair_center_distance": round(float(best_pair_distance), 2),
        "hand_heart_gate": hand_gate,
    }


def _gesture_heart_score(
    hand_boxes: Sequence[DetectionBox],
    chest_region: Tuple[float, float, float, float],
    heart_class_ids: Sequence[int],
) -> Tuple[float, Dict[str, Any]]:
    heart_id_set = {int(class_id) for class_id in heart_class_ids}
    best_score = 0.0
    best_class_id: Optional[int] = None
    best_predicted_class_id: Optional[int] = None
    best_overlap = 0.0
    best_box_conf = 0.0
    candidates: List[Dict[str, Any]] = []

    for box in hand_boxes:
        overlap = _box_region_overlap(box, chest_region)
        if not _box_center_in_region(box, chest_region) and overlap < 0.04:
            continue

        if box.class_scores:
            predicted_class_id = int(box.class_id)
            if predicted_class_id not in heart_id_set:
                candidates.append(
                    {
                        "predicted_class_id": predicted_class_id,
                        "accepted": False,
                        "box_confidence": round(float(box.score), 4),
                        "overlap": round(float(overlap), 4),
                    }
                )
                continue
            class_id = predicted_class_id
            cls_score = float(box.score)
        else:
            class_id = int(box.class_id)
            if class_id not in heart_id_set:
                candidates.append(
                    {
                        "predicted_class_id": class_id,
                        "accepted": False,
                        "box_confidence": round(float(box.score), 4),
                        "overlap": round(float(overlap), 4),
                    }
                )
                continue
            cls_score = float(box.score)

        overlap_factor = 0.65 + 0.35 * min(1.0, overlap / 0.30)
        score = float(cls_score * overlap_factor)
        candidates.append(
            {
                "class_id": class_id,
                "predicted_class_id": class_id,
                "accepted": True,
                "score": round(score, 4),
                "class_score": round(float(cls_score), 4),
                "box_confidence": round(float(box.score), 4),
                "overlap": round(float(overlap), 4),
            }
        )
        if score > best_score:
            best_score = score
            best_class_id = class_id
            best_predicted_class_id = class_id
            best_overlap = overlap
            best_box_conf = float(box.score)

    return best_score, {
        "gesture_heart_score": round(float(best_score), 4),
        "gesture_heart_class_id": best_class_id,
        "gesture_predicted_class_id": best_predicted_class_id,
        "gesture_heart_overlap": round(float(best_overlap), 4),
        "gesture_heart_box_confidence": round(float(best_box_conf), 4),
        "gesture_candidates": candidates[:6],
        "heart_class_ids": [int(class_id) for class_id in heart_class_ids],
        "gesture_class_gate": best_class_id is not None,
    }


def _gesture_class_region_score(
    hand_boxes: Sequence[DetectionBox],
    region: Optional[Tuple[float, float, float, float]],
    class_ids: Sequence[int],
    prefix: str,
    min_overlap: float = 0.01,
) -> Tuple[float, Dict[str, Any]]:
    class_id_set = {int(class_id) for class_id in class_ids}
    best_score = 0.0
    best_class_id: Optional[int] = None
    best_predicted_class_id: Optional[int] = None
    best_overlap = 0.0
    best_box_conf = 0.0
    best_region_gate = False
    candidates: List[Dict[str, Any]] = []

    for box in hand_boxes:
        overlap = _box_region_overlap(box, region) if region is not None else 0.0
        center_inside = _box_center_in_region(box, region) if region is not None else True
        region_gate = bool(region is None or center_inside or overlap >= min_overlap)

        predicted_class_id = int(box.class_id)
        accepted_class = predicted_class_id in class_id_set
        if not region_gate or not accepted_class:
            candidates.append(
                {
                    "predicted_class_id": predicted_class_id,
                    "accepted": False,
                    "region_gate": region_gate,
                    "box_confidence": round(float(box.score), 4),
                    "overlap": round(float(overlap), 4),
                }
            )
            continue

        overlap_factor = 0.70 + 0.30 * min(1.0, overlap / 0.20)
        score = float(box.score * overlap_factor)
        candidates.append(
            {
                "class_id": predicted_class_id,
                "predicted_class_id": predicted_class_id,
                "accepted": True,
                "region_gate": region_gate,
                "score": round(score, 4),
                "box_confidence": round(float(box.score), 4),
                "overlap": round(float(overlap), 4),
            }
        )
        if score > best_score:
            best_score = score
            best_class_id = predicted_class_id
            best_predicted_class_id = predicted_class_id
            best_overlap = overlap
            best_box_conf = float(box.score)
            best_region_gate = region_gate

    return best_score, {
        f"{prefix}_score": round(float(best_score), 4),
        f"{prefix}_class_id": best_class_id,
        f"{prefix}_predicted_class_id": best_predicted_class_id,
        f"{prefix}_overlap": round(float(best_overlap), 4),
        f"{prefix}_box_confidence": round(float(best_box_conf), 4),
        f"{prefix}_candidates": candidates[:6],
        f"{prefix}_class_ids": [int(class_id) for class_id in class_ids],
        f"{prefix}_class_gate": best_class_id is not None,
        f"{prefix}_region_gate": bool(best_region_gate),
    }


def _pose_box_to_dict(pose: Optional[PoseResult]) -> Optional[Dict[str, Any]]:
    if pose is None:
        return None
    return pose.bbox.to_dict()


def _pose_keypoints_to_dict(pose: Optional[PoseResult], threshold: float = 0.2) -> List[Dict[str, Any]]:
    if pose is None:
        return []

    items: List[Dict[str, Any]] = []
    for index, point in enumerate(pose.keypoints):
        confidence = float(point[2])
        items.append(
            {
                "index": index,
                "name": COCO_KEYPOINT_NAMES[index] if index < len(COCO_KEYPOINT_NAMES) else str(index),
                "x": round(float(point[0]), 2),
                "y": round(float(point[1]), 2),
                "confidence": round(confidence, 4),
                "valid": confidence >= threshold,
            }
        )
    return items


def _region_to_list(region: Optional[Tuple[float, float, float, float]]) -> Optional[List[float]]:
    if region is None:
        return None
    return [round(float(value), 2) for value in region]


def _pose_from_people(people: Any) -> Optional[PoseResult]:
    if people is None:
        return None
    if isinstance(people, dict):
        people = [people]

    poses: List[PoseResult] = []
    for person in people:
        if not isinstance(person, dict):
            continue
        bbox_values = person.get("bbox")
        keypoints_values = person.get("keypoints")
        if bbox_values is None or keypoints_values is None:
            continue

        bbox_arr = np.asarray(bbox_values, dtype=np.float32).reshape(-1)
        keypoints = np.asarray(keypoints_values, dtype=np.float32)
        if bbox_arr.size < 4 or keypoints.size < 17 * 3:
            continue

        keypoints = keypoints.reshape(-1, 3)[:17]
        score = float(person.get("score", 0.0) or 0.0)
        box = DetectionBox(
            x1=float(bbox_arr[0]),
            y1=float(bbox_arr[1]),
            x2=float(bbox_arr[2]),
            y2=float(bbox_arr[3]),
            score=score,
            class_id=int(person.get("class_id", 0) or 0),
        )
        valid_count = int(np.count_nonzero(keypoints[:, 2] >= 0.2))
        poses.append(
            PoseResult(
                score=score,
                bbox=box,
                keypoints=keypoints,
                debug={
                    "pose_source": "camera_parse_pose_output",
                    "layout_valid": True,
                    "valid_keypoint_count": valid_count,
                },
            )
        )

    if not poses:
        return None
    poses.sort(key=lambda pose: pose.score * max(1.0, pose.bbox.area()), reverse=True)
    return poses[0]


class HeartActionDetector:
    """Detect the chest-level heart gesture and return action/confidence JSON."""

    def __init__(
        self,
        pose_model_path: Optional[str] = None,
        hand_model_path: Optional[str] = None,
        device_id: int = 0,
        conf_threshold: float = 0.25,
        heart_threshold: float = 0.55,
        thumb_threshold: float = 0.55,
        iou_threshold: float = 0.45,
        heart_class_ids: Optional[Sequence[int]] = None,
        thumb_class_ids: Optional[Sequence[int]] = None,
        load_pose: bool = True,
    ) -> None:
        self.heart_threshold = heart_threshold
        self.thumb_threshold = thumb_threshold
        self.heart_class_ids = tuple(int(class_id) for class_id in (heart_class_ids if heart_class_ids is not None else (8, 9)))
        self.thumb_class_ids = tuple(int(class_id) for class_id in (thumb_class_ids if thumb_class_ids is not None else (16,)))
        self.pose_detector: Optional[_PoseDetector] = None
        self.hand_detector: Optional[_HandBoxDetector] = None
        self.pose_model_error = ""
        self.hand_model_error = ""
        self.latest_result: Dict[str, Any] = self._result("none", 0.0, [], 0.0, 0.0, "not_run")

        if load_pose:
            try:
                self.pose_detector = _PoseDetector(
                    model_path=pose_model_path,
                    device_id=device_id,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                )
            except Exception as exc:  # pragma: no cover - depends on 310B runtime.
                self.pose_model_error = f"{exc.__class__.__name__}:{exc}"

        try:
            self.hand_detector = _HandBoxDetector(
                model_path=hand_model_path,
                device_id=device_id,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
        except Exception as exc:  # pragma: no cover - depends on 310B runtime.
            self.hand_model_error = f"{exc.__class__.__name__}:{exc}"

    @property
    def hand_loaded(self) -> bool:
        return self.hand_detector is not None

    @property
    def pose_loaded(self) -> bool:
        return self.pose_detector is not None

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        if frame is None or not hasattr(frame, "size") or frame.size == 0:
            return self._store(self._result("none", 0.0, [], 0.0, 0.0, "empty_frame"))

        if self.hand_detector is None:
            return self._store(self._result("none", 0.0, [], 0.0, 0.0, f"hand_detector_unavailable:{self.hand_model_error}"))

        try:
            hand_boxes = self.hand_detector.detect(frame)
        except Exception as exc:
            return self._store(self._result("none", 0.0, [], 0.0, 0.0, f"hand_infer_error:{exc}"))

        if self.pose_detector is None:
            return self._store(
                self._result(
                    "none",
                    0.0,
                    hand_boxes,
                    0.0,
                    max((box.score for box in hand_boxes), default=0.0),
                    f"pose_detector_unavailable:{self.pose_model_error}",
                )
            )

        try:
            pose = self.pose_detector.detect_best(frame)
        except Exception as exc:
            return self._store(
                self._result(
                    "none",
                    0.0,
                    hand_boxes,
                    0.0,
                    max((box.score for box in hand_boxes), default=0.0),
                    f"pose_infer_error:{exc}",
                )
            )

        if pose is None:
            return self._store(
                self._result(
                    "none",
                    0.0,
                    hand_boxes,
                    0.0,
                    max((box.score for box in hand_boxes), default=0.0),
                    "no_person_pose",
                    pose_debug=self.pose_detector.last_debug,
                )
            )
        return self._store(self._detect_from_pose(frame, hand_boxes, pose))

    def detect_with_pose(self, frame: np.ndarray, people: Any) -> Dict[str, Any]:
        if frame is None or not hasattr(frame, "size") or frame.size == 0:
            return self._store(self._result("none", 0.0, [], 0.0, 0.0, "empty_frame"))

        if self.hand_detector is None:
            return self._store(self._result("none", 0.0, [], 0.0, 0.0, f"hand_detector_unavailable:{self.hand_model_error}"))

        try:
            hand_boxes = self.hand_detector.detect(frame)
        except Exception as exc:
            return self._store(self._result("none", 0.0, [], 0.0, 0.0, f"hand_infer_error:{exc}"))

        pose = _pose_from_people(people)
        if pose is None:
            return self._store(
                self._result(
                    "none",
                    0.0,
                    hand_boxes,
                    0.0,
                    max((box.score for box in hand_boxes), default=0.0),
                    "no_person_pose",
                    pose_debug={"pose_source": "camera_parse_pose_output", "people_count": 0},
                )
            )
        return self._store(self._detect_from_pose(frame, hand_boxes, pose))

    def _detect_from_pose(self, frame: np.ndarray, hand_boxes: Sequence[DetectionBox], pose: PoseResult) -> Dict[str, Any]:
        chest_region = _make_chest_region(pose, frame.shape)
        pose_region = _make_pose_region(pose, frame.shape)
        pose_debug = _pose_heart_debug(pose, chest_region)

        pose_heart_score = float(pose_debug.get("score", 0.0))
        hand_debug: Dict[str, Any] = {}
        if chest_region is None:
            hand_shape_score = 0.0
            gesture_heart_score = 0.0
            hand_heart_score = 0.0
            heart_shape_gate = False
            heart_confidence = 0.0
            heart_reason = "missing_shoulders"
        else:
            hand_shape_score, hand_debug = _score_hand_boxes(hand_boxes, chest_region)
            gesture_heart_score, gesture_debug = _gesture_heart_score(hand_boxes, chest_region, self.heart_class_ids)
            hand_debug.update(gesture_debug)
            hand_heart_score = max(hand_shape_score * 0.35, gesture_heart_score)
            pose_gate = bool(pose_debug.get("pose_heart_gate", False))
            gesture_gate = bool(hand_debug.get("gesture_class_gate", False)) and gesture_heart_score >= self.heart_threshold
            hand_gate = bool(hand_debug.get("hand_heart_gate", False))
            heart_shape_gate = gesture_gate and (pose_gate or pose_debug.get("wrists_in_chest", False) or hand_gate)
            heart_confidence = float(np.clip(max(gesture_heart_score, 0.55 * gesture_heart_score + 0.45 * pose_heart_score), 0.0, 1.0))
            if not heart_shape_gate:
                heart_confidence = min(heart_confidence, 0.49)
            if heart_confidence >= self.heart_threshold and heart_shape_gate:
                heart_reason = "heart_detected"
            elif not heart_shape_gate:
                heart_reason = "not_heart_shape"
            else:
                heart_reason = "below_heart_threshold"

        thumb_score, thumb_debug = _gesture_class_region_score(hand_boxes, pose_region, self.thumb_class_ids, "gesture_thumb")
        hand_debug.update(thumb_debug)
        thumb_active = bool(
            thumb_debug.get("gesture_thumb_class_gate", False)
            and thumb_debug.get("gesture_thumb_region_gate", False)
            and thumb_score >= self.thumb_threshold
        )
        thumb_confidence = float(np.clip(thumb_score, 0.0, 1.0))
        thumb_reason = "thumb_detected" if thumb_active else "below_thumb_threshold"

        actions = {
            "heart": {
                "active": bool(heart_confidence >= self.heart_threshold and heart_shape_gate),
                "confidence": round(float(heart_confidence), 4),
                "reason": heart_reason,
            },
            "thumb": {
                "active": bool(thumb_active),
                "confidence": round(float(thumb_confidence), 4),
                "reason": thumb_reason,
            },
        }
        if actions["heart"]["active"]:
            action = "heart"
            confidence = heart_confidence
            reason = heart_reason
        elif actions["thumb"]["active"]:
            action = "thumb"
            confidence = thumb_confidence
            reason = thumb_reason
        else:
            action = "none"
            confidence = max(heart_confidence, thumb_confidence)
            reason = heart_reason if heart_confidence >= thumb_confidence else thumb_reason

        return self._result(
            action,
            confidence,
            hand_boxes,
            pose_heart_score,
            max(hand_heart_score, thumb_confidence),
            reason,
            pose=pose,
            chest_region=chest_region,
            pose_region=pose_region,
            pose_debug=pose_debug,
            hand_debug=hand_debug,
            actions=actions,
        )

    def _store(self, result: Dict[str, Any]) -> Dict[str, Any]:
        self.latest_result = result
        return result

    @staticmethod
    def _result(
        action: str,
        confidence: float,
        hand_boxes: Sequence[DetectionBox],
        pose_confidence: float,
        hand_confidence: float,
        reason: str,
        pose: Optional[PoseResult] = None,
        chest_region: Optional[Tuple[float, float, float, float]] = None,
        pose_region: Optional[Tuple[float, float, float, float]] = None,
        pose_debug: Optional[Dict[str, Any]] = None,
        hand_debug: Optional[Dict[str, Any]] = None,
        actions: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        keypoints = _pose_keypoints_to_dict(pose)
        debug = pose_debug or {}
        if hand_debug:
            debug.update(hand_debug)
        return {
            "action": action,
            "confidence": round(float(confidence), 4),
            "detail": {
                "hand_boxes": [box.to_dict() for box in hand_boxes],
                "pose_confidence": round(float(pose_confidence), 4),
                "hand_confidence": round(float(hand_confidence), 4),
                "pose_box": _pose_box_to_dict(pose),
                "pose_keypoints": keypoints,
                "pose_keypoint_count": sum(1 for point in keypoints if point.get("valid")),
                "chest_region": _region_to_list(chest_region),
                "pose_region": _region_to_list(pose_region),
                "actions": actions or {},
                "pose_debug": debug,
                "reason": reason,
            },
        }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run heart action detection on one image.")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--pose-model", default=None, help="Path to yolo26s-pose.om")
    parser.add_argument("--hand-model", default=None, help="Path to hand_pose.om")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--heart-threshold", type=float, default=0.55)
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    detector = HeartActionDetector(
        pose_model_path=args.pose_model,
        hand_model_path=args.hand_model,
        device_id=args.device_id,
        conf_threshold=args.conf_threshold,
        heart_threshold=args.heart_threshold,
    )
    result = detector.detect(frame)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
