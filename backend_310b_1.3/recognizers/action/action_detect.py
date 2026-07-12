import time
from collections import deque

import cv2
import numpy as np


# COCO pose keypoint indexes.
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10


class WaveActionRecognizer:
    """Rule-based wave detector for 17-point human pose keypoints."""

    def __init__(
        self,
        window_size=8,
        keypoint_conf=0.25,
        body_conf=0.20,
        swing_ratio=0.15,
        hold_seconds=1.0,
        wrist_below_elbow_margin=30.0,
        wrist_below_shoulder_margin=40.0,
    ):
        self.window_size = window_size
        self.keypoint_conf = keypoint_conf
        self.body_conf = body_conf
        self.swing_ratio = swing_ratio
        self.hold_seconds = hold_seconds
        self.wrist_below_elbow_margin = wrist_below_elbow_margin
        self.wrist_below_shoulder_margin = wrist_below_shoulder_margin
        self.left_history = deque(maxlen=window_size)
        self.right_history = deque(maxlen=window_size)
        self.last_wave_time = 0.0

    def update(self, keypoints_list):
        candidate = self.update_candidate(keypoints_list)
        return candidate["active"], candidate["confidence"]

    def update_candidate(self, keypoints_list, people=0, amplitude_threshold=60.0):
        """Return a richer wave candidate payload for action-mode routing."""
        now = time.time()
        person = self._select_person(keypoints_list)
        if person is None:
            self._clear_history()
            is_wave = now - self.last_wave_time <= self.hold_seconds
            return _wave_candidate(is_wave, 0.0, 0.0, people, amplitude_threshold)

        left_score, left_amplitude = self._update_hand(person, "left")
        right_score, right_amplitude = self._update_hand(person, "right")
        wave_score = max(left_score, right_score)
        amplitude = max(left_amplitude, right_amplitude)

        if wave_score > 0:
            self.last_wave_time = now

        is_wave = now - self.last_wave_time <= self.hold_seconds
        return _wave_candidate(is_wave, wave_score, amplitude, people, amplitude_threshold)

    def _clear_history(self):
        self.left_history.clear()
        self.right_history.clear()

    def _select_person(self, keypoints_list):
        people = _normalize_people(keypoints_list)
        if not people:
            return None

        def person_score(person):
            kpts = person["keypoints"]
            valid = kpts[:, 2] > self.body_conf
            pose_score = float(kpts[valid, 2].mean()) if np.any(valid) else 0.0
            bbox = person.get("bbox")
            if bbox is None:
                return pose_score
            area = max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))
            return pose_score + area * 1e-6

        return max(people, key=person_score)["keypoints"]

    def _update_hand(self, keypoints, side):
        if side == "left":
            shoulder_idx, elbow_idx, wrist_idx = LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
            history = self.left_history
        else:
            shoulder_idx, elbow_idx, wrist_idx = RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
            history = self.right_history

        wrist = keypoints[wrist_idx]
        elbow = keypoints[elbow_idx]
        shoulder = keypoints[shoulder_idx]
        left_shoulder = keypoints[LEFT_SHOULDER]
        right_shoulder = keypoints[RIGHT_SHOULDER]

        if wrist[2] < self.keypoint_conf or shoulder[2] < self.body_conf:
            history.clear()
            return 0.0, 0.0

        if elbow[2] >= self.body_conf and wrist[1] > elbow[1] + self.wrist_below_elbow_margin:
            history.clear()
            return 0.0, 0.0

        if wrist[1] > shoulder[1] + self.wrist_below_shoulder_margin:
            history.clear()
            return 0.0, 0.0

        shoulder_width = 80.0
        if left_shoulder[2] >= self.body_conf and right_shoulder[2] >= self.body_conf:
            shoulder_width = abs(float(left_shoulder[0] - right_shoulder[0]))
            shoulder_width = max(shoulder_width, 40.0)

        history.append(float(wrist[0]))
        if len(history) < max(4, self.window_size // 2):
            return 0.0, 0.0

        swing = max(history) - min(history)
        threshold = max(30.0, shoulder_width * self.swing_ratio)
        if swing < threshold:
            return 0.0, float(swing)

        score = min(0.99, 0.55 + (swing / max(threshold * 2.0, 1.0)) * 0.44)
        return float(score), float(swing)


def detect_wave_action(keypoints_list, frame, display_text=None):
    """Detect wave action and draw text on the frame when a wave is active.

    Args:
        keypoints_list: Pose keypoints, usually a list/array of shape Nx17x3.
        frame: OpenCV BGR frame.
        display_text: Text drawn on the frame.

    Returns:
        The input frame with wave text drawn when wave is detected.
    """
    if display_text is None:
        display_text = "wave"
    is_wave, confidence = _DEFAULT_RECOGNIZER.update(keypoints_list)
    if is_wave:
        _draw_wave_text(frame, display_text, confidence)
    return frame


def detect_wave_event(keypoints_list):
    return _DEFAULT_RECOGNIZER.update(keypoints_list)


def detect_wave_candidate(keypoints_list, people=0, amplitude_threshold=60.0):
    return _DEFAULT_RECOGNIZER.update_candidate(
        keypoints_list,
        people=people,
        amplitude_threshold=amplitude_threshold,
    )


def draw_wave_action(frame, confidence=0.0, display_text=None):
    if display_text is None:
        display_text = "wave"
    _draw_wave_text(frame, display_text, confidence)
    return frame


def _draw_wave_text(frame, text, _confidence):
    label = str(text)
    origin = (30, 60)
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
    box_right = max(150, 42 + text_size[0])
    cv2.rectangle(frame, (20, 20), (box_right, 82), (0, 0, 0), -1)
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 4)
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 2)


def _normalize_people(keypoints_list):
    if keypoints_list is None:
        return []

    people = []
    if isinstance(keypoints_list, dict):
        keypoints_list = [keypoints_list]

    if isinstance(keypoints_list, np.ndarray):
        if keypoints_list.ndim == 2 and keypoints_list.shape[0] == 17:
            keypoints_list = [keypoints_list]
        elif keypoints_list.ndim == 3:
            keypoints_list = [keypoints_list[i] for i in range(keypoints_list.shape[0])]

    for item in keypoints_list:
        bbox = None
        keypoints = item
        if isinstance(item, dict):
            keypoints = item.get("keypoints")
            bbox = item.get("bbox")

        if keypoints is None:
            continue
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if keypoints.size < 17 * 3:
            continue
        keypoints = keypoints.reshape(-1, 3)[:17]
        people.append({"keypoints": keypoints, "bbox": bbox})
    return people


def _wave_candidate(active, confidence, amplitude, people, amplitude_threshold):
    level = None
    if active:
        level = "high" if float(amplitude or 0.0) >= float(amplitude_threshold or 0.0) else "low"
    return {
        "active": bool(active),
        "confidence": round(float(confidence if active else 0.0), 3),
        "amplitude": round(float(amplitude or 0.0), 3),
        "amplitude_level": level,
        "people": int(people or 0),
    }


_DEFAULT_RECOGNIZER = WaveActionRecognizer()
