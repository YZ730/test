"""NPU face detector wrapping UltraFace .om for the 310B.

Replaces the slow Haar Cascade (~64 ms / frame on a 640x480) with an NPU
inference call (~3-5 ms after AIPP-accelerated preprocessing).

Pipeline:
    1. cv2.resize(BGR_frame, (320, 240))   # Python, ~0.2 ms
    2. AIPP inside the .om does swap to RGB + (x-127)/128
    3. NPU runs UltraFace, returns scores (1, N, 2) and boxes (1, N, 4)
    4. Threshold by face confidence + NMS
    5. Pick the box with the largest area
"""

from pathlib import Path

import cv2
import numpy as np
from npu_gate import npu_infer

try:
    from ais_bench.infer.interface import InferSession
except Exception as exc:  # pragma: no cover - depends on 310B runtime
    InferSession = None
    AIS_BENCH_IMPORT_ERROR = exc
else:
    AIS_BENCH_IMPORT_ERROR = None


def _mode_label(aipp_enabled):
    return "aipp_uint8" if aipp_enabled else "cpu_preprocess_float32"


def _looks_like_input_mismatch(error_text):
    text = (error_text or "").lower()
    hints = (
        "check input size mismatch",
        "check input vector failed",
        "needsize",
        "name:input",
        "acl: general failure",
    )
    return any(hint in text for hint in hints)


class NpuFaceDetectorRuntimeError(RuntimeError):
    def __init__(self, message, *, input_mismatch=False):
        super().__init__(message)
        self.input_mismatch = bool(input_mismatch)


class NpuFaceDetector:
    """Detect faces with the UltraFace .om model on Ascend 310B."""

    INPUT_W = 320
    INPUT_H = 240

    def __init__(self, model_path, device_id=0,
                 conf_threshold=0.7, iou_threshold=0.3,
                 aipp_enabled=False):
        if InferSession is None:
            raise RuntimeError(
                "ais_bench unavailable: %s" % AIS_BENCH_IMPORT_ERROR
            )

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError("face om not found: %s" % path)

        self.model_path = path
        self.model = InferSession(int(device_id), str(path))
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        # When True, the .om was converted with --insert_op_conf=face_aipp.cfg
        # and the NPU does color/normalize internally; Python sends raw uint8.
        # When False (default for hand-converted models), Python does the
        # full preprocessing: BGR->RGB, normalize (x-127)/128, transpose to
        # NCHW float32. Slightly slower (~1 ms more) but works regardless.
        self.aipp_enabled = bool(aipp_enabled)
        self.runtime_mode = _mode_label(self.aipp_enabled)
        self._runtime_mode_locked = False

    def detect_largest_face(self, frame, cfg=None):
        """Return (x, y, w, h) of the largest face in BGR frame, or None.

        cfg is accepted for symmetry with detect_largest_face() in
        expression_utils.py but not currently consumed.
        """
        faces = self.detect_faces(frame, cfg)
        if not faces:
            return None
        return max(faces, key=lambda box: int(box[2]) * int(box[3]))

    def detect_faces(self, frame, cfg=None):
        """Return all NMS-surviving face boxes as [(x, y, w, h), ...]."""
        cfg = cfg if cfg is not None else {}
        if frame is None or frame.size == 0:
            return []

        img_h, img_w = frame.shape[:2]
        resized = cv2.resize(frame, (self.INPUT_W, self.INPUT_H))
        outputs = self._infer_with_runtime_probe(resized, cfg)
        # UltraFace exports two outputs:
        #   outputs[0]: scores  shape (1, N, 2)  - [bg_prob, face_prob]
        #   outputs[1]: boxes   shape (1, N, 4)  - normalized [x1, y1, x2, y2]
        # Some exports flip the order; we sniff by the last-dim size.
        out_a = np.asarray(outputs[0])
        out_b = np.asarray(outputs[1])
        if out_a.shape[-1] == 2 and out_b.shape[-1] == 4:
            scores_all, boxes_all = out_a, out_b
        elif out_a.shape[-1] == 4 and out_b.shape[-1] == 2:
            scores_all, boxes_all = out_b, out_a
        else:
            return []  # unexpected output layout

        face_scores = scores_all[0, :, 1]
        keep_mask = face_scores >= self.conf_threshold
        if not keep_mask.any():
            return []

        boxes_keep = boxes_all[0][keep_mask]
        scores_keep = face_scores[keep_mask]

        kept = self._nms(boxes_keep, scores_keep, self.iou_threshold)
        if not kept:
            return []

        faces = []
        for idx in kept:
            x1, y1, x2, y2 = boxes_keep[idx]
            # Normalised [0..1] -> pixel coordinates in the original frame.
            x = int(max(0, min(img_w - 1, x1 * img_w)))
            y = int(max(0, min(img_h - 1, y1 * img_h)))
            w = int(max(1, min(img_w - x, (x2 - x1) * img_w)))
            h = int(max(1, min(img_h - y, (y2 - y1) * img_h)))
            faces.append((x, y, w, h))
        return faces

    def _infer_with_runtime_probe(self, resized, cfg):
        preferred_mode = bool(self.aipp_enabled)
        modes = [preferred_mode]
        if not self._runtime_mode_locked:
            alternate_mode = not preferred_mode
            if alternate_mode != preferred_mode:
                modes.append(alternate_mode)

        errors = []
        for index, mode in enumerate(modes):
            try:
                outputs = npu_infer(
                    self.model,
                    [self._build_blob(resized, mode)],
                    cfg=cfg,
                    task_name="main_face",
                )
            except Exception as exc:  # pragma: no cover - hardware/runtime dependent
                error_text = "%s:%s" % (exc.__class__.__name__, exc)
                errors.append((mode, error_text))
                if index == 0:
                    cfg["_npu_face_runtime_last_error"] = error_text
                continue

            self.aipp_enabled = bool(mode)
            self.runtime_mode = _mode_label(mode)
            self._runtime_mode_locked = True
            cfg["face_aipp_enabled"] = bool(mode)
            cfg["_npu_face_runtime_mode"] = self.runtime_mode
            cfg["_npu_face_runtime_error"] = ""
            cfg["_npu_face_status"] = "ok"
            if index == 1:
                switch_key = (
                    "runtime_auto_switched_to_aipp"
                    if mode else
                    "runtime_auto_switched_to_cpu_preprocess"
                )
                cfg["_npu_face_status"] = switch_key
                cfg[switch_key] = True
            return outputs

        self._runtime_mode_locked = True
        message = self._build_runtime_error_message(errors)
        cfg["_npu_face_runtime_mode"] = self.runtime_mode
        cfg["_npu_face_runtime_error"] = message
        cfg["_npu_face_status"] = "runtime_error"
        raise NpuFaceDetectorRuntimeError(
            message,
            input_mismatch=any(_looks_like_input_mismatch(text) for _, text in errors),
        )

    def _build_blob(self, resized, aipp_enabled):
        if aipp_enabled:
            # AIPP path: the .om expects raw uint8 HWC, the NPU does the rest.
            return np.ascontiguousarray(resized, dtype=np.uint8)

        # Software-preprocess path: BGR -> RGB -> (x-127)/128 -> NCHW float32.
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = (rgb.astype(np.float32) - 127.0) / 128.0
        nchw = normalized.transpose(2, 0, 1)  # (3, H, W)
        return np.ascontiguousarray(nchw[None, ...], dtype=np.float32)

    def _build_runtime_error_message(self, errors):
        parts = []
        for mode, error_text in errors:
            parts.append("%s=%s" % (_mode_label(mode), error_text))
        summary = "; ".join(parts) if parts else "unknown runtime error"
        return "infer_failed:%s" % summary

    @staticmethod
    def _nms(boxes, scores, iou_thresh):
        """Greedy NMS. boxes: (N, 4) normalised xyxy, scores: (N,)."""
        if len(boxes) == 0:
            return []
        order = np.argsort(scores)[::-1].tolist()
        keep = []
        while order:
            i = order.pop(0)
            keep.append(i)
            if not order:
                break
            ious = NpuFaceDetector._iou(boxes[i], boxes[np.array(order)])
            order = [idx for idx, iou in zip(order, ious) if iou < iou_thresh]
        return keep

    @staticmethod
    def _iou(box, others):
        x1 = np.maximum(box[0], others[:, 0])
        y1 = np.maximum(box[1], others[:, 1])
        x2 = np.minimum(box[2], others[:, 2])
        y2 = np.minimum(box[3], others[:, 3])
        inter = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
        a_box = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
        a_others = (np.clip(others[:, 2] - others[:, 0], 0.0, None) *
                    np.clip(others[:, 3] - others[:, 1], 0.0, None))
        union = a_box + a_others - inter + 1e-7
        return inter / union


def try_load_npu_face_detector(cfg):
    """Best-effort loader. Returns None if the .om is missing or runtime is
    unavailable, so the caller can transparently fall back to Haar.
    """
    if InferSession is None:
        cfg["_npu_face_status"] = "ais_bench_unavailable"
        return None

    model_path = cfg.get("face_model_path")
    if not model_path:
        cfg["_npu_face_status"] = "not_configured"
        return None

    if not Path(model_path).exists():
        cfg["_npu_face_status"] = "om_missing"
        cfg["_npu_face_path"] = str(model_path)
        return None

    try:
        det = NpuFaceDetector(
            model_path,
            device_id=int(cfg.get("device_id", 0)),
            conf_threshold=float(cfg.get("face_conf_threshold", 0.7)),
            iou_threshold=float(cfg.get("face_iou_threshold", 0.3)),
            aipp_enabled=bool(cfg.get("face_aipp_enabled", True)),
        )
    except Exception as exc:  # pragma: no cover - hardware/runtime dependent
        cfg["_npu_face_status"] = "load_failed:%s:%s" % (
            exc.__class__.__name__, exc
        )
        return None

    cfg["_npu_face_status"] = "loaded"
    cfg["_npu_face_path"] = str(model_path)
    cfg["_npu_face_runtime_mode"] = det.runtime_mode
    cfg["_npu_face_runtime_error"] = ""
    cfg["_npu_face_disabled_after_runtime_failure"] = False
    return det
