from pathlib import Path

from recognizers.expression.expression_mapping import normalize_expression_label
from recognizers.expression.expression_utils import (
    EXPRESSION_LABELS,
    crop_face_for_expression,
    detect_faces,
    detect_largest_face,
    load_face_detector,
    parse_expression_output,
    preprocess_expression_face,
)
from recognizers.expression.expression_state import select_expression_subject
from recognizers.expression.face_detector_npu import (
    NpuFaceDetectorRuntimeError,
    try_load_npu_face_detector,
)
from npu_gate import npu_infer

try:
    from ais_bench.infer.interface import InferSession
except Exception as exc:  # pragma: no cover - depends on 310B runtime
    InferSession = None
    AIS_BENCH_IMPORT_ERROR = exc
else:
    AIS_BENCH_IMPORT_ERROR = None


class ExpressionRecognizer:
    """310B OM expression recognizer using Haar face detection and TenCrop input."""

    def __init__(self, model_path=None, labels_path=None, cfg=None, device_id=0):
        self.cfg = cfg if cfg is not None else {}
        self.model_path = Path(model_path) if model_path else None
        self.labels_path = Path(labels_path) if labels_path else None
        self.device_id = int(device_id)
        self.labels = self._load_labels()
        self.cfg["expression_labels"] = self.labels

        # Try the NPU UltraFace detector first; fall back to Haar if the .om
        # is missing, the runtime is unavailable, or loading failed for any
        # reason. We keep the Haar detector loaded as the safety net so a
        # bad NPU deploy doesn't break expression recognition entirely.
        self.npu_face_detector = try_load_npu_face_detector(self.cfg)
        self.face_detector = load_face_detector(self.cfg)

        if self.npu_face_detector is not None:
            self.cfg["_face_backend"] = "npu"
            print("[expression] face detector backend = NPU (%s)"
                  % self.cfg.get("_npu_face_path", ""))
        elif self.face_detector is not None:
            self.cfg["_face_backend"] = "haar"
            print("[expression] face detector backend = Haar (NPU not loaded: %s)"
                  % self.cfg.get("_npu_face_status", "n/a"))
        else:
            self.cfg["_face_backend"] = "none"

        self.model = self._load_model()
        self.model_loaded = self.model is not None
        self.face_loaded = (self.npu_face_detector is not None
                            or self.face_detector is not None)
        self.available = self.model_loaded and self.face_loaded

    def recognize(self, image):
        if self.model is None:
            self.cfg["_expression_status"] = "model_unavailable"
            return self._result("neutral", 0.0, False, None)

        if not self.face_loaded:
            self.cfg["_expression_status"] = "face_detector_unavailable"
            return self._result("neutral", 0.0, False, None)

        face_box = self._find_face(image)
        if face_box is None:
            self.cfg["_expression_status"] = self.cfg.get("_face_status", "no_face")
            return self._result("neutral", 0.0, False, None)

        face_roi = crop_face_for_expression(image, face_box, self.cfg)
        if face_roi is None:
            self.cfg["_expression_status"] = "crop_failed"
            return self._result("neutral", 0.0, False, list(face_box))

        blob = preprocess_expression_face(face_roi, self.cfg)
        if blob is None:
            self.cfg["_expression_status"] = "preprocess_failed"
            return self._result("neutral", 0.0, False, list(face_box))

        try:
            output = npu_infer(
                self.model,
                [blob],
                cfg=self.cfg,
                task_name="main_expression",
            )[0]
        except Exception as exc:  # pragma: no cover - hardware/runtime dependent
            self.cfg["_expression_status"] = "infer_error:%s" % exc.__class__.__name__
            return self._result("neutral", 0.0, False, list(face_box))

        label, confidence = parse_expression_output(output, self.cfg)
        label = normalize_expression_label(label)
        confidence = float(confidence or 0.0)
        min_conf = float(self.cfg.get("expression_min_conf", 0.35))
        available = bool(label != "unknown" and confidence >= min_conf)
        if not available and label != "unknown":
            self.cfg["_expression_status"] = "low_confidence"
        return self._result(label if label != "unknown" else "neutral", confidence, available, list(face_box))

    def recognize_story(self, image):
        if self.model is None:
            self.cfg["_expression_status"] = "model_unavailable"
            return self._result("neutral", 0.0, False, None)

        if not self.face_loaded:
            self.cfg["_expression_status"] = "face_detector_unavailable"
            return self._result("neutral", 0.0, False, None)

        face_boxes = self._find_faces(image)
        face_box, subject = select_expression_subject(face_boxes, image.shape[:2], self.cfg)
        if face_box is None:
            self.cfg["_expression_status"] = self.cfg.get("_face_status", "no_face")
            result = self._result("neutral", 0.0, False, None)
            result["subject"] = subject
            return result

        face_roi = crop_face_for_expression(image, face_box, self.cfg)
        if face_roi is None:
            self.cfg["_expression_status"] = "crop_failed"
            result = self._result("neutral", 0.0, False, list(face_box))
            result["subject"] = subject
            return result

        blob = preprocess_expression_face(face_roi, self.cfg)
        if blob is None:
            self.cfg["_expression_status"] = "preprocess_failed"
            result = self._result("neutral", 0.0, False, list(face_box))
            result["subject"] = subject
            return result

        try:
            output = npu_infer(
                self.model,
                [blob],
                cfg=self.cfg,
                task_name="main_expression",
            )[0]
        except Exception as exc:  # pragma: no cover - hardware/runtime dependent
            self.cfg["_expression_status"] = "infer_error:%s" % exc.__class__.__name__
            result = self._result("neutral", 0.0, False, list(face_box))
            result["subject"] = subject
            return result

        label, confidence = parse_expression_output(output, self.cfg)
        label = normalize_expression_label(label)
        confidence = float(confidence or 0.0)
        min_conf = float(self.cfg.get("expression_min_conf", 0.35))
        available = bool(label != "unknown" and confidence >= min_conf)
        if not available and label != "unknown":
            self.cfg["_expression_status"] = "low_confidence"
        result = self._result(label if label != "unknown" else "neutral", confidence, available, list(face_box))
        result["subject"] = subject
        return result

    def _find_face(self, image):
        """Run NPU face detector first; fall back to Haar if NPU misses."""
        if self.npu_face_detector is not None:
            try:
                box = self.npu_face_detector.detect_largest_face(image, self.cfg)
            except NpuFaceDetectorRuntimeError as exc:  # pragma: no cover - hardware/runtime dependent
                self.cfg["_npu_face_runtime_error"] = str(exc)
                self.cfg["_npu_face_disabled_after_runtime_failure"] = True
                self.cfg["_npu_face_status"] = "disabled_after_runtime_failure"
                self.cfg["_face_backend"] = "haar" if self.face_detector is not None else "none"
                self.npu_face_detector = None
                self.face_loaded = self.face_detector is not None
                box = None
            except Exception as exc:  # pragma: no cover - hardware/runtime dependent
                self.cfg["_npu_face_runtime_error"] = "%s:%s" % (exc.__class__.__name__, exc)
                self.cfg["_npu_face_disabled_after_runtime_failure"] = True
                self.cfg["_npu_face_status"] = "disabled_after_runtime_failure"
                self.cfg["_face_backend"] = "haar" if self.face_detector is not None else "none"
                self.npu_face_detector = None
                self.face_loaded = self.face_detector is not None
                box = None
            if box is not None:
                self.cfg["_face_status"] = "ok_npu"
                self.cfg["_face_box"] = list(box)
                return box
            # NPU saw nothing; some scenes (very small / partial face) are
            # easier for Haar's brute-force scan, so try it before giving up.
            self.cfg["_npu_face_no_detect"] = True

        if self.face_detector is not None:
            self.cfg["_face_backend"] = "haar"
            return detect_largest_face(image, self.cfg, self.face_detector)

        return None

    def _find_faces(self, image):
        """Run NPU face detector first; fall back to Haar if NPU misses."""
        if self.npu_face_detector is not None:
            try:
                if hasattr(self.npu_face_detector, "detect_faces"):
                    boxes = self.npu_face_detector.detect_faces(image, self.cfg)
                else:
                    box = self.npu_face_detector.detect_largest_face(image, self.cfg)
                    boxes = [box] if box is not None else []
            except NpuFaceDetectorRuntimeError as exc:  # pragma: no cover - hardware/runtime dependent
                self.cfg["_npu_face_runtime_error"] = str(exc)
                self.cfg["_npu_face_disabled_after_runtime_failure"] = True
                self.cfg["_npu_face_status"] = "disabled_after_runtime_failure"
                self.cfg["_face_backend"] = "haar" if self.face_detector is not None else "none"
                self.npu_face_detector = None
                self.face_loaded = self.face_detector is not None
                boxes = []
            except Exception as exc:  # pragma: no cover - hardware/runtime dependent
                self.cfg["_npu_face_runtime_error"] = "%s:%s" % (exc.__class__.__name__, exc)
                self.cfg["_npu_face_disabled_after_runtime_failure"] = True
                self.cfg["_npu_face_status"] = "disabled_after_runtime_failure"
                self.cfg["_face_backend"] = "haar" if self.face_detector is not None else "none"
                self.npu_face_detector = None
                self.face_loaded = self.face_detector is not None
                boxes = []
            if boxes:
                self.cfg["_face_status"] = "ok_npu"
                self.cfg["_face_count"] = len(boxes)
                self.cfg["_face_boxes"] = [list(box) for box in boxes]
                self.cfg["_face_box"] = list(max(boxes, key=lambda box: box[2] * box[3]))
                return boxes
            self.cfg["_npu_face_no_detect"] = True

        if self.face_detector is not None:
            self.cfg["_face_backend"] = "haar"
            return detect_faces(image, self.cfg, self.face_detector)

        return []

    def _load_model(self):
        if InferSession is None:
            error = "ais_bench_unavailable:%s" % AIS_BENCH_IMPORT_ERROR.__class__.__name__
            self.cfg["_expression_model_error"] = error
            return None
        if self.model_path is None or not self.model_path.exists():
            self.cfg["_expression_model_error"] = "model_missing"
            return None
        try:
            model = InferSession(self.device_id, str(self.model_path))
        except Exception as exc:  # pragma: no cover - hardware/runtime dependent
            self.cfg["_expression_model_error"] = "%s:%s" % (exc.__class__.__name__, exc)
            return None
        self.cfg["_expression_model_error"] = ""
        return model

    def _load_labels(self):
        if self.labels_path and self.labels_path.exists():
            labels = [
                normalize_expression_label(line)
                for line in self.labels_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if labels:
                return labels
        return list(EXPRESSION_LABELS)

    def _result(self, label, confidence, available, face):
        result = {
            "label": normalize_expression_label(label),
            "confidence": round(float(confidence or 0.0), 3),
            "available": bool(available),
            "face": face,
        }
        self.cfg["_latest_expression"] = result
        return result


def recognize_expression(image, recognizer=None):
    if recognizer is None:
        return {"label": "neutral", "confidence": 0.0, "available": False, "face": None}
    return recognizer.recognize(image)


def recognize_story_expression(image, recognizer=None):
    if recognizer is None:
        return {"label": "neutral", "confidence": 0.0, "available": False, "face": None}
    if hasattr(recognizer, "recognize_story"):
        return recognizer.recognize_story(image)
    return recognizer.recognize(image)
