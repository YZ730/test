import cv2
import numpy as np
import time
import threading
import atexit

from recognizers.action.action_detect import detect_wave_candidate, draw_wave_action
from core.result_cache import ensure_result_cache
from recognizers.action.pose_utils1 import letterbox, parse_pose_output
from recognizers.expression.expression_recognizer import recognize_expression, recognize_story_expression
from recognizers.expression.expression_state import ExpressionStateMachine
from recognizers.fusion.interaction_fusion import fuse_interaction
from npu_gate import npu_infer
from preprocessing.adaptive_preprocess import AdaptivePreprocessor
from preprocessing.light_quality import LightQualityAnalyzer
from video_source import (
    describe_video_source,
    open_video_capture,
    probe_video_capture,
    resolve_video_source,
)


# Safe defaults used by the frame-skip path on the very first few frames,
# before the cache has been populated. Shape mirrors what recognize_heart()
# and recognize_expression() return.
_DEFAULT_HEART_RESULT = {
    "action": "none",
    "confidence": 0.0,
    "detail": {"reason": "skip_no_cache", "actions": {}},
}
_DEFAULT_EXPRESSION_RESULT = {
    "label": "neutral",
    "confidence": 0.0,
    "available": False,
    "face": None,
}


def preprocess_image(image, cfg, bgr2rgb=True, input_shape=None):
    """Preprocess a frame for YOLO pose inference."""
    img, scale_ratio, pad_size = letterbox(image, new_shape=input_shape or cfg["input_shape"])

    if bgr2rgb:
        img = img[:, :, ::-1]
    img = img.transpose(2, 0, 1)
    img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    return img, scale_ratio, pad_size


def infer_frame_with_vis(image, model, cfg, frame_id=0, bgr2rgb=True):
    if model is None:
        raise RuntimeError("Pose model is unavailable; check ais_bench and pose_model_path.")

    update_frame_fps(cfg)

    img, scale_ratio, pad_size = preprocess_image(image, cfg, bgr2rgb)
    output = npu_infer(model, [img], cfg=cfg, task_name="main_pose")[0]

    image_pred, keypoints_list = parse_pose_output(output, image, cfg, scale_ratio, pad_size)
    people_count = len(keypoints_list)
    cfg["latest_people_count"] = people_count

    wave_candidate = detect_wave_candidate(
        keypoints_list,
        people=people_count,
        amplitude_threshold=cfg.get("wave_amplitude_threshold", 60.0),
    )
    is_wave = bool(wave_candidate.get("active"))

    # Frame-skipping for heart. Pose / wave still run every frame because
    # they're cheap and feed people-count + wave detection. In action mode
    # expression/face is disabled by default; story mode owns expression.
    heart_stride = max(1, int(cfg.get("heart_stride", 1)))
    expr_stride = max(1, int(cfg.get("expression_stride", 1)))

    if frame_id % heart_stride == 0:
        heart = recognize_heart(image, cfg, keypoints_list)
        cfg["_cached_heart"] = heart
        heart_stale = False
    else:
        heart = cfg.get("_cached_heart") or _DEFAULT_HEART_RESULT
        heart_stale = True
    gesture_actions = heart.get("detail", {}).get("actions", {})
    heart_event = gesture_actions.get("heart") or {}
    thumb_event = gesture_actions.get("thumb") or {}
    is_heart = bool(heart_event.get("active"))
    is_thumb = bool(thumb_event.get("active"))
    heart_confidence = float(heart_event.get("confidence", 0.0) if is_heart else 0.0)
    thumb_confidence = float(thumb_event.get("confidence", 0.0) if is_thumb else 0.0)

    expression_enabled = bool(cfg.get("action_enable_expression", False)) and bool(cfg.get("action_enable_face", False))
    if expression_enabled and frame_id % expr_stride == 0:
        expression = recognize_expression(image, cfg.get("_expression_recognizer"))
        cfg["_cached_expression"] = expression
    elif expression_enabled:
        expression = cfg.get("_cached_expression") or _DEFAULT_EXPRESSION_RESULT
    else:
        expression = dict(_DEFAULT_EXPRESSION_RESULT)
        cfg["_latest_expression"] = expression
        cfg["_expression_status"] = "disabled_in_action_mode"

    source = {
        "wave": dict(wave_candidate),
        "heart": {
            "active": bool(is_heart),
            "confidence": round(float(heart_confidence if is_heart else 0.0), 3),
            "people": people_count,
            "stale": bool(heart_stale),
            "detail": heart.get("detail", {}),
        },
        "thumb": {
            "active": bool(is_thumb),
            "confidence": round(float(thumb_confidence if is_thumb else 0.0), 3),
            "people": people_count,
            "stale": bool(heart_stale),
            "detail": heart.get("detail", {}),
        },
        "expression": dict(expression),
    }

    cfg["latest_action_source"] = source
    cfg["latest_hand_count"] = cfg.get("_heart_hand_box_count", 0)

    action_payload = fuse_interaction(source, people_count, cfg)
    action_payload["people"] = people_count
    cfg["latest_action_payload"] = action_payload

    draw_processed_status(image_pred, keypoints_list, cfg)

    if source["wave"].get("active"):
        draw_wave_action(image_pred, source["wave"].get("confidence", 0.0))

    if source["heart"].get("active"):
        draw_action_label(
            image_pred,
            "heart",
            source["heart"].get("confidence", 0.0),
            origin=(30, 330),
        )

    if source["thumb"].get("active"):
        draw_action_label(
            image_pred,
            "thumb",
            source["thumb"].get("confidence", 0.0),
            origin=(30, 400),
        )

    return image_pred, keypoints_list, action_payload


def recognize_heart(image, cfg, people):
    detector = cfg.get("_heart_detector")

    if detector is None:
        result = {
            "action": "none",
            "confidence": 0.0,
            "detail": {"reason": "heart_detector_unavailable"},
        }
    else:
        result = detector.detect_with_pose(image, people)

    detail = result.get("detail", {})
    hand_boxes = detail.get("hand_boxes", [])

    cfg["_latest_heart"] = result
    cfg["_latest_thumb"] = {
        "action": "thumb" if result.get("detail", {}).get("actions", {}).get("thumb", {}).get("active") else "none",
        "confidence": result.get("detail", {}).get("actions", {}).get("thumb", {}).get("confidence", 0.0),
        "detail": detail,
    }
    cfg["_heart_status"] = detail.get("reason", result.get("action", "none"))
    cfg["_thumb_status"] = detail.get("actions", {}).get("thumb", {}).get("reason", "")
    cfg["_heart_pose_confidence"] = float(detail.get("pose_confidence", 0.0) or 0.0)
    cfg["_heart_hand_confidence"] = float(detail.get("hand_confidence", 0.0) or 0.0)
    cfg["_heart_hand_box_count"] = len(hand_boxes)
    cfg["_heart_chest_region"] = detail.get("chest_region")

    return result


def update_frame_fps(cfg):
    now = time.time()
    previous = cfg.get("_last_frame_ts")

    if previous:
        elapsed = max(now - float(previous), 1e-6)
        cfg["_latest_fps"] = 1.0 / elapsed

    cfg["_last_frame_ts"] = now


def draw_processed_status(image, keypoints_list, cfg):
    """Draw a compact two-line status box in the bottom-right corner.

    Verbose debug fields (RAW/MAX/C4/KPT/BOX/Q/NMS/CHEST) used to be drawn
    too, which covered most of the frame. They're still tracked in cfg for
    /health diagnostics, just no longer overlaid on the video.
    """
    h, w = image.shape[:2]

    line1 = "PEOPLE:%d  FPS:%.1f" % (
        int(cfg.get("latest_people_count", len(keypoints_list))),
        cfg.get("_latest_fps", 0.0),
    )
    line2 = "POSE:%d  HAND:%d" % (
        len(keypoints_list),
        cfg.get("_heart_hand_box_count", 0),
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 1
    line_h = 22
    pad_x = 10
    pad_y = 8

    # Auto-fit width to longest line.
    text_w = max(
        cv2.getTextSize(line1, font, scale, thickness)[0][0],
        cv2.getTextSize(line2, font, scale, thickness)[0][0],
    )
    box_w = text_w + pad_x * 2
    box_h = line_h * 2 + pad_y

    margin = 12
    x2 = w - margin
    y2 = h - margin
    x1 = max(0, x2 - box_w)
    y1 = max(0, y2 - box_h)

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), -1)
    text_x = x1 + pad_x
    cv2.putText(image, line1, (text_x, y1 + pad_y + 14),
                font, scale, (0, 255, 0), thickness, cv2.LINE_AA)
    cv2.putText(image, line2, (text_x, y1 + pad_y + 14 + line_h),
                font, scale, (0, 255, 0), thickness, cv2.LINE_AA)


def draw_action_label(image, action, confidence, origin=(30, 62)):
    label = "%s %.2f" % (action, float(confidence))

    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
    box_right = max(210, origin[0] + 12 + text_size[0])

    cv2.rectangle(image, (20, origin[1] - 42), (box_right, origin[1] + 20), (0, 0, 0), -1)
    cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 4)
    cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 2)


class SharedCameraWorker:
    """
    共享摄像头工作线程。

    目的：
    1. 后端只打开一次 cv2.VideoCapture。
    2. 多个浏览器窗口访问视频流时，不再重复打开 /dev/video0。
    3. 同时缓存两种画面：
       - raw_frame：原始干净画面，给 AR 拍照使用。
       - debug_frame：带骨架和调试信息的画面，给 /video_feed 调试使用。
    """

    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg

        self.lock = threading.Lock()
        self.frame_ready = threading.Event()

        self.running = False
        self.capture_thread = None
        self.inference_thread = None
        self.cap = None
        self.light_analyzer = LightQualityAnalyzer(cfg)
        self.preprocessor = AdaptivePreprocessor(cfg)

        # latest_capture is the freshest cv2.VideoCapture.read() output. The
        # capture thread keeps overwriting it as fast as the camera produces.
        # The inference thread reads it (always the newest frame, never a
        # queued backlog) and writes latest_debug_frame.
        # AR clients read latest_raw_frame, which mirrors latest_capture and
        # therefore never has to wait for inference to finish.
        self.latest_capture = None
        self.latest_raw_frame = None
        self.latest_debug_frame = None
        self.latest_ts = 0.0
        self.latest_debug_ts = 0.0
        self.latest_debug_capture_seq = 0
        self.latest_error = ""

        self.frame_id = 0
        self.capture_fps = 0.0
        self._last_capture_ts = 0.0
        # Sequence counters bumped every time the corresponding "latest_*"
        # is rewritten. make_camera_stream uses them to push a new frame
        # to the client the moment it's available, instead of polling on a
        # fixed FPS timer (which used to add ~67 ms of artificial delay).
        self.capture_seq = 0
        self.inference_seq = 0
        self.read_fail_count = 0
        self.consecutive_read_failures = 0
        self.reconnect_count = 0
        self.stale_reconnect_count = 0
        self.last_reconnect_reason = ""

    def start(self):
        if self.running:
            return

        self.running = True
        # Two daemon threads: capture loops the camera at full speed, inference
        # consumes only the newest captured frame. This decouples AR latency
        # from the model pipeline.
        self.capture_thread = threading.Thread(
            target=self._capture_loop, name="CameraCapture", daemon=True
        )
        self.inference_thread = threading.Thread(
            target=self._inference_loop, name="CameraInference", daemon=True
        )
        self.capture_thread.start()
        self.inference_thread.start()

    def stop(self):
        self.running = False
        # Capture thread releases self.cap inside its own finally; we just
        # signal it to exit. Wait briefly so /api/health doesn't see a half
        # torn-down state.
        for t in (self.capture_thread, self.inference_thread):
            if t is not None and t.is_alive():
                try:
                    t.join(timeout=2.0)
                except Exception:
                    pass

    def get_frame(self, draw_overlay=True, timeout=2.0):
        """
        draw_overlay=True  返回带骨架调试画面。
        draw_overlay=False 返回干净原始画面。
        """
        self.start()

        has_frame = self.frame_ready.wait(timeout=timeout)

        with self.lock:
            if not has_frame:
                return None, self.latest_error or "Waiting for camera frame"

            frame = self.latest_debug_frame if draw_overlay else self.latest_raw_frame

            if frame is None:
                return None, self.latest_error or "No frame available"

            return frame.copy(), self.latest_error

    def get_frame_with_seq(self, draw_overlay=True, timeout=2.0):
        """Same as get_frame() but also returns the per-stream sequence number.

        make_camera_stream uses this to detect "is this a new frame I haven't
        sent yet?" — if not, it sleeps briefly and retries instead of
        re-encoding and re-sending the same JPEG, which used to happen on
        the fixed-FPS sleep timer.
        """
        self.start()
        has_frame = self.frame_ready.wait(timeout=timeout)
        with self.lock:
            if not has_frame:
                return None, self.latest_error or "Waiting for camera frame", 0, 0.0
            if draw_overlay:
                frame, seq, ts = self._select_debug_or_raw_locked()
            else:
                frame = self.latest_raw_frame
                seq = self.capture_seq
                ts = self.latest_ts
            if frame is None:
                return None, self.latest_error or "No frame available", 0, 0.0
            return frame.copy(), self.latest_error, seq, ts

    def _select_debug_or_raw_locked(self):
        debug_stale_after = float(self.cfg.get("main_debug_stale_after_seconds", 1.0) or 1.0)
        now = time.time()
        debug_age = now - self.latest_debug_ts if self.latest_debug_ts else 999999.0
        if self.latest_debug_frame is not None and debug_age <= debug_stale_after:
            return self.latest_debug_frame, self.inference_seq, self.latest_debug_ts
        if self.latest_raw_frame is None:
            return self.latest_debug_frame, self.inference_seq, self.latest_debug_ts
        frame = self.latest_raw_frame.copy()
        label = "ACTION overlay updating"
        if self.latest_debug_ts:
            label += " %.1fs" % debug_age
        self._draw_mode_label(frame, label)
        return frame, self.capture_seq, self.latest_ts

    def _resolve_source(self):
        source = self.cfg.get("interaction_source")
        if source in (None, ""):
            source = self.cfg.get("camera_index")
        if source in (None, ""):
            source = (self.cfg.get("main_camera") or {}).get("index")
        if source in (None, ""):
            source = self.cfg.get("default_source", 0)
        self.cfg["interaction_source"] = source
        source_info = resolve_video_source(source)
        self.cfg["_camera_source_info"] = describe_video_source(source_info)
        if source_info.get("type") == "usb":
            self.cfg["camera_index"] = int(source_info.get("value"))
        return source_info

    def health(self):
        now = time.time()
        last_age_ms = (now - self.latest_ts) * 1000.0 if self.latest_ts else None
        source_info = self.cfg.get("_camera_source_info") or {}
        probe = self.cfg.get("_camera_probe") or {}
        return {
            "id": (self.cfg.get("main_camera") or {}).get("id", "main"),
            "index": self.cfg.get("_camera_index_used", self.cfg.get("camera_index")),
            "source": source_info.get("raw", self.cfg.get("interaction_source")),
            "resolved_source": source_info.get("value", ""),
            "source_type": source_info.get("type", ""),
            "enabled": bool((self.cfg.get("main_camera") or {}).get("enabled", True)),
            "opened": bool(self.cfg.get("_camera_opened", False)),
            "fps": round(float(self.capture_fps), 2),
            "width": probe.get("width", 0.0),
            "height": probe.get("height", 0.0),
            "first_frame_ok": bool(self.cfg.get("_camera_first_frame_ok", False)),
            "inference_fps": round(float(self.cfg.get("_latest_fps", 0.0) or 0.0), 2),
            "error": self.latest_error or self.cfg.get("_camera_error", ""),
            "last_frame_age_ms": round(last_age_ms, 1) if last_age_ms is not None else None,
            "capture_seq": int(self.capture_seq),
            "inference_seq": int(self.inference_seq),
            "read_fail_count": int(self.read_fail_count),
            "consecutive_read_failures": int(self.consecutive_read_failures),
            "reconnect_count": int(self.reconnect_count),
            "stale_reconnect_count": int(self.stale_reconnect_count),
            "last_reconnect_reason": self.last_reconnect_reason,
        }

    def _open_camera(self):
        source_info = self._resolve_source()
        if source_info.get("error"):
            print("[video_source] interaction warning: %s" % source_info.get("error"), flush=True)

        cap = open_video_capture(
            source_info,
            width=self.cfg.get("camera_width"),
            height=self.cfg.get("camera_height"),
            fps=self.cfg.get("camera_fps"),
            fourcc=self.cfg.get("camera_fourcc", "MJPG"),
        )
        probe = probe_video_capture(cap)
        self.cfg["_camera_probe"] = probe
        print(
            "[video_source] interaction raw=%s resolved=%s type=%s opened=%s width=%.1f height=%.1f fps=%.3f"
            % (
                source_info.get("raw"),
                (self.cfg.get("_camera_source_info") or {}).get("value", source_info.get("value")),
                source_info.get("type"),
                probe.get("opened"),
                probe.get("width", 0.0),
                probe.get("height", 0.0),
                probe.get("fps", 0.0),
            ),
            flush=True,
        )

        if not cap.isOpened():
            raise RuntimeError("Failed to open video source %s" % source_info.get("raw"))

        self.cfg["_camera_opened"] = True
        if source_info.get("type") == "usb":
            self.cfg["_camera_index_used"] = int(source_info.get("value"))
        else:
            self.cfg["_camera_index_used"] = source_info.get("value")

        return cap

    def _is_network_source(self):
        source_info = self.cfg.get("_camera_source_info") or {}
        return source_info.get("type") in ("rtsp", "ip_camera", "network_stream")

    def _release_camera(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.cfg["_camera_opened"] = False

    def _reopen_camera(self, reason):
        self.last_reconnect_reason = reason
        self.reconnect_count += 1
        if reason == "stale":
            self.stale_reconnect_count += 1
        self._release_camera()
        time.sleep(0.2)
        try:
            self.cap = self._open_camera()
            self.consecutive_read_failures = 0
            self.latest_error = ""
            self.cfg["_camera_error"] = ""
            return True
        except Exception as exc:
            error_text = "reopen_failed:%s:%s" % (exc.__class__.__name__, exc)
            self.latest_error = error_text
            self.cfg["_camera_error"] = error_text
            return False

    def _capture_loop(self):
        """Tight loop: read camera frames as fast as the device allows.

        Writes latest_capture and latest_raw_frame on every read so AR
        clients (which only need raw frames) get the freshest possible
        image without ever waiting for the inference pipeline.
        """
        try:
            self.cap = self._open_camera()
            self.latest_error = ""
            first_frame_checked = False

            while self.running:
                if self.cap is None:
                    self._reopen_camera("cap_missing")
                    time.sleep(0.05)
                    continue

                ret, img_frame = self.cap.read()

                if not ret or img_frame is None:
                    if not first_frame_checked:
                        self.cfg["_camera_first_frame_ok"] = False
                        first_frame_checked = True
                        print("[video_source] interaction first_frame_ok=False", flush=True)
                    source_info = self.cfg.get("_camera_source_info") or {}
                    if source_info.get("type") == "local_video":
                        try:
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except Exception:
                            pass
                        time.sleep(0.005)
                        continue
                    self.read_fail_count += 1
                    self.consecutive_read_failures += 1
                    self.latest_error = "Failed to read camera frame"
                    threshold = int(self.cfg.get("main_read_fail_reconnect_threshold", 30) or 30)
                    stale_after = float(self.cfg.get("main_stale_reconnect_seconds", 2.0) or 2.0)
                    stale = bool(self.latest_ts and time.time() - self.latest_ts > stale_after)
                    if self._is_network_source() and self.consecutive_read_failures >= threshold:
                        self._reopen_camera("read_fail")
                    elif self._is_network_source() and stale:
                        self._reopen_camera("stale")
                    # Don't tight-spin on a dead camera; brief back-off.
                    time.sleep(0.02)
                    continue

                if not first_frame_checked or not self.cfg.get("_camera_first_frame_ok", False):
                    self.cfg["_camera_first_frame_ok"] = True
                    first_frame_checked = True
                    print(
                        "[video_source] interaction first_frame_ok=True shape=%s"
                        % (getattr(img_frame, "shape", None),),
                        flush=True,
                    )

                now = time.time()
                if self._last_capture_ts:
                    instant_fps = 1.0 / max(now - self._last_capture_ts, 1e-6)
                    probe_fps = float((self.cfg.get("_camera_probe") or {}).get("fps", 0.0) or 0.0)
                    if probe_fps > 0:
                        instant_fps = min(instant_fps, probe_fps * 2.0)
                    self.capture_fps = instant_fps if not self.capture_fps else (0.85 * self.capture_fps + 0.15 * instant_fps)
                self._last_capture_ts = now
                self.consecutive_read_failures = 0

                with self.lock:
                    # The inference thread reads latest_capture; AR clients
                    # read latest_raw_frame. Both updated immediately so
                    # there's no head-of-line blocking from inference.
                    self.latest_capture = img_frame
                    self.latest_raw_frame = img_frame.copy()
                    if self.latest_debug_frame is None:
                        # Until the inference thread has produced its first
                        # debug frame, hand the raw frame to debug consumers
                        # too, so /video_feed isn't blank for the first ~80 ms.
                        self.latest_debug_frame = img_frame.copy()
                        self.latest_debug_ts = now
                        self.latest_debug_capture_seq = self.capture_seq
                        self.inference_seq += 1
                    self.latest_ts = now
                    self.latest_error = ""
                    self.capture_seq += 1

                self.frame_ready.set()

        except Exception as exc:
            error_text = "%s: %s" % (exc.__class__.__name__, exc)
            self.latest_error = error_text
            self.cfg["_camera_opened"] = False
            self.cfg["_camera_error"] = error_text

            status_frame = build_status_frame(
                "Camera unavailable",
                [
                    error_text,
                    "Check /dev/video*, camera_index, and whether another process is using camera.",
                ],
            )

            with self.lock:
                self.latest_raw_frame = status_frame
                self.latest_debug_frame = status_frame
                self.latest_ts = time.time()

            self.frame_ready.set()

            # Keep the thread alive so debug clients can read the error frame
            # until stop() flips self.running.
            while self.running:
                time.sleep(1.0)

        finally:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

            self.cfg["_camera_opened"] = False

    def _inference_loop(self):
        """Consume the freshest captured frame, run model, update debug_frame.

        Never reads cv2.VideoCapture directly. By only ever copying
        latest_capture (the most recent frame) we automatically skip any
        backlog that built up while a previous inference was running, so
        the displayed debug overlay stays close to real time even when
        per-frame inference is slow.
        """
        # Wait for the capture thread to produce the first frame.
        if not self.frame_ready.wait(timeout=10.0):
            self.latest_error = self.latest_error or "Capture thread did not produce a frame"
            return

        last_mode_run_at = 0.0
        last_inferred_capture_seq = -1
        while self.running:
            with self.lock:
                src = None if self.latest_capture is None else self.latest_capture.copy()
                src_seq = int(self.capture_seq)
                src_ts = float(self.latest_ts or 0.0)

            if src is None:
                time.sleep(0.005)
                continue
            if src_seq == last_inferred_capture_seq:
                time.sleep(0.005)
                continue
            stale_after = float(self.cfg.get("main_stale_reconnect_seconds", 2.0) or 2.0)
            if src_ts and time.time() - src_ts > stale_after:
                time.sleep(0.02)
                continue

            mode = self._current_mode()
            min_interval = self._mode_min_interval(mode)
            now = time.time()
            if min_interval > 0.0 and now - last_mode_run_at < min_interval:
                time.sleep(min(0.02, max(0.001, min_interval - (now - last_mode_run_at))))
                continue
            last_mode_run_at = now

            try:
                debug_frame, keypoints_list, action_payload = self._run_mode_task(src, mode)
                self.cfg["latest_people_count"] = len(keypoints_list)
                self.cfg["latest_hand_count"] = self.cfg.get("_heart_hand_box_count", 0)
                self.cfg["latest_action_payload"] = action_payload
                try:
                    ensure_result_cache(self.cfg).update_main(action_payload)
                except Exception:
                    pass

                with self.lock:
                    self.latest_debug_frame = debug_frame.copy()
                    self.latest_debug_ts = src_ts or time.time()
                    self.latest_debug_capture_seq = src_seq
                    self.latest_error = ""
                    self.inference_seq += 1
                    last_inferred_capture_seq = src_seq

                self.frame_id += 1

            except Exception as exc:
                error_text = "%s: %s" % (exc.__class__.__name__, exc)
                self.latest_error = error_text

                status_frame = build_status_frame(
                    "Inference error",
                    [
                        error_text,
                        "Check model output, pose parser, expression model, or /health.",
                    ],
                )

                with self.lock:
                    self.latest_debug_frame = status_frame

                # Brief pause so a persistent inference error doesn't burn CPU.
                time.sleep(0.1)

    def _run_mode_task(self, frame, mode):
        mode = mode if mode in self.cfg.get("available_modes", ["action", "story", "ar", "idle"]) else "action"
        self.cfg["_main_mode_task"] = (self.cfg.get("mode_main_tasks") or {}).get(mode, mode)
        self.cfg["_main_mode_policy"] = (self.cfg.get("mode_main_policies") or {}).get(mode, "")
        if mode == "action":
            src_for_infer = self._prepare_inference_frame(frame)
            return infer_frame_with_vis(
                src_for_infer,
                self.model,
                self.cfg,
                frame_id=self.frame_id,
            )
        if mode == "story":
            return self._run_story_expression(frame)
        return self._run_raw_mode(frame, mode)

    def _run_story_expression(self, frame):
        src_for_infer = self._prepare_inference_frame(frame)
        update_frame_fps(self.cfg)
        expression_enabled = bool(self.cfg.get("story_enable_expression", True)) and bool(self.cfg.get("story_enable_face", True))
        if expression_enabled:
            raw_expression = recognize_story_expression(src_for_infer, self.cfg.get("_expression_recognizer"))
            state_machine = self.cfg.get("_expression_state_machine")
            if state_machine is None:
                state_machine = ExpressionStateMachine(self.cfg)
                self.cfg["_expression_state_machine"] = state_machine
            expression = state_machine.update(raw_expression, now=time.monotonic())
        else:
            expression = dict(_DEFAULT_EXPRESSION_RESULT)
            self.cfg["_latest_expression"] = expression
            self.cfg["_latest_expression_raw"] = expression
            self.cfg["_expression_status"] = "disabled_in_story_mode"
        raw_expression = self.cfg.get("_latest_expression_raw") or expression
        payload = self._idle_payload("story", expression=expression)
        self.cfg["latest_story_result"] = {
            "status": "ok",
            "mode": "story",
            "expression": expression,
            "raw_expression": raw_expression,
            "people": 0,
            "ts": payload["ts"],
        }
        debug_frame = frame.copy()
        self._draw_story_expression_hud(debug_frame, expression, raw_expression)
        return debug_frame, [], payload

    def _run_raw_mode(self, frame, mode):
        payload = self._idle_payload(mode)
        debug_frame = frame.copy()
        self._draw_mode_label(debug_frame, "%s raw stream" % mode.upper())
        return debug_frame, [], payload

    def _idle_payload(self, mode, expression=None):
        expression = dict(expression or _DEFAULT_EXPRESSION_RESULT)
        source = {
            "wave": {
                "active": False,
                "confidence": 0.0,
                "people": 0,
                "amplitude": 0.0,
                "amplitude_level": None,
            },
            "heart": {"active": False, "confidence": 0.0, "people": 0, "stale": False, "detail": {}},
            "thumb": {"active": False, "confidence": 0.0, "people": 0, "stale": False, "detail": {}},
            "expression": expression,
        }
        payload = {
            "status": "ok",
            "action": "idle",
            "confidence": 0.0,
            "id": int(self.frame_id),
            "ts": time.time(),
            "people": 0,
            "source": source,
            "mode": mode,
            "source_mode": mode,
        }
        self.cfg["latest_action_source"] = source
        self.cfg["latest_people_count"] = 0
        self.cfg["latest_hand_count"] = 0
        self.cfg["latest_action_payload"] = payload
        return payload

    def _current_mode(self):
        mode = str(self.cfg.get("current_mode") or "action").lower()
        return mode if mode in self.cfg.get("available_modes", ["action", "story", "ar", "idle"]) else "action"

    def _mode_min_interval(self, mode):
        if mode in ("action", "story"):
            fps = float(self.cfg.get("main_inference_target_fps", 5.0) or 5.0)
        else:
            fps = float(self.cfg.get("main_idle_update_fps", 2.0) or 2.0)
        return 1.0 / max(fps, 0.1)

    def _draw_mode_label(self, frame, text):
        try:
            cv2.putText(
                frame,
                text,
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        except Exception:
            pass

    def _draw_story_expression_hud(self, frame, expression, raw_expression):
        try:
            expression = expression or {}
            raw_expression = raw_expression or {}
            subject = expression.get("subject") or raw_expression.get("subject") or {}
            subject_box = subject.get("box") or expression.get("face")
            candidate_count = int(subject.get("candidate_count", 0) or 0)
            subject_index = int(subject.get("index", 0) or 0) + 1 if subject_box else 0
            subject_score = float(subject.get("score", 0.0) or 0.0)
            stable_label = str(expression.get("label", "neutral"))
            stable_conf = float(expression.get("confidence", 0.0) or 0.0)
            raw_label = str(raw_expression.get("label", raw_expression.get("raw_label", "neutral")))
            raw_conf = float(raw_expression.get("confidence", raw_expression.get("raw_confidence", 0.0)) or 0.0)
            available = bool(expression.get("available", False))
            stable_count = int(expression.get("stable_count", 0) or 0)
            window_size = int(expression.get("window_size", 0) or 0)

            lines = [
                "STORY EXPRESSION",
                "stable: %-8s %.2f  %s" % (stable_label, stable_conf, "OK" if available else "LOW"),
                "raw:    %-8s %.2f" % (raw_label, raw_conf),
                "subject: %s/%s score %.2f  window %s/%s" % (
                    subject_index,
                    candidate_count,
                    subject_score,
                    stable_count,
                    window_size,
                ),
            ]
            self._draw_hud_panel(frame, lines, origin=(16, 16))
            if subject_box:
                self._draw_subject_box(frame, subject_box, stable_label, stable_conf)
        except Exception as exc:
            self.cfg["_story_overlay_error"] = "%s:%s" % (exc.__class__.__name__, exc)

    def _draw_hud_panel(self, frame, lines, origin=(16, 16)):
        x, y = origin
        height, width = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.46 if width <= 700 else 0.58
        thickness = 1
        line_h = int(22 if width <= 700 else 28)
        pad_x = 10
        pad_y = 8
        sizes = [cv2.getTextSize(str(line), font, scale, thickness)[0] for line in lines]
        panel_w = min(width - x - 12, max(size[0] for size in sizes) + pad_x * 2)
        panel_h = len(lines) * line_h + pad_y * 2
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h), (20, 24, 30), -1)
        cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)
        cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h), (0, 210, 255), 1)
        for i, line in enumerate(lines):
            color = (0, 240, 255) if i == 0 else (245, 245, 245)
            cv2.putText(
                frame,
                str(line),
                (x + pad_x, y + pad_y + 16 + i * line_h),
                font,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    def _draw_subject_box(self, frame, box, label, confidence):
        x, y, w, h = [int(v) for v in box[:4]]
        height, width = frame.shape[:2]
        x1 = max(0, min(width - 1, x))
        y1 = max(0, min(height - 1, y))
        x2 = max(0, min(width - 1, x + w))
        y2 = max(0, min(height - 1, y + h))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 240, 255), 2)
        tag = "subject %s %.2f" % (label, float(confidence or 0.0))
        tag_size = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        tag_y1 = max(0, y1 - tag_size[1] - 8)
        cv2.rectangle(frame, (x1, tag_y1), (min(width - 1, x1 + tag_size[0] + 8), y1), (20, 24, 30), -1)
        cv2.putText(frame, tag, (x1 + 4, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 255), 1, cv2.LINE_AA)

    def _prepare_inference_frame(self, frame):
        if not self.cfg.get("illum_enabled", True):
            self.cfg["_illumination"] = {
                "state": "disabled",
                "mean_brightness": 0.0,
                "dark_ratio": 0.0,
                "over_ratio": 0.0,
            }
            return frame
        light_state = self.light_analyzer.analyze(frame)
        self.cfg["_illumination"] = light_state
        try:
            return self.preprocessor.process(frame, light_state)
        except Exception as exc:
            self.cfg["_illumination_error"] = "%s:%s" % (exc.__class__.__name__, exc)
            return frame


def get_camera_worker(model, cfg):
    """
    从 cfg 中获取共享摄像头 worker。
    整个 Flask 进程里只创建一个 worker。
    """
    worker = cfg.get("_camera_worker")

    if worker is None:
        worker = SharedCameraWorker(model, cfg)
        cfg["_camera_worker"] = worker

    return worker


def ensure_camera_worker(model, cfg):
    """
    确保摄像头后台线程启动。

    用途：
    - /api/action 被轮询时，即使没有打开 /video_feed，也能持续更新识别结果。
    - /video_feed 和 /ar_video_feed 共用同一个摄像头线程。
    """
    if model is None:
        return None

    worker = get_camera_worker(model, cfg)
    worker.start()
    return worker


def shutdown_camera_worker(cfg):
    worker = cfg.get("_camera_worker")

    if worker is not None:
        worker.stop()


def make_camera_stream(model, cfg, draw_overlay=True):
    """
    MJPEG 视频流。

    draw_overlay=True:
        /video_feed 使用，输出带骨架、调试信息的画面。

    draw_overlay=False:
        /ar_video_feed 使用，输出原始干净画面，给 AR 拍照。
    """
    if model is None:
        error = cfg.get("_pose_model_error", "unknown")
        yield from make_status_stream(
            cfg,
            "Pose model unavailable",
            [
                "Check /health models.pose.error",
                "error: %s" % error,
                "path: %s" % cfg.get("pose_model_path", ""),
            ],
        )
        return

    worker = ensure_camera_worker(model, cfg)

    # Event-driven streaming: as soon as the worker has produced a new frame
    # (capture_seq for raw / inference_seq for debug overlay), encode and
    # ship it. The previous fixed-FPS sleep added ~67 ms of artificial delay
    # per frame and was the last big avoidable latency source.
    #
    # cfg.stream_max_fps caps how often we'll yield (defaults to 60). Set
    # to 0 to disable the cap entirely. The cap exists to avoid burning
    # CPU on JPEG encode if a producer were to ever exceed display rates.
    max_fps = float(cfg.get("main_stream_max_fps", cfg.get("stream_max_fps", 10)))
    min_interval = 1.0 / max_fps if max_fps > 0 else 0.0
    jpeg_quality = int(cfg.get("stream_jpeg_quality", 75))
    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(1, min(100, jpeg_quality))]

    last_seq = -1
    last_yield_at = 0.0

    while True:
        # Optional per-client max-fps cap.
        if min_interval > 0.0:
            elapsed = time.time() - last_yield_at
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)

        frame, error, seq, capture_ts = worker.get_frame_with_seq(draw_overlay=draw_overlay, timeout=2.0)
        capture_ts = float(capture_ts or time.time())

        # Skip if it's still the same frame we already sent.
        if frame is not None and seq == last_seq:
            time.sleep(0.005)
            continue

        if frame is None:
            frame = build_status_frame(
                "Waiting for camera",
                [
                    error or "No frame available",
                    "Check camera connection and /health.",
                ],
            )

        ok, buffer = cv2.imencode(".jpg", frame, jpeg_params)
        if ok:
            jpeg_bytes = buffer.tobytes()
            header = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + ("X-Capture-Ts: %.3f\r\n" % capture_ts).encode()
                + ("Content-Length: %d\r\n\r\n" % len(jpeg_bytes)).encode()
            )
            yield header + jpeg_bytes + b"\r\n"
            last_seq = seq
            last_yield_at = time.time()


def make_status_stream(cfg, title, lines, width=960, height=540):
    cfg["latest_people_count"] = 0
    cfg["latest_hand_count"] = 0
    cfg["latest_action_payload"] = {
        "status": "ok",
        "action": "idle",
        "confidence": 0.0,
        "id": 0,
        "ts": time.time(),
        "people": 0,
        "source": {
            "wave": {
                "active": False,
                "confidence": 0.0,
                "people": 0,
                "amplitude": 0.0,
                "amplitude_level": None,
            },
            "heart": {"active": False, "confidence": 0.0, "people": 0, "stale": False, "detail": {}},
            "thumb": {"active": False, "confidence": 0.0, "people": 0, "stale": False, "detail": {}},
            "expression": dict(_DEFAULT_EXPRESSION_RESULT),
        },
    }

    while True:
        frame = build_status_frame(title, lines, width=width, height=height)
        ok, buffer = cv2.imencode(".jpg", frame)

        if ok:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

        time.sleep(1.0)


def build_status_frame(title, lines, width=960, height=540):
    frame = np.full((height, width, 3), (28, 34, 42), dtype=np.uint8)

    cv2.rectangle(frame, (36, 36), (width - 36, height - 36), (20, 24, 30), -1)
    cv2.rectangle(frame, (36, 36), (width - 36, height - 36), (80, 110, 150), 2)

    cv2.putText(frame, str(title), (64, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 220, 255), 3)

    y = 165
    for line in lines:
        text = str(line)
        if len(text) > 92:
            text = text[:89] + "..."
        cv2.putText(frame, text, (64, y), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (235, 240, 245), 2)
        y += 42

    cv2.putText(
        frame,
        "Headless mode: see /health for diagnostics",
        (64, height - 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (150, 190, 230),
        2,
    )

    return frame


def infer_video(video_path, model, cfg):
    cap = cv2.VideoCapture(video_path)
    frame_id = 0

    while True:
        ret, img_frame = cap.read()

        if not ret:
            break

        image_pred, keypoints_list, _payload = infer_frame_with_vis(
            img_frame,
            model,
            cfg,
            frame_id=frame_id,
            bgr2rgb=True,
        )

        handle_preview(image_pred, keypoints_list, frame_id, cfg)
        frame_id += 1

    cap.release()


def find_camera_index():
    for index in range(10):
        cap = cv2.VideoCapture(index)
        ret, _ = cap.read()
        cap.release()

        if ret:
            return index

    raise ValueError("No camera found.")


def infer_camera(model, cfg):
    camera_index = find_camera_index()
    cap = cv2.VideoCapture(camera_index)
    frame_id = 0

    while True:
        ret, img_frame = cap.read()

        if not ret:
            break

        image_pred, keypoints_list, _payload = infer_frame_with_vis(
            img_frame,
            model,
            cfg,
            frame_id=frame_id,
        )

        handle_preview(image_pred, keypoints_list, frame_id, cfg)
        frame_id += 1

    cap.release()


def handle_preview(image_pred, keypoints_list, frame_id, cfg):
    save_interval = cfg.get("save_interval", 30)
    log_interval = cfg.get("log_interval", 30)
    preview_path = cfg.get("preview_path", "wave_preview.jpg")

    if frame_id % save_interval == 0:
        cv2.imwrite(preview_path, image_pred)

    if frame_id % log_interval == 0:
        print("frame=%d, people=%d, preview=%s" % (frame_id, len(keypoints_list), preview_path))


def _cleanup_all_workers():

    pass


atexit.register(_cleanup_all_workers)
