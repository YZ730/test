import threading
import time
from pathlib import Path

import cv2

from camera import build_status_frame, ensure_camera_worker
from core.result_cache import ensure_result_cache
from core.safety_state import build_safety_levels, safety_1_people_status
from fence_store import load_all_fences, save_camera_fences
from e_fence_yolov8n import (
    DEFAULT_MODEL_PATH,
    Detection,
    detect_people,
    draw_overlay,
    mark_zone,
    resolve_zone,
)
from video_source import (
    describe_video_source,
    open_video_capture,
    probe_video_capture,
    redact_uri,
    resolve_video_source,
)

try:
    from ais_bench.infer.interface import InferSession
except Exception as exc:  # pragma: no cover - depends on 310B runtime
    InferSession = None
    AIS_BENCH_IMPORT_ERROR = exc
else:
    AIS_BENCH_IMPORT_ERROR = None


def _redact_uri(uri):
    return redact_uri(uri)


def _classify_safety_error(error):
    value = str(error or "")
    if not value or value == "not_started":
        return ""
    if value == "npu_busy_drop":
        return "performance"
    if any(token in value for token in ("model", "ais_bench", "infer")):
        return "model"
    if any(token in value for token in ("camera", "frame", "capture", "opened", "read")):
        return "camera"
    return "data"


class SafetyCameraWorker:
    def __init__(self, camera_cfg, app_cfg=None):
        self.camera_cfg = dict(camera_cfg)
        self.app_cfg = app_cfg or {}
        self.camera_id = str(self.camera_cfg.get("id"))
        configured_source = self.camera_cfg.get("source", None)
        if configured_source == "main":
            self.source_info = None
            self.source = "main"
            self.uri = ""
            self.index = int(self.camera_cfg.get("index", 0))
        else:
            raw_source = self.camera_cfg.get("uri") or self.camera_cfg.get("url")
            if raw_source in (None, ""):
                raw_source = configured_source if configured_source not in (None, "", "usb") else self.camera_cfg.get("index", 0)
            self.source_info = resolve_video_source(raw_source)
            self.camera_cfg["_source_info"] = describe_video_source(self.source_info)
            self.source = str(self.source_info.get("type") or "usb")
            self.uri = str(self.source_info.get("value") or "") if self.source in ("rtsp", "ip_camera", "network_stream") else ""
            self.index = int(self.source_info.get("value")) if self.source == "usb" else int(self.camera_cfg.get("index", -1))
        self.enabled = bool(self.camera_cfg.get("enabled", True))
        self.lock = threading.Lock()
        self.frame_ready = threading.Event()
        self.running = False
        self.thread = None
        self.cap = None
        self.latest_frame = None
        self.latest_overlay = None
        self.latest_ts = 0.0
        self.latest_error = "not_started"
        self.opened = False
        self.capture_seq = 0
        self._last_capture_ts = 0.0
        self.capture_fps = 0.0
        self.read_fail_count = 0
        self.consecutive_read_failures = 0
        self.reconnect_count = 0
        self.stale_reconnect_count = 0
        self.last_reconnect_reason = ""

    def start(self):
        if self.running or not self.enabled:
            return
        self.running = True
        if self.source == "main":
            self.latest_error = ""
            return
        self.thread = threading.Thread(
            target=self._capture_loop,
            name="SafetyCameraCapture-%s" % self.camera_id,
            daemon=True,
        )
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def snapshot(self):
        if self.source == "main":
            return self._snapshot_from_main()
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            return {
                "frame": frame,
                "seq": self.capture_seq,
                "ts": self.latest_ts,
                "error": self.latest_error,
                "opened": self.opened,
            }

    def latest_overlay_frame(self):
        if self.source == "main":
            with self.lock:
                if self.latest_overlay is not None:
                    return self.latest_overlay.copy(), self.capture_seq, self.latest_ts, self.latest_error
            snapshot = self._snapshot_from_main()
            return snapshot.get("frame"), snapshot.get("seq", 0), snapshot.get("ts", 0.0), snapshot.get("error", "")
        with self.lock:
            if self.latest_overlay is not None:
                return self.latest_overlay.copy(), self.capture_seq, self.latest_ts, self.latest_error
            if self.latest_frame is not None:
                return self.latest_frame.copy(), self.capture_seq, self.latest_ts, self.latest_error
            return None, self.capture_seq, self.latest_ts, self.latest_error

    def set_overlay(self, frame):
        with self.lock:
            self.latest_overlay = None if frame is None else frame.copy()

    def health(self):
        if self.source == "main":
            return self._health_from_main()
        now = time.time()
        last_age_ms = (now - self.latest_ts) * 1000.0 if self.latest_ts else None
        return {
            "id": self.camera_id,
            "index": self.index,
            "enabled": self.enabled,
            "opened": bool(self.opened),
            "fps": round(float(self.capture_fps), 2),
            "error": self.latest_error,
            "last_frame_age_ms": round(last_age_ms, 1) if last_age_ms is not None else None,
            "capture_seq": int(self.capture_seq),
            "source": self.source,
            "source_type": self.source,
            "uri": _redact_uri(self.uri) if self.uri else "",
            "width": self.camera_cfg.get("_probe", {}).get("width", 0.0),
            "height": self.camera_cfg.get("_probe", {}).get("height", 0.0),
            "first_frame_ok": bool(self.camera_cfg.get("_first_frame_ok", False)),
            "read_fail_count": int(self.read_fail_count),
            "consecutive_read_failures": int(self.consecutive_read_failures),
            "reconnect_count": int(self.reconnect_count),
            "stale_reconnect_count": int(self.stale_reconnect_count),
            "last_reconnect_reason": self.last_reconnect_reason,
        }

    def _main_worker(self):
        pose_model = self.app_cfg.get("_pose_model")
        if pose_model is None:
            return None
        return ensure_camera_worker(pose_model, self.app_cfg)

    def _snapshot_from_main(self):
        worker = self._main_worker()
        if worker is None:
            self.opened = False
            self.latest_error = "main_camera_unavailable"
            return {
                "frame": None,
                "seq": self.capture_seq,
                "ts": self.latest_ts,
                "error": self.latest_error,
                "opened": False,
            }
        frame, error, seq, frame_ts = worker.get_frame_with_seq(draw_overlay=False, timeout=0.2)
        health = worker.health() if hasattr(worker, "health") else {}
        now = time.time()
        self.opened = bool(health.get("opened", frame is not None))
        if frame is None:
            self.latest_error = error or "main_camera_no_frame"
            return {
                "frame": None,
                "seq": int(seq or 0),
                "ts": self.latest_ts,
                "error": self.latest_error,
                "opened": self.opened,
            }
        with self.lock:
            self.latest_frame = frame.copy()
            self.latest_ts = frame_ts or now
            self.latest_error = error or ""
            self.capture_seq = int(seq or self.capture_seq + 1)
            self.capture_fps = float(health.get("fps", self.capture_fps) or 0.0)
        return {
            "frame": frame,
            "seq": int(seq or self.capture_seq),
            "ts": frame_ts or now,
            "error": error or "",
            "opened": self.opened,
        }

    def _health_from_main(self):
        worker = self._main_worker()
        health = worker.health() if worker is not None and hasattr(worker, "health") else {}
        snapshot = None
        if worker is not None:
            with self.lock:
                snapshot = (self.latest_ts, self.latest_error, self.capture_seq, self.capture_fps)
        latest_ts, latest_error, capture_seq, capture_fps = snapshot or (self.latest_ts, self.latest_error, self.capture_seq, self.capture_fps)
        now = time.time()
        last_age_ms = (now - latest_ts) * 1000.0 if latest_ts else health.get("last_frame_age_ms")
        opened = bool(health.get("opened", False))
        self.opened = opened
        if health.get("error"):
            latest_error = health.get("error")
        return {
            "id": self.camera_id,
            "index": self.index,
            "enabled": self.enabled,
            "opened": opened,
            "fps": round(float(health.get("fps", capture_fps) or 0.0), 2),
            "error": latest_error or "",
            "last_frame_age_ms": round(last_age_ms, 1) if last_age_ms is not None else None,
            "capture_seq": int(health.get("capture_seq", capture_seq) or 0),
            "source": self.source,
            "source_type": self.source,
            "uri": _redact_uri(self.uri) if self.uri else "",
        }

    def _capture_loop(self):
        try:
            self.cap = self._open_capture()
            if not self.cap.isOpened():
                raise RuntimeError("camera open failed: %s" % self._capture_label())
            self.opened = True
            self.latest_error = ""
            print(
                "[video_source] safety id=%s raw=%s resolved=%s type=%s opened=%s width=%.1f height=%.1f fps=%.3f"
                % (
                    self.camera_id,
                    self._source_description().get("raw"),
                    self._source_description().get("value"),
                    self.source,
                    self.opened,
                    self.camera_cfg.get("_probe", {}).get("width", 0.0),
                    self.camera_cfg.get("_probe", {}).get("height", 0.0),
                    self.camera_cfg.get("_probe", {}).get("fps", 0.0),
                ),
                flush=True,
            )
            first_frame_checked = False
            while self.running:
                if self.cap is None:
                    self._reopen_capture("cap_missing")
                    time.sleep(0.05)
                    continue
                ok, frame = self.cap.read()
                now = time.time()
                if not ok or frame is None:
                    if not first_frame_checked:
                        self.camera_cfg["_first_frame_ok"] = False
                        first_frame_checked = True
                        print("[video_source] safety id=%s first_frame_ok=False" % self.camera_id, flush=True)
                    if self.source == "local_video":
                        try:
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except Exception:
                            pass
                        time.sleep(0.005)
                        continue
                    self.read_fail_count += 1
                    self.consecutive_read_failures += 1
                    self.latest_error = "camera_read_failed"
                    threshold = int(self.app_cfg.get("safety_read_fail_reconnect_threshold", 30) or 30)
                    stale_after = float(self.app_cfg.get("safety_stale_reconnect_seconds", 1.0) or 1.0)
                    stale = bool(self.latest_ts and now - self.latest_ts > stale_after)
                    if self._is_network_source() and self.consecutive_read_failures >= threshold:
                        self._reopen_capture("read_fail")
                    elif self._is_network_source() and stale:
                        self._reopen_capture("stale")
                    time.sleep(0.02)
                    continue
                if not first_frame_checked or not self.camera_cfg.get("_first_frame_ok", False):
                    self.camera_cfg["_first_frame_ok"] = True
                    first_frame_checked = True
                    print(
                        "[video_source] safety id=%s first_frame_ok=True shape=%s"
                        % (self.camera_id, getattr(frame, "shape", None)),
                        flush=True,
                    )
                if self._last_capture_ts:
                    instant_fps = 1.0 / max(now - self._last_capture_ts, 1e-6)
                    probe_fps = float((self.camera_cfg.get("_probe") or {}).get("fps", 0.0) or 0.0)
                    if probe_fps > 0:
                        instant_fps = min(instant_fps, probe_fps * 2.0)
                    self.capture_fps = instant_fps if not self.capture_fps else (0.85 * self.capture_fps + 0.15 * instant_fps)
                self._last_capture_ts = now
                self.consecutive_read_failures = 0
                with self.lock:
                    self.latest_frame = frame
                    self.latest_ts = now
                    self.latest_error = ""
                    self.capture_seq += 1
                self.frame_ready.set()
        except Exception as exc:
            self.opened = False
            self.latest_error = "%s:%s" % (exc.__class__.__name__, exc)
            self.frame_ready.set()
            while self.running:
                time.sleep(1.0)
        finally:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            self.opened = False

    def _is_network_source(self):
        return self.source in ("rtsp", "ip_camera", "network_stream")

    def _capture_label(self):
        return self._source_description().get("value") or ("index=%d" % self.index)

    def _open_capture(self):
        if self.source_info is None:
            self.source_info = resolve_video_source(self.camera_cfg.get("index", 0))
        if self.source_info.get("error"):
            print("[video_source] safety warning: %s" % self.source_info.get("error"), flush=True)
        cap = open_video_capture(
            self.source_info,
            width=self.camera_cfg.get("width", self.camera_cfg.get("camera_width", 640)),
            height=self.camera_cfg.get("height", self.camera_cfg.get("camera_height", 480)),
            fps=self.camera_cfg.get("fps", self.camera_cfg.get("camera_fps", 10)),
            fourcc=self.camera_cfg.get("fourcc", self.camera_cfg.get("camera_fourcc", "MJPG")),
        )
        self.camera_cfg["_probe"] = probe_video_capture(cap)
        return cap

    def _source_description(self):
        if self.source_info is None:
            return {"raw": "main", "value": "main", "type": "main"}
        return describe_video_source(self.source_info)

    def _reopen_capture(self, reason="read_fail"):
        self.last_reconnect_reason = reason
        self.reconnect_count += 1
        if reason == "stale":
            self.stale_reconnect_count += 1
        self.opened = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        time.sleep(0.2)
        try:
            self.cap = self._open_capture()
            self.opened = bool(self.cap is not None and self.cap.isOpened())
            self.consecutive_read_failures = 0 if self.opened else self.consecutive_read_failures
            self.latest_error = "" if self.opened else "camera_reopen_failed"
        except Exception as exc:
            self.opened = False
            self.latest_error = "camera_reopen_failed:%s:%s" % (exc.__class__.__name__, exc)


class SafetyService:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.model = None
        self.model_error = "not_loaded"
        self.workers = [
            SafetyCameraWorker(self._with_camera_defaults(item), cfg)
            for item in cfg.get("safety_cameras", [])
            if item.get("enabled", True)
        ]
        self.status_by_id = {}
        self.last_processed_seq = {}
        self.detection_seq_by_id = {}
        for worker in self.workers:
            self.status_by_id[worker.camera_id] = self._empty_camera_status(
                worker,
                "not_started",
            )
        self._load_cfg_fences()

    def _with_camera_defaults(self, item):
        camera_cfg = dict(item)
        defaults = {
            "fourcc": self.cfg.get("safety_camera_fourcc", "MJPG"),
            "width": self.cfg.get("safety_camera_width", 640),
            "height": self.cfg.get("safety_camera_height", 480),
            "fps": self.cfg.get("safety_camera_fps", 10),
        }
        for key, value in defaults.items():
            camera_cfg.setdefault(key, value)
        return camera_cfg

    def start(self):
        if self.running:
            return
        self.running = True
        for worker in self.workers:
            worker.start()
        self.thread = threading.Thread(
            target=self._scheduler_loop,
            name="SafetyScheduler",
            daemon=True,
        )
        self.thread.start()

    def stop(self):
        self.running = False
        for worker in self.workers:
            worker.stop()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def aggregate_status(self):
        self.start()
        with self.lock:
            status_by_id = {
                str(camera_id): dict(value)
                for camera_id, value in self.status_by_id.items()
            }
        cameras = []
        for worker in self.workers:
            camera = status_by_id.pop(worker.camera_id, None)
            if camera is None:
                camera = self._empty_camera_status(worker, "not_started")
            cameras.append(camera)
        cameras.extend(status_by_id.values())
        now = time.time()
        health_by_id = {worker.camera_id: worker.health() for worker in self.workers}
        violation = False
        trigger_ids = []
        all_safety_people = 0
        violator_count = 0
        fence_ids = []
        fence_names = []
        for camera in cameras:
            health = health_by_id.get(camera.get("id"), {})
            if health:
                camera.update({
                    "opened": health.get("opened", False),
                    "fps": health.get("fps", 0.0),
                    "last_frame_age_ms": health.get("last_frame_age_ms"),
                    "source": health.get("source", camera.get("source", "usb")),
                    "source_type": health.get("source_type", camera.get("source_type", camera.get("source", "usb"))),
                    "uri": health.get("uri", camera.get("uri", "")),
                    "width": health.get("width", camera.get("width", 0.0)),
                    "height": health.get("height", camera.get("height", 0.0)),
                    "first_frame_ok": health.get("first_frame_ok", camera.get("first_frame_ok", False)),
                })
            all_safety_people += int(camera.get("people_count", 0) or 0)
            violator_count += int(camera.get("violator_count", 0) or 0)
            camera_fences = {
                str(item.get("id")): str(item.get("name") or item.get("id"))
                for item in (camera.get("fences") or [])
                if item.get("id")
            }
            for detection in camera.get("detections", []) or []:
                for fence_id in detection.get("fence_ids") or []:
                    fence_id = str(fence_id or "").strip()
                    if not fence_id:
                        continue
                    if fence_id not in fence_ids:
                        fence_ids.append(fence_id)
                    fence_name = camera_fences.get(fence_id)
                    if fence_name and fence_name not in fence_names:
                        fence_names.append(fence_name)
            stale = self._is_stale(camera, now)
            if camera.get("violation"):
                violation = True
                trigger_ids.append(camera.get("id"))
        safety_1 = next((camera for camera in cameras if str(camera.get("id")) == "safety_1"), None)
        people_count, people_count_valid, people_count_status = safety_1_people_status(
            safety_1,
            now,
            float(self.cfg.get("safety_stale_after_seconds", 3.0) or 3.0),
        )
        danger_active = bool(violation)
        warning_active = bool(
            people_count_valid
            and people_count >= int(self.cfg.get("safety_people_warning_threshold", 6))
        )
        levels = build_safety_levels(danger_active, warning_active)
        return {
            "levels": levels,
            "people_count": int(people_count),
            "people_count_valid": bool(people_count_valid),
            "people_count_status": people_count_status,
            "all_safety_people": int(all_safety_people),
            "violation": bool(violation),
            "fence_violation": bool(violation),
            "violator_count": int(violator_count),
            "fence_ids": fence_ids,
            "fence_names": fence_names,
            "camera_count": len(self.workers),
            "trigger_camera_ids": [item for item in trigger_ids if item],
            "cameras": cameras,
            "fences": {
                str(camera.get("id")): camera.get("fences", [])
                for camera in cameras
                if camera.get("id")
            },
            "updated_at": now,
            "model": {
                "path": str(self.cfg.get("safety_model_path", DEFAULT_MODEL_PATH)),
                "loaded": self.model is not None,
                "error": self.model_error,
            },
        }

    def camera_status(self, camera_id):
        self.start()
        camera_id = str(camera_id)
        with self.lock:
            status = self.status_by_id.get(camera_id)
        return dict(status) if status else None

    def get_camera_zone(self, camera_id):
        worker = self._worker_by_id(camera_id)
        if worker is None:
            return None
        return _zone_to_dict(worker.camera_cfg.get("zone"))

    def set_camera_zone(self, camera_id, zone):
        worker = self._worker_by_id(camera_id)
        if worker is None:
            return None
        normalized = _normalize_zone_payload(zone, worker)
        worker.camera_cfg["zone"] = normalized
        with self.lock:
            status = dict(self.status_by_id.get(worker.camera_id) or {})
            if status:
                status["zone"] = normalized
                status["updated_at"] = time.time()
                self.status_by_id[worker.camera_id] = status
        return normalized

    def get_camera_fences(self, camera_id):
        worker = self._worker_by_id(camera_id)
        if worker is None:
            return None
        return _normalize_fences_payload(worker.camera_cfg.get("fences") or [])

    def set_camera_fences(self, camera_id, fences):
        worker = self._worker_by_id(camera_id)
        if worker is None:
            return None
        normalized = _normalize_fences_payload(fences)
        save_camera_fences(worker.camera_id, normalized)
        worker.camera_cfg["fences"] = normalized
        self._sync_latest_fence_state(worker.camera_id, normalized)
        with self.lock:
            status = dict(self.status_by_id.get(worker.camera_id) or {})
            if status:
                status["fences"] = normalized
                self.status_by_id[worker.camera_id] = status
        return normalized

    def health(self):
        self.start()
        return {
            "running": bool(self.running),
            "model_loaded": self.model is not None,
            "model_error": self.model_error,
            "cameras": [worker.health() for worker in self.workers],
            "aggregate": self.aggregate_status(),
        }

    def get_stream_frame(self, camera_id, overlay_enabled=None):
        self.start()
        worker = self._worker_by_id(camera_id)
        if worker is None:
            return build_status_frame("Safety camera unavailable", ["unknown camera: %s" % camera_id]), 0, time.time()
        snapshot = worker.snapshot()
        frame = snapshot.get("frame")
        seq = snapshot.get("seq", 0)
        ts = snapshot.get("ts", 0.0)
        error = snapshot.get("error", "")
        if frame is None:
            frame = build_status_frame(
                "Waiting for safety camera",
                [error or "No frame available", "camera_id: %s" % camera_id],
            )
            return frame, seq, ts or time.time()
        if overlay_enabled is None:
            overlay_enabled = bool(self.cfg.get("safety_stream_overlay_enabled", False))
        with self.lock:
            status = dict(self.status_by_id.get(str(camera_id)) or {})
        if overlay_enabled and status:
            try:
                frame = draw_overlay(
                    frame,
                    _normalize_overlay_detections(status.get("detections") or []),
                    _normalize_overlay_zone(status.get("zone"), frame.shape),
                    status,
                )
                self.cfg["_safety_overlay_error"] = ""
            except Exception as exc:
                self.cfg["_safety_overlay_error"] = "%s:%s" % (exc.__class__.__name__, exc)
                cv2.putText(
                    frame,
                    "overlay error: %s" % exc.__class__.__name__,
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
        else:
            self.cfg["_safety_overlay_error"] = ""
        return frame, seq, ts or time.time()

    def _scheduler_loop(self):
        self._load_model()
        last_run_at = {worker.camera_id: 0.0 for worker in self.workers}
        while self.running:
            ran = False
            for worker in self.workers:
                target_fps = float(worker.camera_cfg.get("target_fps", self.cfg.get("safety_target_fps", 1.0)) or 1.0)
                min_interval = 1.0 / max(target_fps, 0.1)
                now = time.time()
                if now - last_run_at.get(worker.camera_id, 0.0) < min_interval:
                    continue
                last_run_at[worker.camera_id] = now
                self._process_worker(worker)
                ran = True
            if not ran:
                time.sleep(0.02)

    def _process_worker(self, worker):
        snapshot = worker.snapshot()
        frame = snapshot.get("frame")
        seq = snapshot.get("seq", 0)
        if frame is None:
            self._store_status(worker, self._empty_camera_status(worker, snapshot.get("error") or "no_frame"))
            return
        if self.last_processed_seq.get(worker.camera_id) == seq:
            return
        self.last_processed_seq[worker.camera_id] = seq
        if self.model is None:
            self._store_status(worker, self._empty_camera_status(worker, self.model_error or "model_unavailable"))
            return

        started = time.time()
        detections = detect_people(
            self.model,
            frame,
            conf_thres=float(self.cfg.get("safety_conf_thres", 0.35)),
            iou_thres=float(self.cfg.get("safety_iou_thres", 0.45)),
            cfg=self.cfg,
            task_name="safety_yolo:%s" % worker.camera_id,
            drop_if_busy=True,
        )
        if detections is None:
            status = self._status_after_drop(worker)
            self._store_status(worker, status)
            return

        fences = _normalize_fences_payload(worker.camera_cfg.get("fences") or [])
        zone = resolve_zone(worker.camera_cfg.get("zone"), frame.shape) if worker.camera_cfg.get("zone") else None
        if fences:
            _mark_polygon_fences(detections, fences, frame.shape)
        elif zone is not None:
            mark_zone(detections, zone)
        else:
            for det in detections:
                det.in_zone = False
        zone_dict = _zone_to_dict(zone)
        status = _build_safety_status(detections, zone_dict, fences, seq)
        detection_seq = int(self.detection_seq_by_id.get(worker.camera_id, 0)) + 1
        self.detection_seq_by_id[worker.camera_id] = detection_seq
        detection_updated_at = time.time()
        level = "danger" if status.get("violation") else self._crowd_level(status)
        status.update({
            "id": worker.camera_id,
            "index": worker.index,
            "source": worker.source,
            "source_type": worker.source,
            "uri": _redact_uri(worker.uri) if worker.uri else "",
            "width": worker.camera_cfg.get("_probe", {}).get("width", 0.0),
            "height": worker.camera_cfg.get("_probe", {}).get("height", 0.0),
            "first_frame_ok": bool(worker.camera_cfg.get("_first_frame_ok", False)),
            "opened": snapshot.get("opened", False),
            "level": level,
            "zone": zone_dict,
            "fences": fences,
            "updated_at": detection_updated_at,
            "detection_seq": detection_seq,
            "detection_updated_at": detection_updated_at,
            "error": "",
            "error_kind": "",
            "degraded": False,
            "dropped": False,
        })
        self._store_status(worker, status)

    def _load_model(self):
        model_path = Path(self.cfg.get("safety_model_path") or DEFAULT_MODEL_PATH)
        if InferSession is None:
            self.model_error = "ais_bench_unavailable:%s" % AIS_BENCH_IMPORT_ERROR
            return
        if not model_path.exists():
            self.model_error = "model_missing:%s" % model_path
            return
        try:
            self.model = InferSession(int(self.cfg.get("device_id", 0)), str(model_path))
            self.model_error = ""
        except Exception as exc:  # pragma: no cover - hardware/runtime dependent
            self.model = None
            self.model_error = "%s:%s" % (exc.__class__.__name__, exc)

    def _crowd_level(self, status):
        threshold = int(self.cfg.get("safety_people_warning_threshold", 6))
        return "warning" if int(status.get("people_count", 0) or 0) >= threshold else "normal"

    def _is_stale(self, camera, now):
        stale_after = float(camera.get("stale_after_seconds", self.cfg.get("safety_stale_after_seconds", 3.0)))
        updated_at = float(camera.get("updated_at", 0.0) or 0.0)
        return not updated_at or (now - updated_at) > stale_after

    def _worker_by_id(self, camera_id):
        camera_id = str(camera_id)
        for worker in self.workers:
            if worker.camera_id == camera_id:
                return worker
        return None

    def _empty_camera_status(self, worker, error):
        now = time.time()
        error_kind = _classify_safety_error(error)
        return {
            "id": worker.camera_id,
            "index": worker.index,
            "source": worker.source,
            "source_type": worker.source,
            "uri": _redact_uri(worker.uri) if worker.uri else "",
            "width": worker.camera_cfg.get("_probe", {}).get("width", 0.0),
            "height": worker.camera_cfg.get("_probe", {}).get("height", 0.0),
            "first_frame_ok": bool(worker.camera_cfg.get("_first_frame_ok", False)),
            "opened": bool(worker.opened),
            "fps": round(float(worker.capture_fps), 2),
            "people_count": 0,
            "violation": False,
            "violator_count": 0,
            "zone": _zone_to_dict(worker.camera_cfg.get("zone")),
            "fences": _normalize_fences_payload(worker.camera_cfg.get("fences") or []),
            "detections": [],
            "level": "warning" if error and error != "not_started" else "normal",
            "frame_id": int(worker.capture_seq),
            "error": error or "",
            "error_kind": error_kind,
            "degraded": error_kind == "performance",
            "detection_seq": int(self.detection_seq_by_id.get(worker.camera_id, 0)),
            "detection_updated_at": 0.0,
            "updated_at": now,
            "stale_after_seconds": float(worker.camera_cfg.get("stale_after_seconds", self.cfg.get("safety_stale_after_seconds", 3.0))),
            "dropped": False,
        }

    def _store_status(self, worker, status):
        with self.lock:
            self.status_by_id[worker.camera_id] = status

    def _status_after_drop(self, worker):
        now = time.time()
        with self.lock:
            previous = dict(self.status_by_id.get(worker.camera_id) or {})
        if previous and not self._is_stale(previous, now):
            previous["error"] = "npu_busy_drop"
            previous["error_kind"] = "performance"
            previous["degraded"] = True
            previous["dropped"] = True
            return previous
        status = self._empty_camera_status(worker, "npu_busy_drop")
        status["dropped"] = True
        return status

    def _load_cfg_fences(self):
        fence_state = self.cfg.get("latest_fence_state") or {}
        try:
            stored = load_all_fences()
            if stored:
                fence_state = {camera_id: {"camera_id": camera_id, "fences": entry.get("fences") or []} for camera_id, entry in stored.items()}
                self.cfg["latest_fence_state"] = fence_state
        except (OSError, ValueError):
            self.cfg["_fence_load_error"] = "fence_file_invalid"
        if not isinstance(fence_state, dict):
            return
        for worker in self.workers:
            entry = fence_state.get(worker.camera_id)
            fences = None
            if isinstance(entry, dict):
                fences = entry.get("fences")
                if fences is None and entry.get("points") is not None:
                    fences = [{
                        "id": entry.get("id") or "danger_zone_1",
                        "name": entry.get("name") or "禁入区 A",
                        "type": "polygon",
                        "enabled": True,
                        "points": entry.get("points") or [],
                    }]
            if fences is not None:
                try:
                    worker.camera_cfg["fences"] = _normalize_fences_payload(fences)
                except ValueError:
                    pass

    def _sync_latest_fence_state(self, camera_id, fences):
        state = dict(self.cfg.get("latest_fence_state") or {})
        state[str(camera_id)] = {
            "camera_id": str(camera_id),
            "fences": _normalize_fences_payload(fences),
            "updated_at": time.time(),
        }
        self.cfg["latest_fence_state"] = state


def get_safety_service(cfg):
    service = cfg.get("_safety_service")
    if service is None:
        service = SafetyService(cfg)
        cfg["_safety_service"] = service
    return service


def ensure_safety_service(cfg):
    if not cfg.get("safety_enabled", True):
        return None
    service = get_safety_service(cfg)
    service.start()
    return service


def build_safety_response(cfg):
    service = ensure_safety_service(cfg)
    if service is None:
        response = {
            "levels": ["normal"],
            "violation": False,
            "fence_violation": False,
            "people_count": 0,
            "people_count_valid": False,
            "people_count_status": "missing",
            "all_safety_people": 0,
            "violator_count": 0,
            "fence_ids": [],
            "fence_names": [],
            "camera_count": 0,
            "trigger_camera_ids": [],
            "cameras": [],
            "updated_at": time.time(),
            "disabled": True,
        }
        response["safety"] = _safety_summary_alias(response)
        return response
    response = service.aggregate_status()
    response["safety"] = _safety_summary_alias(response)
    cfg["latest_safety_result"] = response
    try:
        ensure_result_cache(cfg).update_safety(response)
    except Exception:
        pass
    return response


def build_safety_camera_response(cfg, camera_id):
    service = ensure_safety_service(cfg)
    if service is None:
        return None
    return service.camera_status(camera_id)


def get_safety_camera_zone(cfg, camera_id):
    service = ensure_safety_service(cfg)
    if service is None:
        return None
    return service.get_camera_zone(camera_id)


def set_safety_camera_zone(cfg, camera_id, zone):
    service = ensure_safety_service(cfg)
    if service is None:
        return None
    return service.set_camera_zone(camera_id, zone)


def get_safety_camera_fences(cfg, camera_id):
    service = ensure_safety_service(cfg)
    if service is None:
        return None
    return service.get_camera_fences(camera_id)


def set_safety_camera_fences(cfg, camera_id, fences):
    service = ensure_safety_service(cfg)
    if service is None:
        return None
    return service.set_camera_fences(camera_id, fences)


def make_safety_stream(cfg, camera_id, overlay_enabled=None):
    service = ensure_safety_service(cfg)
    if service is None:
        yield from _status_stream("Safety disabled", ["safety_enabled=false"])
        return
    max_fps = float(cfg.get("safety_stream_max_fps", cfg.get("stream_max_fps", 8)))
    min_interval = 1.0 / max_fps if max_fps > 0 else 0.0
    jpeg_quality = int(cfg.get("stream_jpeg_quality", 75))
    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(1, min(100, jpeg_quality))]
    last_yield_at = 0.0
    while True:
        if min_interval > 0:
            elapsed = time.time() - last_yield_at
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
        frame, seq, capture_ts = service.get_stream_frame(camera_id, overlay_enabled=overlay_enabled)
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
            last_yield_at = time.time()


def _status_stream(title, lines):
    while True:
        frame = build_status_frame(title, lines)
        ok, buffer = cv2.imencode(".jpg", frame)
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        time.sleep(1.0)


def _safety_summary_alias(response):
    return {
        "levels": list(response.get("levels") or ["normal"]),
        "people_count": int(response.get("people_count", 0) or 0),
        "people_count_valid": bool(response.get("people_count_valid", False)),
        "people_count_status": str(response.get("people_count_status") or "missing"),
        "all_safety_people": int(response.get("all_safety_people", 0) or 0),
        "fence_violation": bool(response.get("fence_violation", response.get("violation", False))),
        "violator_count": int(response.get("violator_count", 0) or 0),
        "fence_ids": list(response.get("fence_ids") or []),
        "fence_names": list(response.get("fence_names") or []),
        "cameras": list(response.get("cameras") or []),
    }


def _normalize_overlay_detections(items):
    detections = []
    for item in items or []:
        if isinstance(item, Detection):
            detections.append(item)
            continue
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox") or item.get("box")
        if not bbox or len(bbox) != 4:
            continue
        try:
            bbox = tuple(float(value) for value in bbox)
            score = float(item.get("score", item.get("confidence", 0.0)) or 0.0)
            class_id = int(item.get("class_id", 0) or 0)
            foot = item.get("foot")
            if not foot or len(foot) != 2:
                foot = ((bbox[0] + bbox[2]) / 2.0, bbox[3])
            foot = (float(foot[0]), float(foot[1]))
            in_fence = bool(item.get("in_fence", False))
            detections.append(
                Detection(
                    bbox=bbox,
                    score=score,
                    class_id=class_id,
                    foot=foot,
                    in_zone=bool(item.get("in_zone", False) or in_fence),
                )
            )
        except Exception:
            continue
    return detections


def _normalize_overlay_zone(zone, frame_shape):
    if isinstance(zone, dict):
        try:
            return (
                int(zone.get("x1", 0)),
                int(zone.get("y1", 0)),
                int(zone.get("x2", 0)),
                int(zone.get("y2", 0)),
            )
        except Exception:
            pass
    if isinstance(zone, (list, tuple)) and len(zone) == 4:
        try:
            return tuple(int(value) for value in zone)
        except Exception:
            pass
    return resolve_zone(None, frame_shape)


def _zone_to_dict(zone):
    if zone is None:
        return None
    if isinstance(zone, dict):
        try:
            return {
                "x1": int(zone.get("x1", 0)),
                "y1": int(zone.get("y1", 0)),
                "x2": int(zone.get("x2", 0)),
                "y2": int(zone.get("y2", 0)),
            }
        except Exception:
            return None
    if isinstance(zone, (list, tuple)) and len(zone) == 4:
        try:
            return {
                "x1": int(zone[0]),
                "y1": int(zone[1]),
                "x2": int(zone[2]),
                "y2": int(zone[3]),
            }
        except Exception:
            return None
    return None


def _normalize_zone_payload(zone, worker):
    zone = _zone_to_dict(zone)
    if zone is None:
        raise ValueError("zone must be {x1,y1,x2,y2}")
    probe = worker.camera_cfg.get("_probe") or {}
    width = int(float(probe.get("width") or worker.camera_cfg.get("width") or 0))
    height = int(float(probe.get("height") or worker.camera_cfg.get("height") or 0))
    max_x = max(0, width - 1) if width else 100000
    max_y = max(0, height - 1) if height else 100000
    x1 = max(0, min(max_x, int(zone["x1"])))
    y1 = max(0, min(max_y, int(zone["y1"])))
    x2 = max(0, min(max_x, int(zone["x2"])))
    y2 = max(0, min(max_y, int(zone["y2"])))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def _normalize_fences_payload(fences):
    if fences is None:
        return []
    if isinstance(fences, dict):
        fences = [fences]
    if not isinstance(fences, list):
        raise ValueError("fences must be a list")
    normalized = []
    for index, fence in enumerate(fences):
        if not isinstance(fence, dict):
            raise ValueError("each fence must be an object")
        points = _normalize_points(fence.get("points") or [])
        if len(points) < 3:
            raise ValueError("polygon fence requires at least 3 points")
        normalized.append({
            "id": str(fence.get("id") or "danger_zone_%d" % (index + 1)),
            "name": str(fence.get("name") or "禁入区 %d" % (index + 1)),
            "type": "polygon",
            "enabled": bool(fence.get("enabled", True)),
            "points": points,
        })
    return normalized


def _normalize_points(points):
    if not isinstance(points, list):
        raise ValueError("points must be a list")
    normalized = []
    for point in points:
        if isinstance(point, dict):
            x = point.get("x")
            y = point.get("y")
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            x, y = point[0], point[1]
        else:
            raise ValueError("points must be {x,y} or [x,y]")
        x = float(x)
        y = float(y)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("fence points must be normalized 0..1")
        normalized.append({"x": round(x, 6), "y": round(y, 6)})
    return normalized


def _mark_polygon_fences(detections, fences, frame_shape):
    height, width = frame_shape[:2]
    for det in detections:
        fence_ids = []
        for fence in fences:
            if not fence.get("enabled", True):
                continue
            polygon = [
                (float(point["x"]) * width, float(point["y"]) * height)
                for point in fence.get("points", [])
            ]
            if _point_in_polygon(det.foot, polygon):
                fence_ids.append(str(fence.get("id") or ""))
        det.in_zone = bool(fence_ids)
        setattr(det, "fence_ids", [item for item in fence_ids if item])


def _point_in_polygon(point, polygon):
    if not polygon or len(polygon) < 3:
        return False
    x, y = float(point[0]), float(point[1])
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < ((xj - xi) * (y - yi)) / ((yj - yi) or 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _build_safety_status(detections, zone, fences, frame_id):
    detection_dicts = []
    violator_count = 0
    for det in detections:
        item = det.to_dict()
        fence_ids = list(getattr(det, "fence_ids", []) or [])
        in_fence = bool(fence_ids or item.get("in_zone", False))
        if in_fence:
            violator_count += 1
        item["in_fence"] = in_fence
        item["fence_ids"] = fence_ids
        detection_dicts.append(item)
    return {
        "people_count": int(len(detections)),
        "violation": bool(violator_count),
        "violator_count": int(violator_count),
        "zone": zone,
        "fences": _normalize_fences_payload(fences or []),
        "detections": detection_dicts,
        "fps": 0.0,
        "frame_id": int(frame_id),
        "error": "",
    }
