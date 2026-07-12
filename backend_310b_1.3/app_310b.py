import argparse
import sys
from pathlib import Path

from flask import Flask

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from ais_bench.infer.interface import InferSession
except Exception as exc:  # pragma: no cover - depends on 310B runtime
    InferSession = None
    AIS_BENCH_IMPORT_ERROR = exc
else:
    AIS_BENCH_IMPORT_ERROR = None

from api.routes import register_routes
from api.ws_routes import register_ws_routes
from config import SERVER_HOST, SERVER_PORT, build_config
from core.result_cache import ensure_result_cache
from npu_gate import get_npu_gate
from recognizers.action.heart_action_detect import HeartActionDetector
from recognizers.expression.expression_recognizer import ExpressionRecognizer


def create_app(cfg=None):
    cfg = cfg or build_config()
    get_npu_gate(cfg)
    pose_model = load_model(cfg.get("pose_model_path"), cfg, "_pose_model_error")
    cfg["_pose_model"] = pose_model
    cfg["_heart_detector"] = HeartActionDetector(
        pose_model_path=cfg.get("pose_model_path"),
        hand_model_path=cfg.get("hand_model_path"),
        device_id=int(cfg.get("device_id", 0)),
        conf_threshold=float(cfg.get("heart_conf_threshold", 0.25)),
        heart_threshold=float(cfg.get("heart_min_score", 0.55)),
        thumb_threshold=float(cfg.get("thumb_min_score", 0.55)),
        iou_threshold=float(cfg.get("heart_iou_threshold", 0.45)),
        heart_class_ids=cfg.get("heart_class_ids", [8, 9]),
        thumb_class_ids=cfg.get("thumb_class_ids", [16]),
        load_pose=False,
    )
    cfg["_hand_model_error"] = cfg["_heart_detector"].hand_model_error
    cfg["_expression_recognizer"] = ExpressionRecognizer(
        cfg.get("expression_model_path"),
        cfg.get("expression_labels_path"),
        cfg=cfg,
    )

    app = Flask(__name__)
    register_routes(app, pose_model, cfg)
    ensure_result_cache(cfg)
    try:
        from flask_sock import Sock
    except Exception as exc:  # pragma: no cover - optional dependency on target
        cfg["_websocket_error"] = "%s:%s" % (exc.__class__.__name__, exc)
    else:
        sock = Sock(app)
        register_ws_routes(sock, {"cfg": cfg, "pose_model": pose_model})
        cfg["_websocket_error"] = ""
    app.config["BEAR_IP_CONFIG"] = cfg
    return app


def load_model(path, cfg, error_key, required=True):
    model_path = Path(path) if path else None
    cfg[error_key + "_detail"] = _model_path_detail(model_path)
    if InferSession is None:
        cfg[error_key] = "ais_bench_unavailable:%s:%s" % (
            AIS_BENCH_IMPORT_ERROR.__class__.__name__,
            AIS_BENCH_IMPORT_ERROR,
        )
        return None
    if model_path is None or not model_path.exists():
        cfg[error_key] = "model_missing:%s" % (model_path or "")
        return None
    if not model_path.is_file():
        cfg[error_key] = "model_path_not_file:%s" % model_path
        return None
    try:
        with model_path.open("rb") as model_file:
            header = model_file.read(16)
        cfg[error_key + "_detail"]["readable"] = True
        cfg[error_key + "_detail"]["header_hex"] = header.hex()
    except Exception as exc:
        cfg[error_key + "_detail"]["readable"] = False
        cfg[error_key + "_detail"]["read_error"] = "%s:%s" % (exc.__class__.__name__, exc)
        cfg[error_key] = "model_unreadable:%s:%s" % (model_path, exc)
        return None
    try:
        cfg[error_key] = ""
        return InferSession(int(cfg.get("device_id", 0)), str(model_path))
    except Exception as exc:  # pragma: no cover - hardware/runtime dependent
        cfg[error_key] = "%s:%s" % (exc.__class__.__name__, exc)
        if required:
            print("Pose model unavailable: %s" % cfg[error_key])
        return None


def _model_path_detail(model_path):
    detail = {
        "path": str(model_path) if model_path else "",
        "exists": False,
        "is_file": False,
        "size": 0,
        "readable": False,
    }
    if model_path is None:
        return detail
    try:
        detail["exists"] = model_path.exists()
        detail["is_file"] = model_path.is_file()
        detail["size"] = model_path.stat().st_size if detail["exists"] else 0
    except Exception as exc:
        detail["stat_error"] = "%s:%s" % (exc.__class__.__name__, exc)
    return detail


def parse_args():
    parser = argparse.ArgumentParser(description="Bear IP 310B recognition backend")
    parser.add_argument("--host", default=SERVER_HOST)
    parser.add_argument("--port", type=int, default=SERVER_PORT)
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument(
        "--interaction-source",
        default=None,
        help="Main interaction video source: 0, /dev/video0, video file, RTSP, or IP Camera URL.",
    )
    parser.add_argument(
        "--safety-source",
        default=None,
        help="Safety video source: 0, /dev/video0, video file, RTSP, or IP Camera URL.",
    )
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--pose-model", default=None)
    parser.add_argument("--hand-model", default=None)
    parser.add_argument("--expression-model", default=None)
    parser.add_argument("--safety-model", default=None)
    parser.add_argument(
        "--safety-camera-indexes",
        default=None,
        help="Comma-separated safety camera indexes, default 1,2,3.",
    )
    parser.add_argument(
        "--safety-camera-rtsp",
        default=None,
        help="RTSP/HTTP URL for safety_1. Example: rtsp://user:pass@192.168.1.20:554/stream1",
    )
    parser.add_argument("--disable-safety", action="store_true")
    parser.add_argument(
        "--safety-share-main-camera",
        action="store_true",
        help="Use the main camera frame as safety_1 input. Opens only one USB camera.",
    )
    parser.add_argument(
        "--heart-stride", type=int, default=None,
        help="Run heart detection every Nth frame (default from config, usually 3). "
             "Use 1 to disable skipping.",
    )
    parser.add_argument(
        "--expression-stride", type=int, default=None,
        help="Run expression recognition every Nth frame (default from config, usually 3). "
             "Use 1 to disable skipping.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {"camera_index": args.camera_index, "device_id": args.device_id}
    if args.interaction_source:
        overrides["interaction_source"] = args.interaction_source
    if args.pose_model:
        overrides["pose_model_path"] = args.pose_model
    if args.hand_model:
        overrides["hand_model_path"] = args.hand_model
    if args.expression_model:
        overrides["expression_model_path"] = args.expression_model
    if args.safety_model:
        overrides["safety_model_path"] = args.safety_model
    if args.safety_camera_indexes:
        indexes = [
            int(item.strip())
            for item in args.safety_camera_indexes.split(",")
            if item.strip()
        ]
        overrides["safety_cameras"] = [
            {
                "id": "safety_%d" % (idx + 1),
                "index": camera_index,
                "enabled": True,
                "zone": None,
                "target_fps": 0.5,
                "stale_after_seconds": 3.0,
            }
            for idx, camera_index in enumerate(indexes)
        ]
    if args.safety_share_main_camera:
        main_index = args.camera_index if args.camera_index is not None else 0
        overrides["safety_share_main_camera"] = True
        overrides["safety_cameras"] = [
            {
                "id": "safety_1",
                "index": main_index,
                "source": "main",
                "enabled": True,
                "zone": None,
                "target_fps": 0.5,
                "stale_after_seconds": 3.0,
            }
        ]
    if args.safety_camera_rtsp:
        overrides["safety_share_main_camera"] = False
        overrides["safety_cameras"] = [
            {
                "id": "safety_1",
                "index": -1,
                "source": "rtsp",
                "uri": args.safety_camera_rtsp,
                "enabled": True,
                "zone": None,
                "target_fps": 0.5,
                "stale_after_seconds": 3.0,
            }
        ]
    if args.safety_source:
        overrides["safety_share_main_camera"] = False
        overrides["safety_source"] = args.safety_source
    if args.disable_safety:
        overrides["safety_enabled"] = False
    if args.heart_stride is not None:
        overrides["heart_stride"] = max(1, args.heart_stride)
    if args.expression_stride is not None:
        overrides["expression_stride"] = max(1, args.expression_stride)
    cfg = build_config(overrides)
    print(
        "[stride] heart=%d expression=%d (set to 1 to disable frame skipping)"
        % (cfg.get("heart_stride", 1), cfg.get("expression_stride", 1)),
        flush=True,
    )
    app = create_app(cfg)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
