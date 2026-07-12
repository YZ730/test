from pathlib import Path

from flask import Response, jsonify, request, send_from_directory

from api.response_builder import build_action_response, build_health_response
from camera import make_camera_stream, ensure_camera_worker
from core.result_cache import ensure_result_cache
from recognizers.expression.expression_mapping import map_expression_to_action
from recognizers.fusion.interaction_fusion import force_interaction
from safety import (
    build_safety_camera_response,
    build_safety_response,
    ensure_safety_service,
    get_safety_camera_fences,
    get_safety_camera_zone,
    make_safety_stream,
    set_safety_camera_fences,
    set_safety_camera_zone,
)


FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend_pc"


def register_routes(app, model, cfg):
    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    @app.route("/")
    def index():
        return (
            "<!doctype html>"
            "<html><head><meta charset='utf-8'><title>310B Recognition</title>"
            "<style>"
            "html,body{margin:0;height:100%;background:#000;}"
            ".stream{position:fixed;inset:0;width:100%;height:100%;"
            "object-fit:contain;background:#000;}"
            ".info{position:fixed;right:16px;bottom:16px;z-index:5;"
            "padding:10px 14px;border-radius:8px;"
            "background:rgba(15,32,51,0.78);color:#eee;"
            "font:13px/1.5 'Microsoft YaHei',sans-serif;"
            "box-shadow:0 8px 24px rgba(0,0,0,0.45);"
            "max-width:320px;}"
            ".info b{color:#ffd05a;}"
            ".info a{color:#9ad7ff;text-decoration:none;}"
            ".info a:hover{text-decoration:underline;}"
            "</style></head>"
            "<body>"
            "<img class='stream' src='/video_feed' alt='310B video stream'>"
            "<div class='info'>"
            "<b>310B Bear IP Recognition Stream</b><br>"
            "Debug stream: <a href='/video_feed'>/video_feed</a><br>"
            "Clean AR stream: <a href='/ar_video_feed'>/ar_video_feed</a><br>"
            "AR page: <a href='/ar.html'>/ar.html</a>"
            "</div>"
            "</body></html>"
        )

    @app.route("/video_feed")
    def video_feed():
        return Response(
            make_camera_stream(model, cfg, draw_overlay=True),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/ar_video_feed")
    def ar_video_feed():
        return Response(
            make_camera_stream(model, cfg, draw_overlay=False),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/ar.html")
    def ar_page():
        return send_from_directory(FRONTEND_DIR, "ar.html")

    @app.route("/style.css")
    def frontend_style():
        return send_from_directory(FRONTEND_DIR, "style.css")

    @app.route("/main.js")
    def frontend_main_js():
        return send_from_directory(FRONTEND_DIR, "main.js")

    @app.route("/js/<path:filename>")
    def frontend_js(filename):
        return send_from_directory(FRONTEND_DIR / "js", filename)

    @app.route("/assets/<path:filename>")
    def frontend_assets(filename):
        return send_from_directory(FRONTEND_DIR / "assets", filename)

    @app.route("/health")
    def health():
        ensure_camera_worker(model, cfg)
        ensure_safety_service(cfg)
        payload = build_health_response(cfg)
        ensure_result_cache(cfg).update_health(payload)
        return jsonify(payload)

    @app.route("/api/action")
    def api_action():
        ensure_camera_worker(model, cfg)
        payload = build_action_response(cfg)
        ensure_result_cache(cfg).update_main(payload)
        return jsonify(payload)

    @app.route("/api/safety")
    def api_safety():
        payload = build_safety_response(cfg)
        ensure_result_cache(cfg).update_safety(payload)
        return jsonify(payload)

    @app.route("/api/safety/cameras/<camera_id>")
    def api_safety_camera(camera_id):
        status = build_safety_camera_response(cfg, camera_id)
        if status is None:
            return jsonify({"status": "error", "error": "unknown_camera", "camera_id": camera_id}), 404
        return jsonify(status)

    @app.route("/api/safety/cameras/<camera_id>/zone", methods=["GET", "PUT"])
    def api_safety_camera_zone(camera_id):
        if request.method == "GET":
            zone = get_safety_camera_zone(cfg, camera_id)
            if zone is None:
                return jsonify({"status": "error", "error": "unknown_camera_or_zone_unset", "camera_id": camera_id}), 404
            return jsonify({"status": "ok", "camera_id": camera_id, "zone": zone})

        payload = request.get_json(silent=True) or {}
        zone_payload = payload.get("zone", payload)
        try:
            zone = set_safety_camera_zone(cfg, camera_id, zone_payload)
        except ValueError as exc:
            return jsonify({"status": "error", "error": str(exc), "camera_id": camera_id}), 400
        if zone is None:
            return jsonify({"status": "error", "error": "unknown_camera", "camera_id": camera_id}), 404
        return jsonify({"status": "ok", "camera_id": camera_id, "zone": zone})

    @app.route("/api/safety/cameras/<camera_id>/fences", methods=["GET", "PUT"])
    def api_safety_camera_fences(camera_id):
        if request.method == "GET":
            fences = get_safety_camera_fences(cfg, camera_id)
            if fences is None:
                return jsonify({"status": "error", "error": "unknown_camera", "camera_id": camera_id}), 404
            return jsonify({"status": "ok", "camera_id": camera_id, "fences": fences})

        payload = request.get_json(silent=True) or {}
        fences_payload = payload.get("fences", payload.get("fence", []))
        try:
            fences = set_safety_camera_fences(cfg, camera_id, fences_payload)
        except ValueError as exc:
            return jsonify({"status": "error", "error": str(exc), "camera_id": camera_id}), 400
        if fences is None:
            return jsonify({"status": "error", "error": "unknown_camera", "camera_id": camera_id}), 404
        return jsonify({"status": "ok", "camera_id": camera_id, "fences": fences})

    @app.route("/safety_video_feed/<camera_id>")
    def safety_video_feed(camera_id):
        overlay_enabled = str(request.args.get("overlay", "")).lower() in ("1", "true", "yes", "on")
        return Response(
            make_safety_stream(cfg, camera_id, overlay_enabled=overlay_enabled),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/api/test_wave")
    def api_test_wave():
        return jsonify(force_interaction(cfg, "wave", 0.95))

    @app.route("/api/test_heart")
    def api_test_heart():
        return jsonify(force_interaction(cfg, "heart", 0.95))

    @app.route("/api/test_thumb")
    def api_test_thumb():
        return jsonify(force_interaction(cfg, "thumb", 0.95))

    @app.route("/api/test_expression/<label>")
    def api_test_expression(label):
        action = map_expression_to_action(label)
        return jsonify(force_interaction(cfg, action, 0.90))

    @app.route("/api/test_idle")
    def api_test_idle():
        return jsonify(force_interaction(cfg, "idle", 0.0))

    return app
