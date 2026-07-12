import argparse
import base64
import ipaddress
import json
import mimetypes
import re
import secrets
import socket
import subprocess
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


SESSION_RE = re.compile(r"^[0-9]{8}_[0-9]{6}_[a-z0-9]{8}$")
PHOTO_RE = re.compile(r"^photo_[123]\.jpg$")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
MAX_PHOTO_SESSIONS = 5
WIFI_NAME_KEYWORDS = ("wlan", "wi-fi", "wifi", "wireless lan", "无线")
IPV4_LABEL_KEYWORDS = ("ipv4 address", "ipv4 地址")
GATEWAY_LABEL_KEYWORDS = ("default gateway", "默认网关")
BLOCKED_LAN_IPS = {"192.168.137.1"}
DEFAULT_API_BASE_URL = "http://192.168.137.100:5000"


def detect_lan_ip():
    """Probe the local LAN IP without sending real packets."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        ip = sock.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    finally:
        sock.close()
    return ip


def extract_ipv4(text):
    match = IPV4_RE.search(text or "")
    return match.group(0) if match else ""


def is_usable_public_ip(ip):
    if not ip or ip in BLOCKED_LAN_IPS:
        return False
    try:
        ip_obj = ipaddress.ip_address(ip)
    except ValueError:
        return False
    if ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast:
        return False
    return True


def parse_ipconfig_adapters(output):
    adapters = []
    current = None
    pending_gateway = False

    for raw_line in (output or "").splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue

        # Adapter headers are flush-left and end with ":".
        if raw_line == stripped and stripped.endswith(":") and "windows ip configuration" not in stripped.lower():
            if current:
                adapters.append(current)
            current = {"name": stripped[:-1], "ipv4": "", "gateway": ""}
            pending_gateway = False
            continue

        if current is None:
            continue

        label = stripped.split(":", 1)[0].strip().lower()
        if any(keyword in label for keyword in IPV4_LABEL_KEYWORDS):
            ip = extract_ipv4(stripped)
            if ip:
                current["ipv4"] = ip
            pending_gateway = False
            continue

        if any(keyword in label for keyword in GATEWAY_LABEL_KEYWORDS):
            ip = extract_ipv4(stripped)
            if ip:
                current["gateway"] = ip
                pending_gateway = False
            else:
                pending_gateway = True
            continue

        if pending_gateway:
            ip = extract_ipv4(stripped)
            if ip:
                current["gateway"] = ip
            pending_gateway = False

    if current:
        adapters.append(current)
    return adapters


def adapter_name_has_wifi_keyword(name):
    normalized = str(name or "").lower()
    return any(keyword in normalized for keyword in WIFI_NAME_KEYWORDS)


def read_ipconfig_output():
    for encoding in ("mbcs", "utf-8"):
        try:
            completed = subprocess.run(
                ["ipconfig"],
                check=False,
                capture_output=True,
                text=True,
                encoding=encoding,
                errors="ignore",
            )
        except (OSError, LookupError):
            continue

        stdout = completed.stdout or ""
        if stdout.strip():
            return stdout
    return ""


def detect_wifi_ip_from_ipconfig():
    stdout = read_ipconfig_output()
    if not stdout:
        return ""

    adapters = parse_ipconfig_adapters(stdout)
    for adapter in adapters:
        ip = adapter.get("ipv4", "")
        gateway = adapter.get("gateway", "")
        if adapter_name_has_wifi_keyword(adapter.get("name")) and gateway and is_usable_public_ip(ip):
            return ip
    return ""


def detect_preferred_public_ip():
    wifi_ip = detect_wifi_ip_from_ipconfig()
    if wifi_ip:
        return wifi_ip, "wifi"

    fallback_ip = detect_lan_ip()
    if is_usable_public_ip(fallback_ip):
        return fallback_ip, "udp"
    return "127.0.0.1", "fallback"


def normalize_base_url(value, default=""):
    normalized = str(value or default or "").strip()
    return normalized.rstrip("/")


def extract_host_from_base_url(base_url):
    try:
        parsed = urlparse(base_url)
    except ValueError:
        return ""
    return parsed.hostname or ""


def build_ar_page_url(page_base_url, api_base_url, photos_base_url):
    page_base = normalize_base_url(page_base_url)
    api_base = normalize_base_url(api_base_url, DEFAULT_API_BASE_URL)
    photos_base = normalize_base_url(photos_base_url)
    return f"{page_base}/ar.html?api={api_base}&photos={photos_base}"


class QuietHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, photos_root=None, public_base_url=None, lan_ip=None, port=None, **kwargs):
        self.photos_root = Path(photos_root).resolve()
        self.public_base_url = public_base_url
        self.lan_ip = lan_ip or "127.0.0.1"
        self.bound_port = port
        super().__init__(*args, **kwargs)

    def log_message(self, _format, *_args):
        return

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/photos/session":
            self._create_photo_session()
            return
        match = re.fullmatch(r"/api/photos/([^/]+)", parsed.path)
        if match:
            self._save_photo(match.group(1))
            return
        self.send_error(404, "Not found")

    def do_GET(self):
        parsed = urlparse(self.path)
        match = re.fullmatch(r"/photos/([^/]+)/?", parsed.path)
        if match:
            self._serve_photo_page(match.group(1))
            return
        match = re.fullmatch(r"/photos/([^/]+)/([^/]+)", parsed.path)
        if match:
            self._serve_photo_file(match.group(1), unquote(match.group(2)))
            return
        super().do_GET()

    def _create_photo_session(self):
        session_id = time.strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(4)
        if not SESSION_RE.fullmatch(session_id):
            self._json({"status": "error", "message": "session_id_invalid"}, status=500)
            return

        session_dir = self.photos_root / session_id
        session_dir.mkdir(parents=True, exist_ok=False)
        prune_result = self._prune_photo_sessions()
        removed_sessions = prune_result["removed"]
        skipped_sessions = prune_result["skipped"]
        active_sessions = self._photo_sessions()
        page_url = self._public_url(f"/photos/{session_id}/")
        self._json(
            {
                "status": "ok",
                "phase": "ar",
                "session_id": session_id,
                "photo_page_url": page_url,
                "saved_on": "pc",
                "expected_photos": 3,
                "queue": {
                    "max_sessions": MAX_PHOTO_SESSIONS,
                    "active_sessions": len(active_sessions),
                    "removed_sessions": removed_sessions,
                    "skipped_sessions": skipped_sessions,
                },
            }
        )

    def _save_photo(self, session_id):
        if not SESSION_RE.fullmatch(session_id):
            self._json({"status": "error", "message": "bad_session_id"}, status=400)
            return

        content_length = int(self.headers.get("Content-Length", "0") or "0")
        if content_length <= 0 or content_length > 10 * 1024 * 1024:
            self._json({"status": "error", "message": "bad_content_length"}, status=400)
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except Exception:
            self._json({"status": "error", "message": "bad_json"}, status=400)
            return

        index = int(payload.get("index", 0) or 0)
        image_data = str(payload.get("image", ""))
        if index not in (1, 2, 3):
            self._json({"status": "error", "message": "bad_index"}, status=400)
            return
        if "," in image_data:
            _header, image_data = image_data.split(",", 1)

        try:
            raw = base64.b64decode(image_data, validate=True)
        except Exception:
            self._json({"status": "error", "message": "bad_image"}, status=400)
            return
        if not raw.startswith(b"\xff\xd8"):
            self._json({"status": "error", "message": "image_must_be_jpeg"}, status=400)
            return

        session_dir = (self.photos_root / session_id).resolve()
        if not self._is_in_photos_root(session_dir) or not session_dir.exists():
            self._json({"status": "error", "message": "session_missing"}, status=404)
            return

        filename = f"photo_{index}.jpg"
        target = (session_dir / filename).resolve()
        if not self._is_in_photos_root(target):
            self._json({"status": "error", "message": "bad_target"}, status=400)
            return
        target.write_bytes(raw)

        self._json(
            {
                "status": "ok",
                "phase": "ar",
                "session_id": session_id,
                "index": index,
                "photo_url": self._public_url(f"/photos/{session_id}/{filename}"),
                "photo_page_url": self._public_url(f"/photos/{session_id}/"),
                "bytes": len(raw),
            }
        )

    def _serve_photo_page(self, session_id):
        if not SESSION_RE.fullmatch(session_id):
            self.send_error(404, "Not found")
            return
        session_dir = (self.photos_root / session_id).resolve()
        if not self._is_in_photos_root(session_dir) or not session_dir.exists():
            self.send_error(404, "Not found")
            return

        links = []
        for index in (1, 2, 3):
            filename = f"photo_{index}.jpg"
            if (session_dir / filename).exists():
                links.append((filename, f"照片 {index}"))

        body = self._photo_page_html(session_id, links).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_photo_file(self, session_id, filename):
        if not SESSION_RE.fullmatch(session_id) or not PHOTO_RE.fullmatch(filename):
            self.send_error(404, "Not found")
            return
        target = (self.photos_root / session_id / filename).resolve()
        if not self._is_in_photos_root(target) or not target.exists():
            self.send_error(404, "Not found")
            return

        content = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(filename)[0] or "image/jpeg")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _photo_page_html(self, session_id, links):
        items = "\n".join(
            f'<a class="photo-link" href="{name}" download>{label} 下载</a>'
            for name, label in links
        )
        if not items:
            items = '<p class="empty">照片还没有上传完成，请稍后刷新。</p>'
        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AR 照片下载</title>
  <style>
    body {{ margin: 0; min-height: 100vh; font-family: "Microsoft YaHei", Arial, sans-serif; background: #f5f9ff; color: #102033; display: grid; place-items: center; }}
    main {{ width: min(520px, calc(100% - 28px)); padding: 24px; border: 1px solid rgba(32,64,96,.14); border-radius: 8px; background: #fff; box-shadow: 0 18px 50px rgba(38,74,115,.14); }}
    h1 {{ margin: 0 0 8px; font-size: 26px; }}
    p {{ margin: 0 0 18px; color: #53657a; line-height: 1.6; }}
    .photo-link {{ display: block; margin-top: 12px; padding: 14px 16px; border-radius: 8px; background: #2f79d6; color: #fff; text-decoration: none; font-weight: 800; text-align: center; }}
    .empty {{ color: #e85d75; font-weight: 700; }}
    small {{ display: block; margin-top: 18px; color: #53657a; word-break: break-all; }}
  </style>
</head>
<body>
  <main>
    <h1>AR 照片下载</h1>
    <p>本次拍摄编号：{session_id}</p>
    {items}
    <small>请在同一 WiFi 内访问此页面。</small>
  </main>
</body>
</html>"""

    def _json(self, payload, status=200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _public_url(self, path):
        if self.public_base_url:
            return self.public_base_url.rstrip("/") + path

        host = self.headers.get("Host", "")
        host_only = host.split(":", 1)[0].lower()
        if not host or host_only in ("127.0.0.1", "localhost", "0.0.0.0", "::1"):
            port = self.bound_port or self.server.server_address[1]
            host = f"{self.lan_ip}:{port}"
        return f"http://{host}{path}"

    def _is_in_photos_root(self, path):
        try:
            path.resolve().relative_to(self.photos_root)
            return True
        except ValueError:
            return False

    def _photo_sessions(self):
        if not self.photos_root.exists():
            return []
        sessions = []
        for item in self.photos_root.iterdir():
            if item.is_dir() and SESSION_RE.fullmatch(item.name):
                sessions.append(item)
        sessions.sort(key=lambda path: path.name)
        return sessions

    def _prune_photo_sessions(self):
        sessions = self._photo_sessions()
        overflow = max(0, len(sessions) - MAX_PHOTO_SESSIONS)
        removed = []
        skipped = []
        for session_dir in sessions[:overflow]:
            target = session_dir.resolve()
            if not self._is_in_photos_root(target):
                continue
            try:
                self._remove_tree(target)
                removed.append(session_dir.name)
            except OSError as exc:
                # A locked/read-only old photo must not break creation of a new
                # AR session. Leave it in place and try pruning again later.
                skipped.append({"session_id": session_dir.name, "error": str(exc)})
                continue
        return {"removed": removed, "skipped": skipped}

    def _remove_tree(self, path):
        for child in path.iterdir():
            if child.is_dir():
                self._remove_tree(child)
            else:
                child.unlink()
        path.rmdir()


def parse_args():
    parser = argparse.ArgumentParser(description="Serve the frontend without request logging.")
    parser.add_argument("--root", default="frontend_visitor_display")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", default=3000, type=int)
    parser.add_argument(
        "--public-base-url",
        default="",
        help="Public LAN base URL, for example http://192.168.1.23:3000. If omitted, the server auto-detects the preferred WiFi IP.",
    )
    parser.add_argument(
        "--api-base-url",
        default=DEFAULT_API_BASE_URL,
        help="310B API base URL used when printing the AR page link.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    photos_root = root / "generated" / "photos"
    photos_root.mkdir(parents=True, exist_ok=True)

    detected_ip, detection_source = detect_preferred_public_ip()
    lan_ip = extract_host_from_base_url(args.public_base_url) if args.public_base_url else detected_ip
    if not lan_ip:
        lan_ip = detected_ip or "127.0.0.1"

    public_base_url = (
        normalize_base_url(args.public_base_url)
        if args.public_base_url
        else f"http://{lan_ip}:{args.port}"
    )
    api_base_url = normalize_base_url(args.api_base_url, DEFAULT_API_BASE_URL)
    local_base_url = f"http://127.0.0.1:{args.port}"
    local_ar_url = build_ar_page_url(local_base_url, api_base_url, public_base_url)
    public_ar_url = build_ar_page_url(public_base_url, api_base_url, public_base_url)

    handler = partial(
        QuietHandler,
        directory=str(root),
        photos_root=str(photos_root),
        public_base_url=public_base_url,
        lan_ip=lan_ip,
        port=args.port,
    )
    server = ThreadingHTTPServer((args.bind, args.port), handler)

    bar = "=" * 60
    print(bar)
    print("  AR 照片服务已启动")
    print(bar)
    print(f"  PC 本机访问:        {local_base_url}/")
    print(f"  局域网访问 (推荐):  {public_base_url}/")
    print(f"  310B API:          {api_base_url}")
    print(f"  AR 拍照页 本机:     {local_ar_url}")
    print(f"  AR 拍照页 局域网:   {public_ar_url}")
    print(f"  二维码生成 base:    {public_base_url}")
    print()
    print(f"  请在大屏/PC 打开这个 AR 页面: {public_ar_url}")
    print()
    print("  - 手机请连同一 WiFi, 扫描 AR 页生成的二维码即可下载照片")
    if not args.public_base_url:
        if detection_source == "wifi":
            print(f"  - 已按 WiFi 网卡自动选择局域网 IP: {lan_ip}")
        else:
            print(f"  - 未识别到合格 WiFi 网卡，已回退为自动探测 IP: {lan_ip}")
    print(bar, flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")


if __name__ == "__main__":
    main()
