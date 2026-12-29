"""Tailscale status detection and PWA Remote Control HTTP server for Android/iPad."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

MAX_POST_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB

DEFAULT_TAILSCALE_PATHS = (
    Path(r"C:\Program Files\Tailscale\tailscale.exe"),
    Path(r"C:\Program Files (x86)\Tailscale\tailscale.exe"),
)

MOBILE_UI_DIR = Path(__file__).resolve().parent.parent / "mobile_ui"


def find_tailscale_exe() -> Optional[str]:
    found = shutil.which("tailscale")
    if found and Path(found).is_file():
        return str(found)
    for p in DEFAULT_TAILSCALE_PATHS:
        if p.is_file():
            return str(p)
    return None


def get_tailscale_status() -> Dict[str, Any]:
    """Query local Tailscale daemon status (`tailscale status --json`)."""
    exe = find_tailscale_exe()
    if not exe:
        return {
            "installed": False,
            "running": False,
            "self_ip": "",
            "self_name": "",
            "dns_name": "",
            "peers": [],
            "error": "未偵測到 Tailscale CLI",
        }
    try:
        proc = subprocess.run(
            [exe, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            return {
                "installed": True,
                "running": False,
                "self_ip": "",
                "self_name": "",
                "dns_name": "",
                "peers": [],
                "error": (proc.stderr or proc.stdout or "Tailscale 未連線").strip()[:160],
            }
        data = json.loads(proc.stdout or "{}")
        self_node = data.get("Self") or {}
        ips = self_node.get("TailscaleIPs") or []
        ipv4 = next((ip for ip in ips if "." in str(ip)), ips[0] if ips else "")
        peers: List[Dict[str, Any]] = []
        for p in (data.get("Peer") or {}).values():
            p_ips = p.get("TailscaleIPs") or []
            p_ip = next((ip for ip in p_ips if "." in str(ip)), p_ips[0] if p_ips else "")
            peers.append({
                "name": str(p.get("HostName") or ""),
                "ip": str(p_ip),
                "os": str(p.get("OS") or ""),
                "online": bool(p.get("Online", False)),
            })
        peers.sort(key=lambda x: (not x["online"], x["name"].lower()))
        return {
            "installed": True,
            "running": str(data.get("BackendState") or "").lower() == "running",
            "self_ip": str(ipv4),
            "self_name": str(self_node.get("HostName") or ""),
            "dns_name": str(self_node.get("DNSName") or "").rstrip("."),
            "peers": peers,
            "error": "",
        }
    except Exception as exc:
        return {
            "installed": True,
            "running": False,
            "self_ip": "",
            "self_name": "",
            "dns_name": "",
            "peers": [],
            "error": str(exc)[:160],
        }


_FALLBACK_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
    '<rect width="128" height="128" rx="28" fill="#6750A4"/>'
    '<path d="M72 22L34 70h26l-6 36 38-48H66l6-36z" fill="#EADDFF"/>'
    "</svg>"
)

_FALLBACK_MANIFEST = {
    "name": "LLM Studio Remote",
    "short_name": "LLM Remote",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#FEF7FF",
    "theme_color": "#6750A4",
    "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
}


def _read_mobile_ui_bytes(filename: str, fallback: bytes) -> bytes:
    target = MOBILE_UI_DIR / filename
    if target.is_file():
        try:
            return target.read_bytes()
        except OSError:
            pass
    return fallback


class RemoteControlServer:
    """Lightweight threaded HTTP server exposing the Tailscale/LAN PWA Remote Control App."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8780,
        token: str,
        get_status_cb: Callable[[], Dict[str, Any]],
        dispatch_action_cb: Callable[[str, Dict[str, Any]], Dict[str, Any]],
    ) -> None:
        self.host = host
        self.port = int(port)
        self.token = str(token or "").strip()
        self.get_status_cb = get_status_cb
        self.dispatch_action_cb = dispatch_action_cb
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def is_running(self) -> bool:
        return self._httpd is not None and self._thread is not None and self._thread.is_alive()

    def start(self) -> int:
        if self.is_running():
            return self.port
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_bytes(self, status: int, ctype: str, data: bytes) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass

            def _send_json(self, status: int, obj: Any) -> None:
                self._send_bytes(status, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

            def _is_authorized(self, *, allow_query_token: bool = True) -> bool:
                expected = parent.token
                if not expected:
                    # Fail-Closed: empty token must NEVER grant access
                    return False
                auth = str(self.headers.get("Authorization") or "")
                if auth.startswith("Bearer "):
                    provided = auth[7:].strip()
                    if provided and hmac.compare_digest(provided, expected):
                        return True
                if allow_query_token:
                    parsed = urlparse(self.path)
                    q_tok = parse_qs(parsed.query).get("token", [""])[0]
                    if q_tok and hmac.compare_digest(q_tok, expected):
                        return True
                return False

            def do_OPTIONS(self) -> None:
                try:
                    self.send_response(204)
                    self.send_header("Allow", "GET, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass

            def do_GET(self) -> None:
                try:
                    path = urlparse(self.path).path
                    if path == "/":
                        html_bytes = _read_mobile_ui_bytes(
                            "index.html",
                            b"<html><body>mobile_ui/index.html not found</body></html>",
                        )
                        self._send_bytes(200, "text/html; charset=utf-8", html_bytes)
                        return
                    if path == "/manifest.webmanifest":
                        mf_bytes = _read_mobile_ui_bytes(
                            "manifest.webmanifest",
                            json.dumps(_FALLBACK_MANIFEST, ensure_ascii=False).encode("utf-8"),
                        )
                        self._send_bytes(200, "application/manifest+json; charset=utf-8", mf_bytes)
                        return
                    if path == "/icon.svg":
                        svg_bytes = _read_mobile_ui_bytes("icon.svg", _FALLBACK_ICON_SVG.encode("utf-8"))
                        self._send_bytes(200, "image/svg+xml", svg_bytes)
                        return
                    if path == "/api/ping":
                        self._send_json(200, {"ok": True, "service": "llm-setup-remote"})
                        return
                    if not self._is_authorized(allow_query_token=True):
                        self._send_json(401, {"error": "Unauthorized"})
                        return
                    if path == "/api/status":
                        self._send_json(200, parent.get_status_cb())
                        return
                    self._send_json(404, {"error": "Not Found"})
                except Exception as exc:
                    self._send_json(500, {"error": f"Internal Server Error: {exc}"})

            def do_POST(self) -> None:
                try:
                    if not self._is_authorized(allow_query_token=False):
                        self._send_json(401, {"error": "Unauthorized"})
                        return
                    path = urlparse(self.path).path
                    cl_raw = self.headers.get("Content-Length")
                    if cl_raw is None or str(cl_raw).strip() == "":
                        length = 0
                    else:
                        try:
                            length = int(str(cl_raw).strip())
                        except ValueError:
                            self._send_json(400, {"error": "Invalid Content-Length"})
                            return
                    if length < 0:
                        self._send_json(400, {"error": "Invalid Content-Length"})
                        return
                    if length > MAX_POST_BODY_BYTES:
                        self._send_json(413, {"error": "Payload Too Large"})
                        return

                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    try:
                        payload = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                    except Exception:
                        self._send_json(400, {"error": "Invalid JSON body"})
                        return
                    if not isinstance(payload, dict):
                        self._send_json(400, {"error": "Request body must be a JSON object"})
                        return

                    if path == "/api/engine/start":
                        self._send_json(200, parent.dispatch_action_cb("start_engine", payload))
                        return
                    if path == "/api/engine/stop":
                        self._send_json(200, parent.dispatch_action_cb("stop_engine", payload))
                        return
                    if path == "/api/schedule/run":
                        self._send_json(200, parent.dispatch_action_cb("run_schedule", payload))
                        return
                    if path == "/api/schedule/toggle":
                        self._send_json(200, parent.dispatch_action_cb("toggle_schedule", payload))
                        return
                    if path == "/api/ngrok/toggle":
                        self._send_json(200, parent.dispatch_action_cb("toggle_ngrok", payload))
                        return
                    if path == "/api/mcp/restart":
                        self._send_json(200, parent.dispatch_action_cb("restart_mcp", payload))
                        return
                    if path == "/api/settings/save":
                        self._send_json(200, parent.dispatch_action_cb("save_remote_cfg", payload))
                        return
                    self._send_json(404, {"error": "Not Found"})
                except Exception as exc:
                    self._send_json(500, {"error": f"Internal Server Error: {exc}"})

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = sys.platform != "win32"
            daemon_threads = True

        self._httpd = _Server((self.host, self.port), _Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="tailscale-remote-pwa")
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        self._thread = None
