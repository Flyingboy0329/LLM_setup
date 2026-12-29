"""
Nova Eye — camera_watch MCP Server (:8777/mcp & stdio).
Gives Hermes-Agent privacy-gated webcam capture and lightweight motion/activity detection.
Every camera capture checks AI Director Studio's AgentGuard (capability="camera_watch") FIRST.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, Optional
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

from PIL import Image, ImageChops, ImageStat

from core.jarvis_vision import capture_camera_frame, list_camera_devices, resolve_camera_index

mcp = FastMCP("camera-watch")

STUDIO_SIDECAR_URL = os.environ.get("STUDIO_SIDECAR_URL", "http://127.0.0.1:18770").rstrip("/")
CAPTURE_DIR = ROOT / "runtime" / "camera_watch"
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
MAX_CAPTURES = 60

_ALLOWED_CORS_ORIGINS = [
    "http://127.0.0.1",
    "http://localhost",
    "https://tauri.localhost",
    "http://tauri.localhost",
    "tauri://localhost",
]
_ALLOWED_CORS_ORIGIN_REGEX = r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$"

_STATE_LOCK = threading.Lock()
_LAST_FRAME_PATH: Optional[Path] = None
_LAST_CAPTURE_TS: str = ""


def _check_camera_guard(action: str, detail: str) -> Optional[str]:
    """Fail-closed privacy check against Studio AgentGuard (capability='camera_watch')."""
    try:
        payload = json.dumps(
            {"capability": "camera_watch", "action": action, "detail": detail},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{STUDIO_SIDECAR_URL}/api/agent/guard/check",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=100.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("allowed"):
                return None
            return f"🔒 [鏡頭隱私鎖定] {data.get('reason') or '未開放 camera_watch 權限'}"
    except Exception as exc:
        return f"🔒 [安全阻斷] 無法連線 Studio 權限防火牆 ({exc})，已拒絕開啟攝影機。"


def _prune_captures(max_files: int = MAX_CAPTURES) -> None:
    try:
        files = sorted(
            CAPTURE_DIR.glob("capture_*.jpg"),
            key=lambda p: p.stat().st_mtime,
        )
        excess = len(files) - max(1, int(max_files))
        for old in files[: max(0, excess)]:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass
    except Exception:
        pass


def _compute_motion_score(img_a: Image.Image, img_b: Image.Image) -> float:
    """Lightweight CPU-only normalized frame difference score (0.0 ~ 100.0)."""
    a = img_a.convert("L").resize((160, 90))
    b = img_b.convert("L").resize((160, 90))
    diff = ImageChops.difference(a, b)
    stat = ImageStat.Stat(diff)
    mean_diff = float(stat.mean[0]) if stat.mean else 0.0
    return round((mean_diff / 255.0) * 100.0, 2)


def _encode_jpeg_b64(img_path: Path, max_width: int = 960) -> str:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        if max_width > 0 and im.width > max_width:
            ratio = max_width / float(im.width)
            im = im.resize((max_width, max(1, int(im.height * ratio))))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=78)
        return base64.b64encode(buf.getvalue()).decode("ascii")


@mcp.tool()
def camera_list_devices() -> str:
    """列出目前本機可用的視訊鏡頭裝置清單（唯讀，不會拍照）。"""
    devices = list_camera_devices()
    return json.dumps({"ok": True, "devices": devices}, ensure_ascii=False)


@mcp.tool()
def camera_watch_status() -> str:
    """查詢 camera_watch 眼睛模組狀態與最近一次擷取紀錄（唯讀）。"""
    with _STATE_LOCK:
        last_ts = _LAST_CAPTURE_TS
        last_path = _LAST_FRAME_PATH
    return json.dumps(
        {
            "ok": True,
            "last_capture_at": last_ts or "尚未擷取",
            "last_frame_path": str(last_path) if last_path else "",
            "capture_dir": str(CAPTURE_DIR),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def camera_capture_frame(
    camera_name: str = "",
    fallback_index: int = 0,
    include_base64: bool = True,
    max_width: int = 960,
) -> str:
    """透過視訊鏡頭即時拍一張桌前畫面（受 camera_watch 權限防火牆保護）。"""
    global _LAST_FRAME_PATH, _LAST_CAPTURE_TS
    denied = _check_camera_guard("camera_capture_frame", f"開啟鏡頭拍攝 ({camera_name or f'index={fallback_index}'})")
    if denied:
        return json.dumps({"ok": False, "error": denied}, ensure_ascii=False)

    try:
        idx = resolve_camera_index(camera_name=camera_name, fallback_index=fallback_index)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    res = capture_camera_frame(camera_index=idx, save_dir=CAPTURE_DIR, capture_size=(1280, 720))
    saved = res.get("saved_path") or res.get("path")
    if not res.get("ok") or not saved:
        return json.dumps({"ok": False, "error": res.get("error") or "擷取畫面失敗"}, ensure_ascii=False)

    out_path = Path(saved)
    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _STATE_LOCK:
        _LAST_FRAME_PATH = out_path
        _LAST_CAPTURE_TS = ts_now
    _prune_captures(MAX_CAPTURES)
    payload: Dict[str, Any] = {
        "ok": True,
        "path": str(out_path),
        "camera_index": idx,
        "captured_at": ts_now,
    }
    if include_base64:
        try:
            payload["jpeg_base64"] = _encode_jpeg_b64(out_path, max_width=max_width)
        except Exception:
            pass
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def camera_check_activity(
    motion_threshold: float = 3.5,
    camera_name: str = "",
    fallback_index: int = 0,
) -> str:
    """
    輕量桌前動態偵測：擷取新畫面並與上一張比對變化度（0 VRAM）。
    僅當畫面變化超過 motion_threshold 時才附帶 base64 縮圖，避免無動靜時浪費推論算力。
    """
    global _LAST_FRAME_PATH, _LAST_CAPTURE_TS
    denied = _check_camera_guard("camera_check_activity", f"桌前動態偵測 (threshold={motion_threshold})")
    if denied:
        return json.dumps({"ok": False, "error": denied}, ensure_ascii=False)

    try:
        idx = resolve_camera_index(camera_name=camera_name, fallback_index=fallback_index)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    with _STATE_LOCK:
        prev_path = _LAST_FRAME_PATH if (_LAST_FRAME_PATH and _LAST_FRAME_PATH.is_file()) else None

    res = capture_camera_frame(camera_index=idx, save_dir=CAPTURE_DIR, capture_size=(1280, 720))
    saved = res.get("saved_path") or res.get("path")
    if not res.get("ok") or not saved:
        return json.dumps({"ok": False, "error": res.get("error") or "擷取畫面失敗"}, ensure_ascii=False)

    cur_path = Path(saved)
    motion_score = 100.0
    if prev_path is not None and prev_path != cur_path:
        try:
            with Image.open(prev_path) as im_a, Image.open(cur_path) as im_b:
                motion_score = _compute_motion_score(im_a, im_b)
        except Exception:
            motion_score = 100.0

    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _STATE_LOCK:
        _LAST_FRAME_PATH = cur_path
        _LAST_CAPTURE_TS = ts_now
    _prune_captures(MAX_CAPTURES)
    changed = motion_score >= float(motion_threshold)
    payload: Dict[str, Any] = {
        "ok": True,
        "changed": changed,
        "motion_score": motion_score,
        "threshold": float(motion_threshold),
        "path": str(cur_path),
        "captured_at": ts_now,
    }
    if changed:
        try:
            payload["jpeg_base64"] = _encode_jpeg_b64(cur_path, max_width=960)
        except Exception:
            pass
    return json.dumps(payload, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nova Eye — camera_watch MCP Server")
    parser.add_argument("--http", action="store_true", help="Run as Streamable HTTP MCP server")
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    if args.http:
        import uvicorn
        from starlette.middleware.cors import CORSMiddleware

        from core.local_access import is_client_allowed

        raw_app = mcp.streamable_http_app()

        async def asgi_app(scope, receive, send):
            if scope.get("type") == "http":
                client = scope.get("client")
                client_ip = client[0] if isinstance(client, (list, tuple)) and client else None
                if not is_client_allowed(client_ip):
                    body = b'{"ok":false,"error":"forbidden: LAN access disabled"}'
                    await send({
                        "type": "http.response.start",
                        "status": 403,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    })
                    await send({"type": "http.response.body", "body": body})
                    return
                if scope.get("path") == "/health":
                    with _STATE_LOCK:
                        last_ts = _LAST_CAPTURE_TS
                    body = json.dumps({"service": "camera-watch-mcp", "last_capture_at": last_ts}).encode("utf-8")
                    await send({
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    })
                    await send({"type": "http.response.body", "body": body})
                    return
            await raw_app(scope, receive, send)

        cors_app = CORSMiddleware(
            asgi_app,
            allow_origins=_ALLOWED_CORS_ORIGINS,
            allow_origin_regex=_ALLOWED_CORS_ORIGIN_REGEX,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["Mcp-Session-Id"],
        )
        uvicorn.run(cors_app, host=args.host, port=args.port, log_level="warning")
    else:
        mcp.run(transport="stdio")
