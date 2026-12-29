import base64
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
import uuid
try:
    from mcp.server.mcpserver import MCPServer as FastMCP
    MCP_V2 = True
except ImportError:
    from mcp.server.fastmcp import FastMCP
    MCP_V2 = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.system_tools import (
    read_local_file,
    write_local_file,
    unified_web_search,
    read_webpage_content,
    get_stock_financials,
    solve_linear_programming,
    solve_symbolic_math,
    list_local_models,
    get_system_telemetry,
    get_active_backend_endpoint,
    execute_powershell
)

mcp = FastMCP("pan-tools")

@mcp.tool()
def tool_read_file(relative_path: str, secret_key: str = "") -> str:
    """讀取本機檔案 (受 secret_key 保護)"""
    return read_local_file(relative_path, secret_key)

@mcp.tool()
def tool_write_file(relative_path: str, content: str, secret_key: str = "") -> str:
    """寫入本機檔案 (必須提供正確的 secret_key)"""
    return write_local_file(relative_path, content, secret_key)

@mcp.tool()
def tool_execute_command(command: str, secret_key: str = "") -> str:
    """執行 PowerShell 系統指令 (必須提供正確的 secret_key)"""
    return execute_powershell(command, secret_key)

@mcp.tool()
def tool_web_search(query: str, max_results: int = 5) -> str:
    """即時多源聯網搜尋 (Google News RSS / Bing RSS / Wikipedia)"""
    return unified_web_search(query, max_results)

@mcp.tool()
def tool_get_stock(ticker: str) -> str:
    """查詢台股 (例: 2330.TW) 或美股即時行情與財務指標"""
    return get_stock_financials(ticker)

@mcp.tool()
def tool_system_telemetry() -> dict:
    """讀取伺服器 CPU/RAM、雙卡 RTX 顯存溫度與目前作用中後端狀態"""
    data = get_system_telemetry()
    if isinstance(data, dict) and "active_backend" not in data:
        data["active_backend"] = get_active_backend_endpoint()
    return data

@mcp.tool()
def tool_symbolic_math(expression: str) -> str:
    """SymPy 符號數學方程式與微積分求解"""
    return solve_symbolic_math(expression)

@mcp.tool()
def tool_read_webpage(url: str) -> str:
    """讀取網頁正文。"""
    return read_webpage_content(url)

@mcp.tool()
def tool_linear_programming(c: list[float], A_ub: list[list[float]], b_ub: list[float]) -> str:
    """線性規劃最小化求解。"""
    return solve_linear_programming(c, A_ub, b_ub)

@mcp.tool()
def tool_list_models() -> list[str]:
    """列出共用模型庫內的 GGUF 與 Strata 模型。"""
    return list_local_models()


_ALLOWED_PIC_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_MAX_REF_BYTES = 20 * 1024 * 1024


def _default_pictures_dir() -> Path:
    env_dir = str(os.environ.get("DSH_PICTURES_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    preferred = Path(r"E:\DSH\pictures")
    if preferred.exists() or preferred.parent.exists():
        return preferred
    from core import sd_cpp_backend
    return sd_cpp_backend.GALLERY_DIR


def _is_within_dir(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _allowed_picture_roots() -> list[Path]:
    from core import sd_cpp_backend
    roots = [sd_cpp_backend.GALLERY_DIR]
    env_dir = str(os.environ.get("DSH_PICTURES_DIR") or "").strip()
    if env_dir:
        roots.append(Path(env_dir))
    preferred = Path(r"E:\DSH\pictures")
    if preferred.drive and Path(f"{preferred.drive}\\").exists():
        roots.append(preferred)
    return roots


def _resolve_picture_output_dir(output_dir: str) -> tuple[Path | None, str]:
    from core import sd_cpp_backend

    raw = str(output_dir or "").strip()
    low = raw.lower()
    if not raw or low in ("pictures", "yulin", "default"):
        target = _default_pictures_dir()
        return target, ""
    if low in ("gallery", "media_gallery"):
        return sd_cpp_backend.GALLERY_DIR, ""
    if "\x00" in raw:
        return None, "output_dir 包含非法字元"
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = _default_pictures_dir() / candidate
    resolved = candidate.resolve()
    if not any(_is_within_dir(resolved, root) for root in _allowed_picture_roots()):
        allowed_txt = ", ".join(str(r) for r in _allowed_picture_roots())
        return None, f"output_dir 超出允許範圍（僅允許：{allowed_txt}）"
    return resolved, ""


def _load_reference_image_b64(reference_image: str) -> tuple[str, str, str]:
    """Return (base64_data, ref_label, error_msg)."""
    raw = str(reference_image or "").strip()
    if not raw:
        return "", "", ""
    if raw.lower().startswith("data:image/") and "," in raw:
        b64_part = raw.split(",", 1)[1].strip()
        try:
            decoded = base64.b64decode(b64_part, validate=True)
        except Exception:
            return "", "", "reference_image data URI 不是有效的 base64 圖片"
        if len(decoded) > _MAX_REF_BYTES:
            return "", "", "reference_image 超過 20 MB 上限"
        return b64_part, "data-uri", ""
    if "\x00" in raw:
        return "", "", "reference_image 路徑包含非法字元"
    p = Path(raw)
    if not p.is_absolute():
        p = _default_pictures_dir() / p
    resolved = p.resolve()
    ref_roots = list(_allowed_picture_roots())
    dsh_root = Path(r"E:\DSH")
    if dsh_root.exists():
        ref_roots.append(dsh_root)
    if not any(_is_within_dir(resolved, root) for root in ref_roots):
        return "", "", "reference_image 路徑超出允許範圍（僅允許 E:\\DSH\\ 或作品牆目錄）"
    if not resolved.is_file():
        return "", "", f"找不到 reference_image：{resolved}"
    if resolved.suffix.lower() not in _ALLOWED_PIC_EXTS:
        return "", "", f"不支援的 reference_image 格式：{resolved.suffix}"
    size = resolved.stat().st_size
    if size <= 0 or size > _MAX_REF_BYTES:
        return "", "", "reference_image 檔案大小無效或超過 20 MB 上限"
    return base64.b64encode(resolved.read_bytes()).decode("ascii"), resolved.name, ""


def _record_picture_metadata(target_dir: Path, entry: dict) -> None:
    index_path = target_dir / "index.json"
    items: list[dict] = []
    if index_path.is_file():
        try:
            existing = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                items = [x for x in existing if isinstance(x, dict)]
        except Exception:
            items = []
    items.insert(0, entry)
    tmp_path = index_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, index_path)


@mcp.tool()
def tool_generate_image(
    prompt: str,
    negative_prompt: str = "",
    model_id: str = "",
    width: int = 0,
    height: int = 0,
    steps: int = 0,
    cfg_scale: float = 0.0,
    seed: int = -1,
    gpu_target: str = "cuda1",
    output_dir: str = "",
    reference_image: str = "",
    denoising_strength: float = 0.75,
) -> str:
    """使用本機常駐 stable-diffusion.cpp 伺服器 (http://127.0.0.1:8790) 生成圖片並存入 E:\\DSH\\pictures\\（不會重複啟動 sd-cli.exe 搶顯存）。

    - output_dir: 留空預設存入 E:\\DSH\\pictures\\（也可傳 "gallery" 存入 Studio 作品牆）。
    - reference_image: 可選，傳入 E:\\DSH\\ 內的參考圖路徑或 data URI 以使用 img2img。
    - width/height/steps/cfg_scale: 留 0 自動套用目前常駐模型的預設值。
    """
    from core import sd_cpp_backend

    port = sd_cpp_backend.get_default_resident_port()
    target_dir, dir_err = _resolve_picture_output_dir(output_dir)
    if dir_err or target_dir is None:
        return json.dumps(
            {
                "ok": False,
                "path": "",
                "filename": "",
                "size_kb": 0.0,
                "elapsed_s": 0.0,
                "secs": 0.0,
                "server_port": port,
                "error": dir_err or "無效的 output_dir",
            },
            ensure_ascii=False,
        )

    init_b64, ref_label, ref_err = _load_reference_image_b64(reference_image)
    if ref_err:
        return json.dumps(
            {
                "ok": False,
                "path": "",
                "filename": "",
                "size_kb": 0.0,
                "elapsed_s": 0.0,
                "secs": 0.0,
                "server_port": port,
                "error": ref_err,
            },
            ensure_ascii=False,
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "yulin" if _is_within_dir(target_dir, _default_pictures_dir()) else "image"
    filename = f"{prefix}_{ts}_{uuid.uuid4().hex[:6]}.png"
    out_path = target_dir / filename

    res = sd_cpp_backend.generate_via_resident_server(
        prompt=prompt,
        output_path=out_path,
        negative_prompt=negative_prompt,
        width=width or None,
        height=height or None,
        steps=steps or None,
        cfg_scale=cfg_scale if cfg_scale and cfg_scale > 0 else None,
        seed=seed,
        init_image_b64=init_b64,
        denoising_strength=denoising_strength,
        port=port,
        timeout_s=600,
    )

    elapsed_s = float(res.get("elapsed_s") or 0.0)
    payload: dict = {
        "ok": bool(res.get("ok")),
        "path": str(res.get("path") or ""),
        "filename": str(res.get("filename") or ""),
        "url": "",
        "size_kb": float(res.get("size_kb") or 0.0),
        "elapsed_s": elapsed_s,
        "secs": elapsed_s,
        "server_port": int(res.get("server_port") or port),
        "model_name": str(res.get("model_name") or ""),
    }
    if payload["ok"]:
        payload.update(
            {
                "width": int(res.get("width") or 0),
                "height": int(res.get("height") or 0),
                "steps": int(res.get("steps") or 0),
                "cfg_scale": float(res.get("cfg_scale") or 0.0),
                "seed": int(res.get("seed") or -1),
                "mode": str(res.get("mode") or "txt2img"),
            }
        )
        if _is_within_dir(target_dir, sd_cpp_backend.GALLERY_DIR):
            payload["url"] = f"/api/media/file/{payload['filename']}"
        try:
            _record_picture_metadata(
                target_dir,
                {
                    "filename": payload["filename"],
                    "path": payload["path"],
                    "prompt": str(prompt or "").strip(),
                    "negative_prompt": str(negative_prompt or "").strip(),
                    "model_name": payload["model_name"],
                    "width": payload["width"],
                    "height": payload["height"],
                    "steps": payload["steps"],
                    "cfg_scale": payload["cfg_scale"],
                    "seed": payload["seed"],
                    "mode": payload["mode"],
                    "reference_image": ref_label,
                    "size_kb": payload["size_kb"],
                    "elapsed_s": elapsed_s,
                    "server_port": payload["server_port"],
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                },
            )
        except OSError:
            pass
    else:
        payload["error"] = str(res.get("error") or "圖片生成失敗")
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def tool_list_yulin_pictures(limit: int = 20, output_dir: str = "") -> str:
    """列出 E:\\DSH\\pictures\\ 中已保存的繪圖作品與生成參數（依時間由新到舊排序）。"""
    target_dir, dir_err = _resolve_picture_output_dir(output_dir)
    if dir_err or target_dir is None:
        return json.dumps({"ok": False, "directory": "", "total": 0, "pictures": [], "error": dir_err or "無效目錄"}, ensure_ascii=False)
    if not target_dir.exists():
        return json.dumps({"ok": True, "directory": str(target_dir), "total": 0, "pictures": []}, ensure_ascii=False)

    meta_by_name: dict[str, dict] = {}
    index_path = target_dir / "index.json"
    if index_path.is_file():
        try:
            items = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("filename"):
                        meta_by_name[str(item["filename"])] = item
        except Exception:
            pass

    files = [
        p for p in target_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _ALLOWED_PIC_EXTS
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    cap = max(1, min(100, int(limit or 20)))

    pictures: list[dict] = []
    for f in files[:cap]:
        st = f.stat()
        meta = meta_by_name.get(f.name) or {}
        pictures.append(
            {
                "filename": f.name,
                "path": str(f),
                "size_kb": round(st.st_size / 1024.0, 1),
                "created_at": str(meta.get("created_at") or datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")),
                "prompt": str(meta.get("prompt") or ""),
                "model_name": str(meta.get("model_name") or ""),
                "width": int(meta.get("width") or 0),
                "height": int(meta.get("height") or 0),
                "steps": int(meta.get("steps") or 0),
                "seed": int(meta.get("seed") if meta.get("seed") is not None else -1),
                "mode": str(meta.get("mode") or ""),
            }
        )
    return json.dumps(
        {
            "ok": True,
            "directory": str(target_dir),
            "total": len(files),
            "pictures": pictures,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def tool_generate_video(
    prompt: str,
    negative_prompt: str = "",
    model_id: str = "",
    width: int = 0,
    height: int = 0,
    steps: int = 0,
    cfg_scale: float = 0.0,
    seed: int = -1,
    fps: int = 0,
    duration_s: float = 0.0,
    gpu_target: str = "cuda1",
) -> str:
    """使用本機 stable-diffusion.cpp (sd-cli.exe) 生成影片 (.webm) 並存入作品牆。"""
    from core import sd_cpp_backend

    res = sd_cpp_backend.generate_sync(
        {
            "kind": "video",
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "model_id": model_id,
            "width": width or None,
            "height": height or None,
            "steps": steps or None,
            "cfg_scale": cfg_scale or None,
            "seed": seed,
            "fps": fps or None,
            "duration_s": duration_s or None,
            "gpu_target": gpu_target,
        },
        timeout_s=900,
    )
    payload = {
        "ok": bool(res.get("ok")),
        "filename": res.get("filename", ""),
        "url": res.get("url", ""),
        "path": res.get("path", ""),
        "model_name": res.get("model_name", ""),
        "secs": res.get("secs", 0),
    }
    if not payload["ok"]:
        payload["error"] = res.get("error", "影片生成失敗")
    return json.dumps(payload, ensure_ascii=False)


def tool_active_backend() -> dict:
    """回傳目前作用中後端端點狀態（維持 10 tools 註冊合約，不另外註冊為 @mcp.tool）。"""
    return get_active_backend_endpoint()


@mcp.resource("backend://active")
def resource_active_backend() -> str:
    """MCP Resource: 目前作用中推論後端端點 (llama.cpp / Strata)。"""
    return json.dumps(get_active_backend_endpoint(), ensure_ascii=False)

def _start_parent_watchdog(parent_pid: int) -> None:
    """Exit cleanly if the spawning parent GUI process disappears (prevents orphan MCP zombies)."""
    if parent_pid <= 0:
        return
    import threading
    import time

    def _watch() -> None:
        while True:
            time.sleep(2.0)
            alive = False
            if sys.platform == "win32":
                try:
                    import ctypes
                    SYNCHRONIZE = 0x00100000
                    handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, int(parent_pid))
                    if handle:
                        WAIT_OBJECT_0 = 0x00000000
                        res = ctypes.windll.kernel32.WaitForSingleObject(handle, 0)
                        ctypes.windll.kernel32.CloseHandle(handle)
                        alive = (res != WAIT_OBJECT_0)
                except Exception:
                    alive = True
            else:
                try:
                    os.kill(parent_pid, 0)
                    alive = True
                except OSError:
                    alive = False
            if not alive:
                os._exit(0)

    threading.Thread(target=_watch, daemon=True, name="mcp-parent-watchdog").start()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args()
    if args.parent_pid > 0:
        _start_parent_watchdog(args.parent_pid)
    if args.http:
        import logging
        from starlette.middleware.cors import CORSMiddleware
        import uvicorn

        class _DropHealthAccessFilter(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                return '"GET /health ' not in record.getMessage()

        logging.getLogger("uvicorn.access").addFilter(_DropHealthAccessFilter())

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
                    body = b'{"service":"pan-tools-mcp","status":"mcp_ok"}'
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
            allow_origins=[
                "http://127.0.0.1",
                "http://localhost",
                "https://tauri.localhost",
                "http://tauri.localhost",
                "tauri://localhost",
            ],
            allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["Mcp-Session-Id"],
        )
        uvicorn.run(cors_app, host=args.host, port=args.port, log_level="info")
    else:
        mcp.run(transport="stdio")
