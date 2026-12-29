"""
Windows Computer-Use MCP Server (agent-desktop + Screenshot + Win32 SendInput + Double-Esc Emergency Stop).
All mutating mouse/keyboard/UI actions are gated by AI Director Studio's AgentGuard Firewall.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
from ctypes import wintypes
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import uuid

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

from PIL import ImageGrab

mcp = FastMCP("windows-computer-use")

STUDIO_SIDECAR_URL = os.environ.get("STUDIO_SIDECAR_URL", "http://127.0.0.1:18770").rstrip("/")
SCREENSHOT_DIR = Path(__file__).resolve().parent.parent / "runtime" / "cu_screenshots"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
MAX_SCREENSHOTS = 50

_SHELL_META_RE = re.compile(r'[&|<>^%!\r\n\x00`$;]')
_VALID_MOUSE_BUTTONS = ("left", "right", "middle")

_ALLOWED_CORS_ORIGINS = [
    "http://127.0.0.1",
    "http://localhost",
    "https://tauri.localhost",
    "http://tauri.localhost",
    "tauri://localhost",
]
_ALLOWED_CORS_ORIGIN_REGEX = r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$"

# ── Emergency Stop (Double-Esc within 0.6s) ──────────────────────────────────
_ESC_STOPPED = threading.Event()


def _sync_esc_with_guard() -> bool:
    """
    If local Double-Esc stop is latched, check Studio Guard status to see if user
    already cleared emergency_stop. Returns True if still stopped, False if cleared.
    """
    if not _ESC_STOPPED.is_set():
        return False
    try:
        req = urllib.request.Request(
            f"{STUDIO_SIDECAR_URL}/api/agent/shield",
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict):
                guard_obj = data.get("guard") if isinstance(data.get("guard"), dict) else data
                if isinstance(guard_obj, dict) and guard_obj.get("emergency_stop") is False:
                    _ESC_STOPPED.clear()
                    return False
    except Exception:
        pass
    return True


def _start_esc_watchdog() -> None:
    if sys.platform != "win32":
        return

    def _loop() -> None:
        user32 = ctypes.windll.user32
        VK_ESCAPE = 0x1B
        was_down = False
        last_press = 0.0
        while True:
            state = user32.GetAsyncKeyState(VK_ESCAPE)
            is_down = bool(state & 0x8000)
            if is_down and not was_down:
                now = time.monotonic()
                if now - last_press <= 0.6:
                    _ESC_STOPPED.set()
                    try:
                        req = urllib.request.Request(
                            f"{STUDIO_SIDECAR_URL}/api/agent/guard/policy",
                            data=json.dumps({"emergency_stop": True}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        urllib.request.urlopen(req, timeout=1.5).read()
                    except Exception:
                        pass
                last_press = now
            was_down = is_down
            time.sleep(0.04)

    threading.Thread(target=_loop, name="DoubleEscWatchdog", daemon=True).start()


def _check_guard(action: str, detail: str, capability: str = "computer_use") -> Optional[str]:
    """Ask Studio AgentGuard for permission. Returns None if allowed, or an error string."""
    if _sync_esc_with_guard():
        return "🛑 [急停觸發] 已偵測雙擊 Esc 急停，鍵鼠操控已鎖死。請至 Studio 2.0 解除急停。"
    try:
        payload = json.dumps(
            {"capability": capability, "action": action, "detail": detail},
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
            return f"🔒 [權限防火牆攔截] {data.get('reason') or '操作未獲核准'}"
    except Exception as exc:
        # Fail-closed: never inject mouse/keyboard if Guard is unreachable!
        return f"🔒 [安全阻斷] 無法連線 Studio 權限防火牆 ({exc})，已拒絕鍵鼠操控。"


# ── Native Win32 SendInput Helpers (Zero external pip deps) ──────────────────
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

_VK_MAP: Dict[str, int] = {
    "ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10,
    "win": 0x5B, "meta": 0x5B, "enter": 0x0D, "return": 0x0D,
    "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "space": 0x20,
    "backspace": 0x08, "delete": 0x2E, "del": 0x2E,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


def _send_inputs(inputs: List[_INPUT]) -> None:
    if not inputs:
        return
    arr = (_INPUT * len(inputs))(*inputs)
    ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT))


def _validate_coordinates(x: Any, y: Any) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    if isinstance(x, bool) or isinstance(y, bool):
        return None, "座標不可為布林值"
    try:
        ix, iy = int(x), int(y)
    except (TypeError, ValueError):
        return None, f"無效的座標數值: ({x}, {y})"
    min_x, min_y, max_x, max_y = -32768, -32768, 32768, 32768
    if sys.platform == "win32":
        try:
            u32 = ctypes.windll.user32
            vx = int(u32.GetSystemMetrics(76))   # SM_XVIRTUALSCREEN
            vy = int(u32.GetSystemMetrics(77))   # SM_YVIRTUALSCREEN
            vw = int(u32.GetSystemMetrics(78))   # SM_CXVIRTUALSCREEN
            vh = int(u32.GetSystemMetrics(79))   # SM_CYVIRTUALSCREEN
            if vw > 0 and vh > 0:
                min_x, min_y, max_x, max_y = vx, vy, vx + vw - 1, vy + vh - 1
        except Exception:
            pass
    if not (min_x <= ix <= max_x and min_y <= iy <= max_y):
        return None, f"座標 ({ix}, {iy}) 超出螢幕有效範圍 [{min_x}..{max_x}, {min_y}..{max_y}]"
    return (ix, iy), None


def _prune_screenshots(max_files: int = MAX_SCREENSHOTS) -> None:
    try:
        files = sorted(
            SCREENSHOT_DIR.glob("screen_*.png"),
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


def _resolve_agent_desktop() -> Optional[str]:
    exe = shutil.which("agent-desktop") or shutil.which("agent-desktop.cmd") or shutil.which("agent-desktop.ps1")
    if not exe:
        return None
    # Prefer invoking the native Windows binary directly instead of a .cmd/.ps1 shell shim
    p = Path(exe)
    if p.suffix.lower() in (".cmd", ".bat", ".ps1"):
        native_candidates = [
            p.parent / "node_modules" / "agent-desktop" / "bin" / "agent-desktop-win32-x64.exe",
            p.parent / "node_modules" / "agent-desktop" / "bin" / "agent-desktop-win32-arm64.exe",
        ]
        for cand in native_candidates:
            if cand.is_file():
                return str(cand)
    return exe


def _run_agent_desktop(args: List[str], timeout_s: float = 20.0) -> str:
    exe = _resolve_agent_desktop()
    if not exe:
        return "未偵測到 agent-desktop CLI（可透過 npm i -g agent-desktop 安裝）。"
    is_shell_wrapper = exe.lower().endswith((".cmd", ".bat", ".ps1"))
    clean_args: List[str] = []
    for a in args:
        s = str(a)
        if "\x00" in s or "\r" in s or "\n" in s:
            return "❌ [SECURITY ERROR] agent-desktop 參數包含非法控制字元，已阻斷。"
        if is_shell_wrapper and _SHELL_META_RE.search(s):
            return "❌ [SECURITY ERROR] agent-desktop 參數包含危險殼層元字元，已阻斷。"
        clean_args.append(s)
    cmd = (
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", exe, *clean_args]
        if exe.lower().endswith(".ps1")
        else [exe, *clean_args]
    )
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    out = (proc.stdout or proc.stderr or "").strip()
    return out[:6000] if out else f"(exit={proc.returncode})"


# ── MCP Tools ────────────────────────────────────────────────────────────────
@mcp.tool()
def cu_screenshot(max_width: int = 1280, include_base64: bool = False) -> str:
    """擷取目前 Windows 主螢幕畫面（受急停與權限防火牆保護，回傳圖片路徑、解析度與選填 base64）。"""
    denied = _check_guard("screenshot", f"擷取螢幕畫面 (max_width={max_width}, b64={include_base64})")
    if denied:
        return json.dumps({"ok": False, "error": denied}, ensure_ascii=False)
    img = ImageGrab.grab(all_screens=False)
    orig_w, orig_h = img.size
    if max_width > 0 and orig_w > max_width:
        ratio = max_width / float(orig_w)
        img = img.resize((max_width, max(1, int(orig_h * ratio))))
    out_path = SCREENSHOT_DIR / f"screen_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.png"
    img.save(out_path, format="PNG", optimize=True)
    _prune_screenshots(MAX_SCREENSHOTS)
    res: Dict[str, Any] = {
        "ok": True,
        "path": str(out_path),
        "screen_size": [orig_w, orig_h],
        "saved_size": list(img.size),
    }
    if include_base64:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        res["jpeg_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def cu_list_windows() -> str:
    """列出目前桌面所有開啟中的視窗（優先使用 agent-desktop，受急停與權限防火牆保護）。"""
    denied = _check_guard("list_windows", "列舉桌面開啟中視窗")
    if denied:
        return denied
    if _resolve_agent_desktop():
        return _run_agent_desktop(["list-windows"])
    return "agent-desktop 未安裝，無法列舉無障礙視窗樹。"


@mcp.tool()
def cu_accessibility_tree(app_or_window: str = "") -> str:
    """透過 agent-desktop 讀取目前視窗的原生無障礙控件樹（回傳可點擊的 @e1/@e2 ref，受急停與權限防火牆保護）。"""
    target = (app_or_window or "").strip()
    if target:
        if _SHELL_META_RE.search(target) or target.startswith("-"):
            return "❌ [SECURITY ERROR] app_or_window 包含非法元字元或選項前綴，已阻斷。"
    denied = _check_guard("accessibility_tree", f"讀取無障礙樹 ({target or 'active'})")
    if denied:
        return denied
    args = ["snapshot"]
    if target:
        args.extend(["--app", target])
    return _run_agent_desktop(args)


@mcp.tool()
def cu_mouse_click(x: int, y: int, button: str = "left", double_click: bool = False) -> str:
    """移動滑鼠到螢幕座標 (x, y) 並點擊（受權限防火牆保護，雙擊 Esc 可急停）。"""
    btn = (button or "left").strip().lower()
    if btn not in _VALID_MOUSE_BUTTONS:
        return json.dumps({"ok": False, "error": f"不支援的滑鼠按鍵: {button}（僅允許 left/right/middle）"}, ensure_ascii=False)
    coords, coord_err = _validate_coordinates(x, y)
    if coord_err or coords is None:
        return json.dumps({"ok": False, "error": coord_err or "座標無效"}, ensure_ascii=False)
    ix, iy = coords
    denied = _check_guard(f"mouse_click({ix}, {iy}, {btn}, dbl={double_click})", f"座標點擊 ({ix}, {iy})")
    if denied:
        return denied
    user32 = ctypes.windll.user32
    user32.SetCursorPos(ix, iy)
    time.sleep(0.03)
    down_f, up_f = (
        (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP)
        if btn == "right"
        else ((MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP) if btn == "middle" else (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP))
    )
    clicks = 2 if double_click else 1
    for _ in range(clicks):
        _send_inputs([
            _INPUT(type=INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(dwFlags=down_f))),
            _INPUT(type=INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(dwFlags=up_f))),
        ])
        time.sleep(0.05)
    return json.dumps({"ok": True, "x": ix, "y": iy, "button": btn, "double_click": double_click})


@mcp.tool()
def cu_mouse_scroll(x: int, y: int, delta: int = -360) -> str:
    """在指定座標 (x, y) 滾動滑鼠滾輪（正數向上、負數向下，受權限防火牆保護）。"""
    coords, coord_err = _validate_coordinates(x, y)
    if coord_err or coords is None:
        return json.dumps({"ok": False, "error": coord_err or "座標無效"}, ensure_ascii=False)
    ix, iy = coords
    denied = _check_guard(f"mouse_scroll({ix}, {iy}, delta={delta})", f"滑鼠滾輪 delta={delta}")
    if denied:
        return denied
    ctypes.windll.user32.SetCursorPos(ix, iy)
    time.sleep(0.02)
    _send_inputs([
        _INPUT(type=INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(mouseData=ctypes.c_uint32(int(delta)).value, dwFlags=MOUSEEVENTF_WHEEL)))
    ])
    return json.dumps({"ok": True, "x": ix, "y": iy, "delta": int(delta)})


@mcp.tool()
def cu_keyboard_type(text: str) -> str:
    """透過 Win32 Unicode SendInput 直接輸入文字（採 UTF-16LE 編碼，原生支援中文、英文與 Emoji，受權限防火牆保護）。"""
    text_str = str(text or "")
    denied = _check_guard("keyboard_type", f"輸入文字 ({len(text_str)} 字): {text_str[:80]}")
    if denied:
        return denied
    inputs: List[_INPUT] = []
    utf16_bytes = text_str.encode("utf-16-le")
    for idx in range(0, len(utf16_bytes), 2):
        code_unit = int.from_bytes(utf16_bytes[idx:idx + 2], "little")
        inputs.append(_INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=_KEYBDINPUT(wVk=0, wScan=code_unit, dwFlags=KEYEVENTF_UNICODE))))
        inputs.append(_INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=_KEYBDINPUT(wVk=0, wScan=code_unit, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))))
    if inputs:
        _send_inputs(inputs)
    return json.dumps({"ok": True, "chars": len(text_str), "utf16_units": len(utf16_bytes) // 2})


@mcp.tool()
def cu_keyboard_hotkey(keys: str) -> str:
    """送出組合熱鍵（例如 'ctrl+c'、'alt+tab'、'ctrl+shift+s'、'enter'，受權限防火牆保護）。"""
    denied = _check_guard(f"keyboard_hotkey({keys})", f"送出熱鍵: {keys}")
    if denied:
        return denied
    parts = [p.strip().lower() for p in (keys or "").split("+") if p.strip()]
    if not parts:
        return json.dumps({"ok": False, "error": "熱鍵不可為空"}, ensure_ascii=False)
    vks: List[int] = []
    for p in parts:
        if p in _VK_MAP:
            vks.append(_VK_MAP[p])
        elif len(p) == 1 and p.isascii() and p.isalnum():
            vks.append(ord(p.upper()))
        else:
            return json.dumps({"ok": False, "error": f"不支援的按鍵名稱: {p}"}, ensure_ascii=False)
    downs = [_INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk))) for vk in vks]
    ups = [_INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk, dwFlags=KEYEVENTF_KEYUP))) for vk in reversed(vks)]
    _send_inputs(downs + ups)
    return json.dumps({"ok": True, "keys": parts})


@mcp.tool()
def cu_agent_desktop_cmd(subcommand: str, args: Optional[List[str]] = None) -> str:
    """執行 agent-desktop 動作指令（如 click @e3、type @e5 hello、launch notepad，受權限防火牆保護）。"""
    cmd_args = [subcommand.strip(), *(args or [])]
    denied = _check_guard(f"agent-desktop {' '.join(cmd_args)}", "透過無障礙樹操作桌面應用")
    if denied:
        return denied
    return _run_agent_desktop(cmd_args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Windows Computer-Use MCP Server")
    parser.add_argument("--http", action="store_true", help="Run as Streamable HTTP MCP server")
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    _start_esc_watchdog()
    if args.http:
        import uvicorn
        from starlette.middleware.cors import CORSMiddleware

        _ROOT = str(Path(__file__).resolve().parent.parent)
        if _ROOT not in sys.path:
            sys.path.insert(0, _ROOT)
        from core.local_access import is_client_allowed

        raw_app = mcp.streamable_http_app()

        def _guard_emergency_stop_state() -> Optional[bool]:
            try:
                req = urllib.request.Request(f"{STUDIO_SIDECAR_URL}/api/agent/shield", method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict):
                    guard_obj = data.get("guard") if isinstance(data.get("guard"), dict) else data
                    if isinstance(guard_obj, dict) and isinstance(guard_obj.get("emergency_stop"), bool):
                        return guard_obj["emergency_stop"]
            except Exception:
                return None
            return None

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
                req_path = scope.get("path")
                if req_path == "/health":
                    body = json.dumps({"service": "windows-computer-use", "esc_stopped": _ESC_STOPPED.is_set()}).encode("utf-8")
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
                if req_path == "/reset_esc":
                    method = str(scope.get("method") or "GET").upper()
                    if method != "POST":
                        body = b'{"ok":false,"error":"method not allowed; use POST"}'
                        await send({
                            "type": "http.response.start",
                            "status": 405,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"allow", b"POST"),
                                (b"content-length", str(len(body)).encode("ascii")),
                            ],
                        })
                        await send({"type": "http.response.body", "body": body})
                        return
                    estop = _guard_emergency_stop_state()
                    if estop is not False:
                        body = json.dumps(
                            {"ok": False, "esc_stopped": _ESC_STOPPED.is_set(), "error": "Studio AgentGuard emergency_stop 尚未解除或無法確認狀態"},
                            ensure_ascii=False,
                        ).encode("utf-8")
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
                    _ESC_STOPPED.clear()
                    body = json.dumps({"ok": True, "esc_stopped": False}).encode("utf-8")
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
