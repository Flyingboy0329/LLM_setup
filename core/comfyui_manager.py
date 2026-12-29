# -*- coding: utf-8 -*-
"""ComfyUI Portable Lifecycle & Custom Workflow Library Manager for AI Director Studio 2.0.

Manages D:\\ComfyUI_windows_portable (or configured comfyui_dir):
- Start / Stop ComfyUI on 127.0.0.1:8188 with CORS enabled (iframe-ready) & ComfyUI-Manager enabled
- Detect externally launched ComfyUI (e.g., ComfyUI Desktop or manual .bat) seamlessly
- List, import (upload/drop), delete, inspect, and open custom .json workflows in user/default/workflows/
- Check & 1-click download recommended Qwen3-VL-8B / Qwen2.5-VL-7B text encoders into D:\\AI-Models\\image\\common
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections import deque
from pathlib import Path
from typing import Callable, Optional

COMFY_HOST = "127.0.0.1"
COMFY_PORT = 8188
COMFY_URL = f"http://{COMFY_HOST}:{COMFY_PORT}"
DEFAULT_COMFY_DIRS = [
    Path(r"D:\ComfyUI_windows_portable"),
    Path(r"C:\ComfyUI_windows_portable"),
]

PRESET_FILENAMES = {
    "01_QwenImage21_UC_角色設定卡_GGUF.json",
    "02_QwenImageEdit2511_人物換裝多角度_GGUF.json",
    "03_官方原版_QwenImage21_10圖參考.json",
}

RECOMMENDED_ENCODERS = {
    "qwen3vl_8b": {
        "id": "qwen3vl_8b",
        "name": "Qwen3-VL 8B (Qwen-Image 2.1 必備編碼器)",
        "filename": "qwen3vl_8b_int8_convrot.safetensors",
        "size_label": "8.71 GB",
        "url": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "dest_dir": r"D:\AI-Models\image\common",
    },
    "qwen25vl_7b": {
        "id": "qwen25vl_7b",
        "name": "Qwen2.5-VL 7B (Qwen-Image-Edit 2511 必備編碼器)",
        "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "size_label": "8.74 GB",
        "url": "https://huggingface.co/Comfy-Org/HunyuanVideo_1.5_repackaged/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "dest_dir": r"D:\AI-Models\image\common",
    },
}

_LOCK = threading.Lock()
_PROC: Optional[subprocess.Popen] = None
_STARTING: bool = False
_GPU_TARGET: str = "cuda0"
_LOGS: deque[str] = deque(maxlen=140)
_LOG_CB: Optional[Callable[[str], None]] = None

_ENC_DL_LOCK = threading.Lock()
_ENC_DL_STATE: dict = {
    "active": False,
    "encoder_id": "",
    "filename": "",
    "progress": 0.0,
    "message": "",
    "error": "",
}


def set_log_callback(cb: Optional[Callable[[str], None]]) -> None:
    global _LOG_CB
    _LOG_CB = cb


def _emit_log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with _LOCK:
        _LOGS.append(line)
    cb = _LOG_CB
    if cb is not None:
        try:
            cb(f"🧩 [ComfyUI] {msg}")
        except Exception:
            pass


def resolve_comfy_root(custom_dir: str = "") -> Path:
    if custom_dir:
        p = Path(custom_dir)
        if p.exists():
            return p
    for cand in DEFAULT_COMFY_DIRS:
        if (cand / "ComfyUI" / "main.py").exists():
            return cand
    return DEFAULT_COMFY_DIRS[0]


def get_workflows_dir(custom_dir: str = "") -> Path:
    root = resolve_comfy_root(custom_dir)
    wf_dir = root / "ComfyUI" / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    return wf_dir


def get_output_dir(custom_dir: str = "") -> Path:
    root = resolve_comfy_root(custom_dir)
    out_dir = root / "ComfyUI" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _detect_tailscale_ipv4() -> str:
    """Return local Tailscale IPv4 (100.64.0.0/10) if active, else empty string."""
    import ipaddress
    cgnat = ipaddress.ip_network("100.64.0.0/10")
    try:
        import psutil  # type: ignore
        for _if_name, addrs in psutil.net_if_addrs().items():
            for a in addrs:
                if getattr(a, "family", None) == 2 and a.address:
                    try:
                        ip = ipaddress.ip_address(a.address)
                        if ip in cgnat:
                            return str(ip)
                    except ValueError:
                        continue
    except Exception:
        pass
    return ""


def _probe_comfy_api(timeout: float = 0.7) -> Optional[dict]:
    try:
        req = urllib.request.Request(f"{COMFY_URL}/api/system_stats", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    return None


def _inspect_workflow_file(path: Path, root_dir: Path) -> dict:
    rel = path.relative_to(root_dir).as_posix()
    st = path.stat()
    wf_format = "unknown"
    node_count = 0
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            if isinstance(data.get("nodes"), list):
                wf_format = "ui_graph"
                node_count = len(data["nodes"])
            elif any(isinstance(v, dict) and "class_type" in v for v in data.values()):
                wf_format = "api_prompt"
                node_count = sum(1 for v in data.values() if isinstance(v, dict) and "class_type" in v)
    except Exception:
        pass
    return {
        "id": rel,
        "filename": path.name,
        "name": path.stem,
        "size_kb": round(st.st_size / 1024.0, 1),
        "updated_at": int(st.st_mtime),
        "is_preset": path.name in PRESET_FILENAMES,
        "format": wf_format,
        "node_count": node_count,
    }


def list_workflows(custom_dir: str = "") -> list[dict]:
    wf_dir = get_workflows_dir(custom_dir)
    items: list[dict] = []
    for p in sorted(wf_dir.rglob("*.json"), key=lambda x: (x.name not in PRESET_FILENAMES, x.name.lower())):
        if not p.is_file():
            continue
        try:
            items.append(_inspect_workflow_file(p, wf_dir))
        except Exception:
            continue
    return items


def _safe_workflow_path(filename: str, custom_dir: str = "") -> Path:
    wf_dir = get_workflows_dir(custom_dir).resolve()
    raw = str(filename or "").strip().replace("\\", "/")
    raw = os.path.basename(raw)
    if not raw:
        raise ValueError("工作流檔名不可為空")
    # Remove unsafe Windows filename chars while keeping Chinese/Unicode
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw).strip(" .")
    if not cleaned:
        raise ValueError("工作流檔名無效")
    if not cleaned.lower().endswith(".json"):
        cleaned += ".json"
    target = (wf_dir / cleaned).resolve()
    if target.parent != wf_dir:
        raise ValueError("不允許的路徑存取")
    return target


def import_workflow(
    filename: str,
    content: str,
    overwrite: bool = True,
    custom_dir: str = "",
) -> dict:
    if not content or not str(content).strip():
        return {"ok": False, "error": "工作流 JSON 內容為空"}
    try:
        parsed = json.loads(content)
    except Exception as exc:
        return {"ok": False, "error": f"JSON 格式無效：{exc}"}
    if not isinstance(parsed, dict):
        return {"ok": False, "error": "工作流 JSON 頂層必須為物件 (dict)"}

    try:
        target = _safe_workflow_path(filename, custom_dir)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    if target.exists() and not overwrite:
        stem = target.stem
        i = 2
        while True:
            cand = target.with_name(f"{stem}_{i}.json")
            if not cand.exists():
                target = cand
                break
            i += 1

    pretty = json.dumps(parsed, ensure_ascii=False, indent=2)
    target.write_text(pretty, encoding="utf-8")
    _emit_log(f"📥 已匯入自訂工作流：{target.name}（已同步至 ComfyUI Workflows 清單）")
    return {
        "ok": True,
        "workflow": _inspect_workflow_file(target, get_workflows_dir(custom_dir)),
        "workflows": list_workflows(custom_dir),
    }


def delete_workflow(filename: str, custom_dir: str = "") -> dict:
    try:
        target = _safe_workflow_path(filename, custom_dir)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.exists():
        return {"ok": False, "error": f"找不到工作流：{target.name}"}
    target.unlink()
    _emit_log(f"🗑️ 已刪除工作流：{target.name}")
    return {"ok": True, "workflows": list_workflows(custom_dir)}


def get_workflow_content(filename: str, custom_dir: str = "") -> dict:
    try:
        target = _safe_workflow_path(filename, custom_dir)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.exists():
        return {"ok": False, "error": f"找不到工作流：{target.name}"}
    return {
        "ok": True,
        "filename": target.name,
        "content": target.read_text(encoding="utf-8", errors="replace"),
    }


def open_workflows_dir(custom_dir: str = "") -> dict:
    wf_dir = get_workflows_dir(custom_dir)
    try:
        if sys.platform == "win32":
            os.startfile(str(wf_dir))
        return {"ok": True, "path": str(wf_dir)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def open_output_dir(custom_dir: str = "") -> dict:
    out_dir = get_output_dir(custom_dir)
    try:
        if sys.platform == "win32":
            os.startfile(str(out_dir))
        return {"ok": True, "path": str(out_dir)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def open_in_browser() -> dict:
    try:
        if sys.platform == "win32":
            chrome_candidates = [
                Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
                Path(os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")),
            ]
            for chrome in chrome_candidates:
                if chrome.exists():
                    subprocess.Popen([str(chrome), "--new-window", COMFY_URL])
                    return {"ok": True, "url": COMFY_URL, "browser": "chrome"}
        webbrowser.open(COMFY_URL)
        return {"ok": True, "url": COMFY_URL, "browser": "default"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def get_encoder_status() -> list[dict]:
    out = []
    with _ENC_DL_LOCK:
        dl = dict(_ENC_DL_STATE)
    for enc in RECOMMENDED_ENCODERS.values():
        dest = Path(enc["dest_dir"]) / enc["filename"]
        installed = dest.exists() and dest.stat().st_size > 100 * 1024 * 1024
        out.append({
            "id": enc["id"],
            "name": enc["name"],
            "filename": enc["filename"],
            "size_label": enc["size_label"],
            "installed": installed,
            "path": str(dest),
            "downloading": bool(dl["active"] and dl["encoder_id"] == enc["id"]),
            "progress": float(dl["progress"]) if dl["encoder_id"] == enc["id"] else (100.0 if installed else 0.0),
            "message": dl["message"] if dl["encoder_id"] == enc["id"] else "",
            "error": dl["error"] if dl["encoder_id"] == enc["id"] else "",
        })
    return out


def start_encoder_download(encoder_id: str) -> dict:
    enc = RECOMMENDED_ENCODERS.get(encoder_id)
    if not enc:
        return {"ok": False, "error": f"未知編碼器 ID：{encoder_id}"}
    dest = Path(enc["dest_dir"]) / enc["filename"]
    if dest.exists() and dest.stat().st_size > 100 * 1024 * 1024:
        return {"ok": True, "already_installed": True, "path": str(dest)}
    with _ENC_DL_LOCK:
        if _ENC_DL_STATE["active"]:
            return {"ok": False, "error": f"已有下載任務進行中：{_ENC_DL_STATE['filename']}"}
        _ENC_DL_STATE.update({
            "active": True,
            "encoder_id": encoder_id,
            "filename": enc["filename"],
            "progress": 0.0,
            "message": f"開始下載 {enc['filename']} ({enc['size_label']})...",
            "error": "",
        })

    def _worker():
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            from core.sd_cpp_backend import _download_file_fast

            def _prog(pct: int, label: str = ""):
                scaled = round(max(0.0, min(99.0, (float(pct) - 8.0) / 72.0 * 100.0)), 1) if pct >= 8 else float(pct)
                with _ENC_DL_LOCK:
                    _ENC_DL_STATE["progress"] = scaled
                    if label:
                        _ENC_DL_STATE["message"] = label

            _emit_log(f"⬇️ 開始高速下載編碼器：{enc['filename']} ({enc['size_label']})")
            _download_file_fast(enc["url"], tmp, tag_label=enc["filename"], on_progress=_prog)
            if dest.exists():
                dest.unlink()
            tmp.replace(dest)
            with _ENC_DL_LOCK:
                _ENC_DL_STATE.update({
                    "active": False,
                    "progress": 100.0,
                    "message": f"已完成：{enc['filename']}",
                    "error": "",
                })
            _emit_log(f"✅ 編碼器下載完成：{dest}")
        except Exception as exc:
            with _ENC_DL_LOCK:
                _ENC_DL_STATE.update({
                    "active": False,
                    "error": str(exc),
                    "message": f"下載失敗：{exc}",
                })
            _emit_log(f"❌ 編碼器下載失敗 ({enc['filename']})：{exc}")

    threading.Thread(target=_worker, name=f"ComfyEncDL-{encoder_id}", daemon=True).start()
    return {"ok": True, "encoder_id": encoder_id}


def start_comfyui(gpu_target: str = "cuda0", custom_dir: str = "") -> dict:
    global _PROC, _STARTING, _GPU_TARGET
    root = resolve_comfy_root(custom_dir)
    py_exe = root / "python_embeded" / "python.exe"
    main_py = root / "ComfyUI" / "main.py"
    if not py_exe.exists() or not main_py.exists():
        return {"ok": False, "error": f"找不到 ComfyUI Portable：{root}"}

    # Already reachable?
    if _probe_comfy_api(timeout=0.5) is not None:
        return {"ok": True, "already_running": True, "url": COMFY_URL}

    with _LOCK:
        if _STARTING:
            return {"ok": True, "starting": True, "url": COMFY_URL}
        if _PROC is not None and _PROC.poll() is None:
            return {"ok": True, "starting": True, "url": COMFY_URL}
        _STARTING = True
        _GPU_TARGET = gpu_target

    ts_ip = _detect_tailscale_ipv4()
    listen_arg = f"{COMFY_HOST},{ts_ip}" if ts_ip else COMFY_HOST

    cmd = [
        str(py_exe),
        "-s",
        str(main_py),
        "--windows-standalone-build",
        "--listen",
        listen_arg,
        "--port",
        str(COMFY_PORT),
        "--enable-cors-header",
        "--enable-manager",
    ]
    if gpu_target == "cuda0":
        cmd += ["--cuda-device", "0"]
    elif gpu_target == "cuda1":
        cmd += ["--cuda-device", "1"]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
    except Exception as exc:
        with _LOCK:
            _STARTING = False
        _emit_log(f"❌ 啟動 ComfyUI 失敗：{exc}")
        return {"ok": False, "error": str(exc)}

    with _LOCK:
        _PROC = proc

    gpu_label = "RTX 5060 Ti (主卡)" if gpu_target == "cuda0" else ("RTX 3060 (副卡)" if gpu_target == "cuda1" else "自動")
    ts_note = f" + Tailscale http://{ts_ip}:{COMFY_PORT}" if ts_ip else ""
    _emit_log(f"🚀 啟動 ComfyUI v0.50.0 ({gpu_label}) -> {COMFY_URL}{ts_note} ...")

    def _reader():
        global _STARTING, _PROC
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                _emit_log(line)
                if "To see the GUI go to:" in line or f":{COMFY_PORT}" in line:
                    with _LOCK:
                        _STARTING = False
        except Exception:
            pass
        finally:
            code = proc.poll()
            with _LOCK:
                if _PROC is proc:
                    _PROC = None
                _STARTING = False
            _emit_log(f"⏹ ComfyUI 已停止 (exit={code})")

    threading.Thread(target=_reader, name="ComfyUI-LogReader", daemon=True).start()
    return {"ok": True, "starting": True, "url": COMFY_URL, "gpu_target": gpu_target}


def stop_comfyui() -> dict:
    global _PROC, _STARTING
    with _LOCK:
        proc = _PROC
        _PROC = None
        _STARTING = False
    if proc is None:
        return {"ok": True, "message": "ComfyUI 目前未由 Studio 啟動"}
    try:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    _emit_log("⏹ 已手動停止 ComfyUI 服務")
    return {"ok": True}


def get_status(custom_dir: str = "") -> dict:
    global _STARTING
    root = resolve_comfy_root(custom_dir)
    installed = (root / "ComfyUI" / "main.py").exists()
    with _LOCK:
        proc_alive = _PROC is not None and _PROC.poll() is None
        starting = _STARTING
        gpu_target = _GPU_TARGET
        logs = list(_LOGS)[-60:]

    stats = _probe_comfy_api(timeout=0.5) if (proc_alive or not starting) else _probe_comfy_api(timeout=0.35)
    ready = stats is not None
    if ready and starting:
        with _LOCK:
            _STARTING = False
            starting = False

    gpu_name = ""
    vram_free_gb = 0.0
    vram_total_gb = 0.0
    if isinstance(stats, dict):
        devs = stats.get("devices") or []
        if devs and isinstance(devs[0], dict):
            gpu_name = str(devs[0].get("name") or "")
            vram_free_gb = round(float(devs[0].get("vram_free") or 0) / (1024 ** 3), 2)
            vram_total_gb = round(float(devs[0].get("vram_total") or 0) / (1024 ** 3), 2)

    ts_ip = _detect_tailscale_ipv4()
    return {
        "installed": installed,
        "root_dir": str(root),
        "workflows_dir": str(get_workflows_dir(custom_dir)) if installed else "",
        "url": COMFY_URL,
        "tailscale_url": f"http://{ts_ip}:{COMFY_PORT}" if ts_ip else "",
        "running": ready or proc_alive,
        "ready": ready,
        "starting": bool(starting and not ready and proc_alive),
        "managed": proc_alive,
        "external": bool(ready and not proc_alive),
        "gpu_target": gpu_target,
        "gpu_name": gpu_name,
        "vram_free_gb": vram_free_gb,
        "vram_total_gb": vram_total_gb,
        "workflows": list_workflows(custom_dir) if installed else [],
        "encoders": get_encoder_status(),
        "logs": logs,
    }
