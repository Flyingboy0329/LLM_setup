"""Standalone local HTTP API bridge for AI Director Studio 2.0 (ZERO dependency on gui/)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser

SIDECAR_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SIDECAR_DIR.parent.parent
for _p in (str(PROJECT_ROOT), str(SIDECAR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from catalog import (
    BUILTIN_PAN_TOOLS,
    CURATED_RECOMMENDATIONS,
    OFFICIAL_MCP_SHOP,
    scan_mcp_tools_folder,
)

PORT = int(os.environ.get("STUDIO_SIDECAR_PORT", "18770"))
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
ENGINE_STATE_FILE = PROJECT_ROOT / ".engine_state.json"

try:
    import psutil
except Exception:
    psutil = None

from core.config_manager import load_settings, save_settings
from core.hardware import (
    calculate_hardware_plan,
    estimate_vram_audit,
    get_nvidia_gpus,
    get_recommended_context_size,
    partition_blackwell_gpus,
)
from core.model_scanner import (
    find_mtp_draft_model,
    resolve_models_root,
    resolve_models_roots,
    scan_basalt_models,
    scan_llama_models,
    scan_lora_adapters,
    scan_mmproj_models,
    scan_strata_models,
)
from core.process_manager import ManagedProcess, spawn_managed_process, terminate_process_tree
from core.server_runner import (
    build_llama_command,
    find_llama_server,
    find_mmproj_model,
    start_managed_llama_server,
)
from core.strata_runner import (
    build_strata_runtime_config,
    build_strata_serve_command,
    find_strata_cli,
    start_strata_server,
    validate_strata_environment,
)
from core.basalt_runner import (
    build_basalt_runtime_config,
    build_basalt_serve_command,
    detect_basalt_has_vision,
    find_basalt_cli,
    find_basalt_cli_for_settings,
    get_basalt_variant_meta,
    get_basalt_variants_info,
    normalize_basalt_variant,
    partition_basalt_gpus,
    start_basalt_server,
    validate_basalt_environment,
)
from core.context_inspector import (
    build_context_options,
    detect_gguf_ple_ngram_tensors,
    detect_llama_max_context,
    detect_strata_max_context,
    format_context_label,
)
from core.model_profiles import (
    format_model_ledger_badge,
    get_model_profile,
    parse_tok_s_from_log,
    record_model_tps,
    update_model_profile,
)
from core.compaction_proxy import CompactionProxyServer
from core.tailscale_remote import RemoteControlServer, get_tailscale_status
from core.agent_guard import AgentGuard
from core.dual_brain_router import DualBrainRouter
from core.dc_bot_manager import DcBotManager
from core import sd_cpp_backend
from core import comfyui_manager
from network.tunnel import NgrokTunnelManager

try:
    from core.magnitude_backend import (
        MAGNITUDE_DEFAULT_PORT,
        build_magnitude_load_command,
        build_magnitude_serve_command,
        estimate_magnitude_tiers,
        find_magnitude_cli,
        get_magnitude_api_base,
        get_magnitude_api_key,
        scan_magnitude_models_fast,
        validate_magnitude_environment,
    )
except Exception:
    MAGNITUDE_DEFAULT_PORT = 10100
    build_magnitude_load_command = None
    build_magnitude_serve_command = None
    estimate_magnitude_tiers = None
    find_magnitude_cli = None
    get_magnitude_api_base = None
    get_magnitude_api_key = None
    scan_magnitude_models_fast = None
    validate_magnitude_environment = None

try:
    from core.cpu_temperature import CpuPackageSensor
except Exception:
    CpuPackageSensor = None

try:
    from core.speed_estimator import estimate_three_engines
except Exception:
    estimate_three_engines = None

try:
    from core.engine_profiles import record_observed_speed as _record_observed_speed
except Exception:
    _record_observed_speed = None

_BASALT_DONE_TPS_RE = re.compile(r"\bs\d+\s+done\b.*?\btg=(\d+)\s+([\d.]+)t/s", re.IGNORECASE)
_STRATA_TPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*tok/s", re.IGNORECASE)

try:
    from core.hf_browser import fetch_hf_repo_tree, is_speed_estimable_file
except Exception:
    fetch_hf_repo_tree = None
    is_speed_estimable_file = None

try:
    from core.engine_installer import (
        detect_engine_statuses,
        detect_engine_statuses_fast,
        install_or_update_engine,
        list_installed_llama_versions,
    )
except Exception:
    detect_engine_statuses = None
    detect_engine_statuses_fast = None
    install_or_update_engine = None
    list_installed_llama_versions = None

try:
    from core.push_channels import fetch_telegram_chat_id, send_push_message
except Exception:
    send_push_message = None
    fetch_telegram_chat_id = None

try:
    from core.scheduled_agent import (
        dispatch_task_notifications,
        execute_task_with_nanobot_or_local,
        is_task_due,
        load_schedule_store,
        save_schedule_store,
    )
except Exception:
    execute_task_with_nanobot_or_local = None
    dispatch_task_notifications = None
    is_task_due = None
    load_schedule_store = None
    save_schedule_store = None

try:
    import llm_setup_rust as _rust_ext  # type: ignore
except Exception:
    _rust_ext = None


_EVENT_LOGS: list[str] = [
    f"[{time.strftime('%H:%M:%S')}] ⚡ [系統核心] AI Director Studio 2.0 完全體工作站已就緒（獨立於舊 gui/）。",
]
_LOG_LOCK = threading.Lock()

# Fast in-memory caches
_CACHE_LOCK = threading.Lock()
_HW_CACHE: dict = {"data": None, "ts": 0.0}
_MODEL_CACHE: dict = {"data": None, "ts": 0.0}
_CPU_SENSOR = CpuPackageSensor() if (sys.platform == "win32" and CpuPackageSensor) else None
_CPU_TEMP_CACHE = {"value": None, "ts": 0.0}

# Background HF Download state
_SETTINGS_LOCK = threading.Lock()
_DL_LOCK = threading.Lock()
_DL_STATE: dict = {
    "active": False,
    "repo_id": "",
    "filename": "",
    "percent": 0.0,
    "done_mb": 0.0,
    "total_mb": 0.0,
    "speed_mb_s": 0.0,
    "status": "idle",
    "error": "",
    "proc": None,
}

# Managed Engine Processes & Compaction Proxy
_TOGGLE_OP_LOCK = threading.Lock()
_ENG_LOCK = threading.Lock()
_ENG_PROCS: dict[str, ManagedProcess | None] = {
    "llama": None,
    "strata": None,
    "magnitude": None,
    "basalt": None,
}
_ENG_CLEANUP: dict[str, list[Path]] = {
    "llama": [],
    "strata": [],
    "magnitude": [],
    "basalt": [],
}
_ENG_RUNTIME: dict = {
    "active_backend": None,
    "active_port": 8080,
    "active_model": "",
    "active_model_id": "",
    "active_n_slot": 1,
    "proxy": None,
    "manual_stop": False,
    "auto_restart_count": 0,
    "last_start_body": None,
    "mag_load_event": None,
}

# Per-engine install/update progress
_INST_LOCK = threading.Lock()
_INST_PROGRESS: dict[str, dict] = {}

# Real Ngrok, Local MCP Server, and Tailscale Remote Control Server
_NGROK_MANAGER = NgrokTunnelManager()
_NGROK_PUBLIC_URL = ""
_NGROK_ERR = ""

_MCP_LOCK = threading.Lock()
_MCP_STATE: dict = {
    "proc": None,
    "port": 8765,
    "running": False,
}
_CU_MCP_LOCK = threading.Lock()
_CU_MCP_STATE: dict = {"proc": None, "running": False, "port": 8776}
_CAM_MCP_LOCK = threading.Lock()
_CAM_MCP_STATE: dict = {"proc": None, "running": False, "port": 8777}
_NOVA_UPSTREAM_LOCK = threading.Lock()
_NOVA_UPSTREAM_PROCS: dict = {"hermes": None, "opensky": None}
_NOVA_UPSTREAM_STARTING: set[str] = set()
_WSL_HOST_IP_CACHE: dict = {"ip": "", "ts": 0.0}
_AGENT_GUARD: AgentGuard | None = None
_DUAL_ROUTER: DualBrainRouter | None = None
_DC_BOT_MANAGER: DcBotManager | None = None
_HTTP_SERVER: ThreadingHTTPServer | None = None
MAX_POST_BODY_BYTES = 16 * 1024 * 1024
MAX_MEDIA_POST_BODY_BYTES = 64 * 1024 * 1024
NOVA_CHAT_HISTORY_FILE = PROJECT_ROOT / "runtime" / "nova_chat_history.json"
_NOVA_CHAT_LOCK = threading.RLock()
_MEDIA_MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".webm": "video/webm",
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
}
_WEEKDAY_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

_NOVA_TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "tool_generate_image",
            "description": "使用本機 stable-diffusion.cpp (sd-cli.exe) 生成圖片並存入作品牆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "英文或中文繪圖提示詞，越具體越好"},
                    "negative_prompt": {"type": "string", "description": "負向提示詞（可省略）"},
                    "model_id": {"type": "string", "description": "指定模型 ID（可省略，預設 Z-Image Turbo）"},
                    "width": {"type": "integer", "description": "圖片寬度（可省略）"},
                    "height": {"type": "integer", "description": "圖片高度（可省略）"},
                    "steps": {"type": "integer", "description": "取樣步數（可省略）"},
                    "cfg_scale": {"type": "number", "description": "CFG 引導係數（可省略）"},
                    "seed": {"type": "integer", "description": "隨機種子，-1 代表隨機"},
                    "gpu_target": {"type": "string", "enum": ["cuda1", "cuda0", "auto"], "description": "預設 cuda1（副卡不卡主卡）"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_generate_video",
            "description": "使用本機 stable-diffusion.cpp (sd-cli.exe) 生成短影片 (.webm) 並存入作品牆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "影片描述提示詞"},
                    "negative_prompt": {"type": "string", "description": "負向提示詞（可省略）"},
                    "model_id": {"type": "string", "description": "指定影片模型 ID（可省略，預設 MiniMax-H3-Video）"},
                    "width": {"type": "integer", "description": "影片寬度（可省略）"},
                    "height": {"type": "integer", "description": "影片高度（可省略）"},
                    "steps": {"type": "integer", "description": "取樣步數（可省略）"},
                    "fps": {"type": "integer", "description": "每秒幀數（可省略，預設 24）"},
                    "duration_s": {"type": "number", "description": "影片秒數（可省略，預設 2）"},
                    "seed": {"type": "integer", "description": "隨機種子，-1 代表隨機"},
                    "gpu_target": {"type": "string", "enum": ["cuda1", "cuda0", "auto"], "description": "預設 cuda1"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_web_search",
            "description": "即時多源聯網搜尋（Google News RSS / Bing RSS / Wikipedia）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜尋關鍵字"},
                    "max_results": {"type": "integer", "description": "最多回傳筆數，預設 5"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_get_stock",
            "description": "查詢台股（例: 2330.TW）或美股（例: NVDA）即時股價與財務指標。",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "股票代碼，例如 2330.TW 或 NVDA"},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_system_telemetry",
            "description": "讀取本機 CPU/RAM、雙卡 RTX 顯存溫度與目前作用中推論後端狀態。",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]


def _load_nova_chat_history() -> list[dict]:
    with _NOVA_CHAT_LOCK:
        if not NOVA_CHAT_HISTORY_FILE.is_file():
            return []
        try:
            data = json.loads(NOVA_CHAT_HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [m for m in data if isinstance(m, dict)]
        except Exception:
            pass
        return []


def _save_nova_chat_history(messages: list[dict]) -> None:
    trimmed = messages[-200:]
    with _NOVA_CHAT_LOCK:
        NOVA_CHAT_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = NOVA_CHAT_HISTORY_FILE.with_name(f".{NOVA_CHAT_HISTORY_FILE.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(trimmed, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, NOVA_CHAT_HISTORY_FILE)


def _clear_nova_chat_history() -> dict:
    with _NOVA_CHAT_LOCK:
        NOVA_CHAT_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = NOVA_CHAT_HISTORY_FILE.with_name(f".{NOVA_CHAT_HISTORY_FILE.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text("[]", encoding="utf-8")
        os.replace(tmp, NOVA_CHAT_HISTORY_FILE)
    return {"ok": True, "messages": []}


def _build_nova_system_prompt(guard: AgentGuard) -> str:
    soul_path = PROJECT_ROOT / "runtime" / "nova_bridge" / "SOUL.md"
    soul_text = ""
    if soul_path.is_file():
        try:
            soul_text = soul_path.read_text(encoding="utf-8").strip()
        except Exception:
            soul_text = ""
    if not soul_text:
        persona = (guard.get_config() or {}).get("persona") or {}
        soul_text = str(persona.get("soul_prompt") or "你是 Nova，常駐在阿潘電腦裡的專屬戰友。講話自然口語、有主見、禁用客服腔。")
    now = datetime.now()
    date_line = f"{now.strftime('%Y-%m-%d')}（{_WEEKDAY_ZH[now.weekday()]}）"
    return (
        f"{soul_text}\n\n"
        f"## 系統上下文\n"
        f"- 台灣今日日期：{date_line}\n"
        f"- 你現在可以直接呼叫工具幫阿潘：\n"
        f"  1. `tool_generate_image`：用本機 SD.cpp 畫圖（建議把 prompt 轉成高品質英文細節描述，預設 cuda1 副卡不卡主卡）。\n"
        f"  2. `tool_generate_video`：用本機 SD.cpp 生成短影片 (.webm)。\n"
        f"  3. `tool_web_search`：即時聯網搜尋最新資訊。\n"
        f"  4. `tool_get_stock`：查詢台美股即時行情與基本面。\n"
        f"  5. `tool_system_telemetry`：讀取 CPU/RAM、雙卡 GPU 顯存溫度與引擎狀態。\n"
        f"- 呼叫完生圖或生片工具後，直接自然回覆結果即可，前端會自動渲染圖片/影片卡片。"
    )


def _exec_nova_tool(name: str, args: dict) -> tuple[dict, Optional[dict]]:
    """Execute one Nova tool call. Returns (result_dict, optional_media_item)."""
    t0 = time.monotonic()
    try:
        if name == "tool_generate_image":
            res = sd_cpp_backend.generate_sync(
                {
                    "kind": "image",
                    "prompt": str(args.get("prompt") or ""),
                    "negative_prompt": str(args.get("negative_prompt") or ""),
                    "model_id": str(args.get("model_id") or ""),
                    "width": args.get("width"),
                    "height": args.get("height"),
                    "steps": args.get("steps"),
                    "cfg_scale": args.get("cfg_scale"),
                    "seed": args.get("seed", -1),
                    "gpu_target": str(args.get("gpu_target") or "cuda1"),
                },
                timeout_s=600,
            )
            media_item = None
            if res.get("ok"):
                media_item = {
                    "kind": "image",
                    "url": res.get("url", ""),
                    "filename": res.get("filename", ""),
                    "prompt": str(args.get("prompt") or ""),
                    "model_name": res.get("model_name", ""),
                    "secs": res.get("secs", 0),
                }
            return {
                "ok": bool(res.get("ok")),
                "filename": res.get("filename", ""),
                "url": res.get("url", ""),
                "model_name": res.get("model_name", ""),
                "secs": res.get("secs", round(time.monotonic() - t0, 2)),
                **({"error": res.get("error")} if not res.get("ok") else {}),
            }, media_item

        if name == "tool_generate_video":
            res = sd_cpp_backend.generate_sync(
                {
                    "kind": "video",
                    "prompt": str(args.get("prompt") or ""),
                    "negative_prompt": str(args.get("negative_prompt") or ""),
                    "model_id": str(args.get("model_id") or ""),
                    "width": args.get("width"),
                    "height": args.get("height"),
                    "steps": args.get("steps"),
                    "fps": args.get("fps"),
                    "duration_s": args.get("duration_s"),
                    "seed": args.get("seed", -1),
                    "gpu_target": str(args.get("gpu_target") or "cuda1"),
                },
                timeout_s=900,
            )
            media_item = None
            if res.get("ok"):
                media_item = {
                    "kind": "video",
                    "url": res.get("url", ""),
                    "filename": res.get("filename", ""),
                    "prompt": str(args.get("prompt") or ""),
                    "model_name": res.get("model_name", ""),
                    "secs": res.get("secs", 0),
                }
            return {
                "ok": bool(res.get("ok")),
                "filename": res.get("filename", ""),
                "url": res.get("url", ""),
                "model_name": res.get("model_name", ""),
                "secs": res.get("secs", round(time.monotonic() - t0, 2)),
                **({"error": res.get("error")} if not res.get("ok") else {}),
            }, media_item

        if name == "tool_web_search":
            from tools.system_tools import unified_web_search
            out = unified_web_search(str(args.get("query") or ""), max_results=int(args.get("max_results") or 5))
            return {"ok": True, "result": out, "secs": round(time.monotonic() - t0, 2)}, None

        if name == "tool_get_stock":
            from tools.system_tools import get_stock_financials
            out = get_stock_financials(str(args.get("ticker") or ""))
            return {"ok": True, "result": out, "secs": round(time.monotonic() - t0, 2)}, None

        if name == "tool_system_telemetry":
            from tools.system_tools import get_system_telemetry
            out = get_system_telemetry()
            return {"ok": True, "result": out, "secs": round(time.monotonic() - t0, 2)}, None

        return {"ok": False, "error": f"Unknown tool: {name}", "secs": round(time.monotonic() - t0, 2)}, None
    except Exception as exc:
        return {"ok": False, "error": str(exc), "secs": round(time.monotonic() - t0, 2)}, None


def _post_router_chat(endpoint: str, payload: dict, timeout_s: int = 180) -> tuple[int, dict, str]:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer sk-local-nova",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), ""
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except Exception:
            data = {}
        return exc.code, data, raw
    except Exception as exc:
        return 0, {}, str(exc)


def _handle_nova_chat(message: str) -> dict:
    user_text = str(message or "").strip()
    if not user_text:
        return {
            "ok": False,
            "reply": "",
            "route_used": "",
            "media": [],
            "tool_events": [],
            "messages": _load_nova_chat_history(),
            "error": "訊息不可為空",
        }

    guard, router = _ensure_agent_shield()
    if not router.is_running:
        started = router.start()
        if not started:
            return {
                "ok": False,
                "reply": "",
                "route_used": "",
                "media": [],
                "tool_events": [],
                "messages": _load_nova_chat_history(),
                "error": "無法啟動 Nova 雙腦路由 (:18780)",
            }
    status_before = router.get_status()
    endpoint = str(status_before.get("endpoint") or "http://127.0.0.1:18780/v1")
    before_routes = status_before.get("recent_routes") or []
    before_marker = before_routes[0] if before_routes else None

    history = _load_nova_chat_history()
    user_entry = {
        "role": "user",
        "content": user_text,
        "ts": datetime.now().isoformat(timespec="seconds"),
    }
    history.append(user_entry)

    # Build OpenAI messages window (last 20 turns + system prompt)
    llm_messages: list[dict] = [{"role": "system", "content": _build_nova_system_prompt(guard)}]
    for m in history[-20:]:
        role = str(m.get("role") or "")
        if role in ("user", "assistant"):
            llm_messages.append({"role": role, "content": str(m.get("content") or "")})

    media_collected: list[dict] = []
    tool_events: list[dict] = []
    reply_text = ""
    error_msg = ""
    use_tools = True

    for _round in range(4):
        payload: dict = {
            "model": "dual-brain-auto",
            "messages": llm_messages,
            "temperature": 0.7,
        }
        if use_tools:
            payload["tools"] = _NOVA_TOOL_SCHEMAS
            payload["tool_choice"] = "auto"

        code, data, raw_err = _post_router_chat(endpoint, payload, timeout_s=180)
        if code == 400 and use_tools:
            # Auto-downgrade models/endpoints that do not support OpenAI function calling
            use_tools = False
            push_log("ℹ️ [Nova 對話] 當前模型不支援 Function Calling，自動降級為純對話模式重試")
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            code, data, raw_err = _post_router_chat(endpoint, payload, timeout_s=180)

        if code < 200 or code >= 300:
            err_detail = ""
            if isinstance(data, dict):
                err_obj = data.get("error")
                err_detail = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj or "")
            error_msg = err_detail or raw_err or f"HTTP {code}"
            break

        choices = data.get("choices") or []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        msg = first.get("message") if isinstance(first.get("message"), dict) else {}
        tool_calls = msg.get("tool_calls") or []

        if tool_calls and isinstance(tool_calls, list):
            llm_messages.append({
                "role": "assistant",
                "content": msg.get("content") or "",
                "tool_calls": tool_calls,
            })
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    fn_args = {}
                result_dict, media_item = _exec_nova_tool(fn_name, fn_args)
                if media_item is not None:
                    media_collected.append(media_item)
                summary = (
                    f"{fn_name}: {result_dict.get('filename') or ('OK' if result_dict.get('ok') else result_dict.get('error', 'ERR'))}"
                )
                tool_events.append({
                    "name": fn_name,
                    "args": fn_args,
                    "ok": bool(result_dict.get("ok")),
                    "summary": summary,
                    "secs": result_dict.get("secs", 0),
                })
                llm_messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": json.dumps(result_dict, ensure_ascii=False),
                })
            continue

        reply_text = str(msg.get("content") or "").strip()
        break

    if not reply_text and media_collected and not error_msg:
        reply_text = f"搞定！已幫你生出 {len(media_collected)} 個成品，直接看下方預覽。"

    status_after = router.get_status()
    after_routes = status_after.get("recent_routes") or []
    route_used = "dual-brain"
    if after_routes and after_routes[0] != before_marker:
        r0 = after_routes[0]
        route_used = str(r0.get("route") or r0.get("provider") or "dual-brain")
        if r0.get("model"):
            route_used = f"{route_used} ({r0['model']})"

    if error_msg and not reply_text:
        return {
            "ok": False,
            "reply": "",
            "route_used": route_used,
            "media": media_collected,
            "tool_events": tool_events,
            "messages": history[:-1],
            "error": error_msg,
        }

    assistant_entry = {
        "role": "assistant",
        "content": reply_text,
        "route_used": route_used,
        "media": media_collected,
        "tool_events": tool_events,
        "ts": datetime.now().isoformat(timespec="seconds"),
    }
    history.append(assistant_entry)
    _save_nova_chat_history(history)
    return {
        "ok": True,
        "reply": reply_text,
        "route_used": route_used,
        "media": media_collected,
        "tool_events": tool_events,
        "messages": history,
        "error": "",
    }


def _close_proc_pipes(proc) -> None:
    if proc is None:
        return
    p = proc.popen if isinstance(proc, ManagedProcess) else proc
    for stream in (getattr(p, "stdin", None), getattr(p, "stdout", None), getattr(p, "stderr", None)):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _stop_proc_cleanly(proc, graceful_timeout_s: float = 1.5) -> None:
    if proc is None:
        return
    try:
        if isinstance(proc, ManagedProcess):
            terminate_process_tree(proc, graceful_timeout_s=graceful_timeout_s)
        else:
            pid = getattr(proc, "pid", None)
            if pid:
                terminate_process_tree(None, pid=pid, graceful_timeout_s=graceful_timeout_s)
            _close_proc_pipes(proc)
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
    except Exception:
        _close_proc_pipes(proc)


def _is_port_available(port: int, host: str = "127.0.0.1") -> bool:
    p = int(port)
    if p <= 0 or p > 65535:
        return False
    addrs = ("127.0.0.1", "0.0.0.0") if host in ("127.0.0.1", "0.0.0.0", "") else (host,)
    for addr in addrs:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                except OSError:
                    pass
            try:
                s.bind((addr, p))
            except OSError:
                return False
    return True


def _start_pipe_drain_thread(proc, label: str, lock: threading.Lock, state: dict, key: str = "proc") -> None:
    def _drain() -> None:
        stdout = getattr(proc, "stdout", None)
        try:
            if stdout is not None:
                for ln in iter(stdout.readline, ""):
                    s = ln.strip()
                    if s:
                        push_log(f"[{label}] {s[:240]}")
                    if proc.poll() is not None:
                        break
        except Exception:
            pass
        finally:
            _close_proc_pipes(proc)
            with lock:
                if state.get(key) is proc:
                    state[key] = None
                    if "running" in state:
                        state["running"] = False

    threading.Thread(target=_drain, name=f"Drain-{label}", daemon=True).start()


def _resolve_wsl2_host_ip(distro: str = "Ubuntu", force: bool = False) -> str:
    """Resolve the Windows host gateway IP reachable from WSL2 NAT (e.g., 172.24.80.1)."""
    if sys.platform != "win32":
        return "127.0.0.1"
    now = time.monotonic()
    if not force and _WSL_HOST_IP_CACHE["ts"] > 0 and (now - _WSL_HOST_IP_CACHE["ts"]) < 30.0:
        return str(_WSL_HOST_IP_CACHE["ip"] or "")
    ip = ""
    if shutil.which("wsl"):
        try:
            res = subprocess.run(
                ["wsl", "-d", distro, "--", "ip", "route", "show", "default"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4.0,
                creationflags=CREATE_NO_WINDOW,
            )
            if res.returncode == 0:
                m = re.search(r"\bdefault\s+via\s+(\d+\.\d+\.\d+\.\d+)\b", res.stdout or "")
                if m:
                    ip = m.group(1)
        except Exception:
            ip = ""
    _WSL_HOST_IP_CACHE["ip"] = ip
    _WSL_HOST_IP_CACHE["ts"] = time.monotonic()
    return ip


def _is_hermes_wsl2() -> bool:
    if sys.platform != "win32":
        return False
    hermes_info = (_get_nova_upstream_cached(force=False).get("hermes") or {})
    h_path = str(hermes_info.get("path") or "")
    if h_path.startswith("WSL2"):
        return True
    if not h_path and shutil.which("wsl"):
        return True
    return False


def _nova_service_bind_host() -> str:
    """Choose bind host for DualBrainRouter & Nova MCP servers so WSL2 NAT can connect."""
    try:
        cfg = load_settings()
    except Exception:
        cfg = {}
    explicit = str(cfg.get("nova_bind_host") or "").strip()
    if explicit:
        return explicit
    if cfg.get("lan_access") or cfg.get("allow_lan_bind"):
        return "0.0.0.0"
    if _is_hermes_wsl2() and _resolve_wsl2_host_ip():
        return "0.0.0.0"
    return "127.0.0.1"


def _sync_wsl2_hermes_profile(soul_md: str, hermes_yaml: str, distro: str = "Ubuntu") -> tuple[bool, str]:
    """Write config.yaml & SOUL.md into WSL2 ~/.hermes/profiles/nova/ without touching default profile."""
    if sys.platform != "win32" or not shutil.which("wsl"):
        return False, ""
    try:
        cfg_b64 = base64.b64encode(hermes_yaml.encode("utf-8")).decode("ascii")
        soul_b64 = base64.b64encode(soul_md.encode("utf-8")).decode("ascii")
        script = (
            'set -e; '
            'PDIR="$HOME/.hermes/profiles/nova"; '
            'mkdir -p "$PDIR"; '
            f'printf "%s" "{cfg_b64}" | base64 -d > "$PDIR/config.yaml"; '
            f'printf "%s" "{soul_b64}" | base64 -d > "$PDIR/SOUL.md"; '
            'printf "%s" "$PDIR"'
        )
        res = subprocess.run(
            ["wsl", "-d", distro, "--", "bash", "-lc", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=6.0,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            return True, (res.stdout or "").strip() or "~/.hermes/profiles/nova"
        push_log(f"⚠️ [Hermes WSL2] 同步 ~/.hermes/profiles/nova 失敗：{(res.stderr or res.stdout or '').strip()[:160]}")
        return False, ""
    except Exception as exc:
        push_log(f"⚠️ [Hermes WSL2] 同步 profile 異常：{exc}")
        return False, ""


def _get_nova_upstream_running() -> dict:
    with _NOVA_UPSTREAM_LOCK:
        out = {}
        for k, p in _NOVA_UPSTREAM_PROCS.items():
            alive = p is not None and p.poll() is None
            if not alive and p is not None:
                _NOVA_UPSTREAM_PROCS[k] = None
            out[k] = alive
        return out


def _opensky_preferences_path() -> Path | None:
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        return (Path(appdata) / "Opensky" / "preferences.json") if appdata else None
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Opensky" / "preferences.json"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "Opensky" / "preferences.json"


def _sync_opensky_preferences(router_port: int) -> tuple[bool, str]:
    """Ensure OpenSky preferences.json points customBaseUrl at the local Dual-Brain Router."""
    pref_path = _opensky_preferences_path()
    if pref_path is None:
        return False, ""
    target_url = f"http://127.0.0.1:{int(router_port)}/v1"
    try:
        data: dict = {}
        if pref_path.is_file():
            raw = json.loads(pref_path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                data = raw
        data["provider"] = "custom"
        data["customBaseUrl"] = target_url
        models = data.get("models") if isinstance(data.get("models"), dict) else {}
        models.setdefault("custom", "dual-brain-auto")
        data["models"] = models

        pref_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = pref_path.with_suffix(f".json.{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, pref_path)
        return True, str(pref_path)
    except Exception as exc:
        push_log(f"⚠️ [OpenSky] 同步 preferences.json 失敗：{exc}")
        return False, ""


def _sync_nova_bridge_configs() -> dict:
    """Generate Hermes v1.0.7+ compatible external config bridges (provider: custom, model.default, SOUL.md) & sync WSL2 profile."""
    guard, router = _ensure_agent_shield()
    cfg = guard.get_config()
    persona = cfg.get("persona") or {}
    bridge_dir = PROJECT_ROOT / "runtime" / "nova_bridge"
    bridge_dir.mkdir(parents=True, exist_ok=True)

    is_wsl2 = _is_hermes_wsl2()
    wsl_ip = _resolve_wsl2_host_ip() if is_wsl2 else ""
    bridge_host = wsl_ip if (is_wsl2 and wsl_ip) else "127.0.0.1"

    router_port = int(getattr(router, "port", 18780) or 18780)
    cu_port = int(_CU_MCP_STATE.get("port") or 8776)
    cam_port = int(_CAM_MCP_STATE.get("port") or 8777)
    pan_port = int(_MCP_STATE.get("port") or 8765)

    router_ep = f"http://{bridge_host}:{router_port}/v1"
    cu_ep = f"http://{bridge_host}:{cu_port}/mcp"
    cam_ep = f"http://{bridge_host}:{cam_port}/mcp"
    pan_ep = f"http://{bridge_host}:{pan_port}/mcp"

    char_name = str(persona.get("name") or "Nova").strip()
    callname = str(persona.get("user_callname") or "阿潘").strip()
    soul_text = str(persona.get("soul_prompt") or "").strip()

    soul_md = (
        f"# SOUL — {char_name}\n\n"
        f"- 角色名稱：{char_name}\n"
        f"- 對使用者稱呼：{callname}\n"
        f"- 互動風格：{persona.get('style_preset', 'comrade')}\n"
        f"- 喚醒詞：{persona.get('wake_word', 'Hey Nova')}\n\n"
        f"## 核心人格與相處準則\n{soul_text}\n"
    )
    # Hermes v1.0.7+: provider=custom (chat_completions), model.default, $HERMES_HOME/SOUL.md
    hermes_yaml = (
        f"# {char_name} Zero-Fork External Bridge Config for NousResearch/hermes-agent v1.0.7+\n"
        "model:\n"
        "  provider: custom\n"
        "  default: dual-brain-auto\n"
        f"  base_url: {router_ep}\n"
        "  api_key: nova-dual-brain\n\n"
        "mcp_servers:\n"
        "  camera-watch:\n"
        f"    url: {cam_ep}\n"
        "  windows-computer-use:\n"
        f"    url: {cu_ep}\n"
        "  pan-tools:\n"
        f"    url: {pan_ep}\n"
    )
    s_path = bridge_dir / "SOUL.md"
    h_path = bridge_dir / "hermes_nova_config.yaml"
    c_path = bridge_dir / "config.yaml"
    s_path.write_text(soul_md, encoding="utf-8")
    h_path.write_text(hermes_yaml, encoding="utf-8")
    c_path.write_text(hermes_yaml, encoding="utf-8")

    wsl2_synced = False
    wsl2_profile_dir = ""
    if is_wsl2:
        wsl2_synced, wsl2_profile_dir = _sync_wsl2_hermes_profile(soul_md, hermes_yaml)
    opensky_synced, opensky_pref_path = _sync_opensky_preferences(router_port)

    push_log(
        f"🔗 [{char_name} 橋接] 已同步 SOUL.md 與 Hermes v1.0.7 設定"
        f"（host={bridge_host}, WSL2 profile={'已同步 ' + wsl2_profile_dir if wsl2_synced else '本地'}"
        f", OpenSky={'已對接 ' + router_ep if opensky_synced else '未同步'}）"
    )
    return {
        "ok": True,
        "bridge_dir": str(bridge_dir),
        "soul_file": str(s_path),
        "hermes_config": str(h_path),
        "bridge_host": bridge_host,
        "wsl2_synced": wsl2_synced,
        "wsl2_profile_dir": wsl2_profile_dir,
        "opensky_synced": opensky_synced,
        "opensky_preferences": opensky_pref_path,
    }


def _toggle_nova_master() -> dict:
    """Non-blocking one-click master launch/stop for Nova (Router + Hermes + OpenSky + camera_watch MCP)."""
    _, router = _ensure_agent_shield()
    running = _get_nova_upstream_running()
    cam_running = _get_cam_mcp_status()["running"]
    any_up = bool(running.get("hermes") or running.get("opensky") or cam_running)
    if any_up:
        for k in ("hermes", "opensky"):
            if running.get(k):
                _toggle_nova_upstream(k)
        if cam_running:
            _toggle_cam_mcp()
        return {"ok": True, "action": "stopped", "shield": _get_agent_shield_payload()}

    if not router.is_running:
        router.start()
    if not cam_running:
        _toggle_cam_mcp()
    up_map = _get_nova_upstream_cached(force=False)
    started: list[str] = ["camera_watch"]
    errors: list[str] = []
    for k in ("hermes", "opensky"):
        is_inst = bool((up_map.get(k) or {}).get("installed"))
        if not is_inst and k == "opensky":
            is_inst = (PROJECT_ROOT / "engines" / "opensky" / ".git").exists()
        if is_inst:
            r = _toggle_nova_upstream(k)
            if r.get("ok"):
                started.append(k)
            elif r.get("error"):
                errors.append(f"{k}: {r['error']}")
    return {
        "ok": True,
        "action": "started",
        "started": started,
        "errors": errors,
        "shield": _get_agent_shield_payload(),
    }


def _toggle_nova_upstream(target: str) -> dict:
    t = str(target or "").strip().lower()
    if t not in ("hermes", "opensky"):
        return {"ok": False, "error": f"不支援的目標：{t}"}
    with _NOVA_UPSTREAM_LOCK:
        existing = _NOVA_UPSTREAM_PROCS.get(t)
        if existing is not None and existing.poll() is None:
            _NOVA_UPSTREAM_PROCS[t] = None
            _NOVA_UPSTREAM_STARTING.discard(t)
            threading.Thread(
                target=lambda p=existing: _stop_proc_cleanly(p, graceful_timeout_s=1.5),
                daemon=True,
            ).start()
            push_log(f"🛑 [Nova] 正在背景停止 {t} 進程...")
            return {"ok": True, "action": "stopping", "running": _get_nova_upstream_running()}
        if t in _NOVA_UPSTREAM_STARTING:
            return {"ok": False, "error": f"{t} 正在啟動中，請稍候再試"}
        _NOVA_UPSTREAM_STARTING.add(t)

    up_map = _get_nova_upstream_cached(force=False)
    eng = up_map.get(t) or {}
    if not eng.get("installed"):
        if t == "opensky" and (PROJECT_ROOT / "engines" / "opensky" / ".git").exists():
            eng = {"installed": True, "path": str(PROJECT_ROOT / "engines" / "opensky")}
        else:
            with _NOVA_UPSTREAM_LOCK:
                _NOVA_UPSTREAM_STARTING.discard(t)
            return {"ok": False, "error": f"{t} 尚未安裝，請先點「一鍵安裝」"}

    def _spawn_worker() -> None:
        try:
            _, router = _ensure_agent_shield()
            if not router.is_running:
                router.start()
            sync_res = _sync_nova_bridge_configs()
            router_port = int(getattr(router, "port", 18780) or 18780)
            if t == "hermes":
                h_path = str(eng.get("path") or "")
                use_wsl = h_path.startswith("WSL2") or (sys.platform == "win32" and not h_path and bool(shutil.which("wsl")))
                if use_wsl:
                    cmd = [
                        "wsl", "-d", "Ubuntu", "--", "bash", "-lc",
                        'export PATH="$HOME/.local/bin:$PATH"; '
                        'export HERMES_HOME="$HOME/.hermes/profiles/nova"; '
                        'exec hermes gateway run --replace --accept-hooks',
                    ]
                    env = None
                else:
                    cmd = [h_path or "hermes", "gateway", "run", "--replace", "--accept-hooks"]
                    env = os.environ.copy()
                    env["HERMES_HOME"] = str(PROJECT_ROOT / "runtime" / "nova_bridge")
                proc = spawn_managed_process(
                    cmd,
                    env=env,
                    below_normal_priority=False,
                    backend="hermes",
                    model_name="hermes-gateway",
                )
            else:
                os_dir = PROJECT_ROOT / "engines" / "opensky"
                _sync_opensky_preferences(router_port)
                npm_exe = shutil.which("npm") or shutil.which("npm.cmd")
                cmd = [npm_exe, "start"] if npm_exe else ["powershell", "-NoProfile", "-Command", "npm start"]
                env = os.environ.copy()
                env["OPENSKY_CUSTOM_BASE_URL"] = f"http://127.0.0.1:{router_port}/v1"
                env["OPENSKY_CUSTOM_API_KEY"] = "nova-dual-brain"
                push_log(f"👁️ [OpenSky] 已對接雙腦 Router http://127.0.0.1:{router_port}/v1（提示：螢幕/鏡頭分析請搭配 Vision 模型）")
                proc = spawn_managed_process(
                    cmd,
                    cwd=os_dir,
                    env=env,
                    below_normal_priority=False,
                    backend="opensky",
                    model_name="opensky",
                )
            with _NOVA_UPSTREAM_LOCK:
                _NOVA_UPSTREAM_PROCS[t] = proc
                _NOVA_UPSTREAM_STARTING.discard(t)

            _start_pipe_drain_thread(proc, t, _NOVA_UPSTREAM_LOCK, _NOVA_UPSTREAM_PROCS, key=t)
            bridge_host = sync_res.get("bridge_host") or "127.0.0.1"
            push_log(f"🚀 [Nova] 已於背景啟動 {t}（雙腦 Router http://{bridge_host}:{router_port}/v1）")
        except Exception as exc:
            with _NOVA_UPSTREAM_LOCK:
                _NOVA_UPSTREAM_STARTING.discard(t)
            push_log(f"❌ [Nova] 啟動 {t} 失敗：{exc}")

    threading.Thread(target=_spawn_worker, name=f"NovaSpawn-{t}", daemon=True).start()
    return {"ok": True, "action": "starting", "running": _get_nova_upstream_running()}


def _dc_bot_mcp_url_provider(ensure: bool = False) -> str:
    if ensure:
        return str(ensure_mcp_running() or "")
    with _MCP_LOCK:
        p = _MCP_STATE.get("proc")
        running = bool(_MCP_STATE.get("running")) and p is not None and p.poll() is None
        if running:
            return f"http://127.0.0.1:{_MCP_STATE['port']}/mcp"
    return ""


def _ensure_dc_bot_manager() -> DcBotManager:
    global _DC_BOT_MANAGER
    if _DC_BOT_MANAGER is None:
        _DC_BOT_MANAGER = DcBotManager(
            log_cb=push_log,
            mcp_url_provider=_dc_bot_mcp_url_provider,
        )
    return _DC_BOT_MANAGER


def _ensure_agent_shield() -> tuple[AgentGuard, DualBrainRouter]:
    global _AGENT_GUARD, _DUAL_ROUTER
    if _AGENT_GUARD is None:
        _AGENT_GUARD = AgentGuard(log_cb=push_log)
    if _DUAL_ROUTER is None:
        rcfg = _AGENT_GUARD.get_config().get("router") or {}
        bind_host = _nova_service_bind_host()
        _DUAL_ROUTER = DualBrainRouter(
            _AGENT_GUARD,
            host=bind_host,
            port=int(rcfg.get("port") or 18780),
            log_cb=push_log,
        )
    return _AGENT_GUARD, _DUAL_ROUTER


def _get_cu_mcp_status() -> dict:
    with _CU_MCP_LOCK:
        p = _CU_MCP_STATE.get("proc")
        running = p is not None and p.poll() is None
        if not running and p is not None:
            _CU_MCP_STATE["proc"] = None
        _CU_MCP_STATE["running"] = running
        port = int(_CU_MCP_STATE.get("port") or 8776)
    return {
        "running": running,
        "port": port,
        "url": f"http://127.0.0.1:{port}/mcp",
        "agent_desktop_installed": bool(shutil.which("agent-desktop") or shutil.which("agent-desktop.ps1")),
    }


def _wait_mcp_startup(proc, port: int, timeout_s: float = 1.5) -> tuple[bool, int | None]:
    deadline = time.monotonic() + timeout_s
    health_url = f"http://127.0.0.1:{int(port)}/health"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return False, int(rc)
        try:
            with urllib.request.urlopen(health_url, timeout=0.3) as resp:
                if resp.status == 200:
                    return True, None
        except Exception:
            pass
        time.sleep(0.1)
    rc = proc.poll()
    return (rc is None), (int(rc) if rc is not None else None)


def _toggle_cu_mcp() -> dict:
    stop_proc = None
    with _CU_MCP_LOCK:
        p = _CU_MCP_STATE.get("proc")
        if p is not None and p.poll() is None:
            _CU_MCP_STATE["proc"] = None
            _CU_MCP_STATE["running"] = False
            stop_proc = p
    if stop_proc is not None:
        _stop_proc_cleanly(stop_proc, graceful_timeout_s=1.5)
        push_log("🛑 [Computer-Use MCP] Windows 鍵鼠控制服務已停止。")
        return {"ok": True, "computer_use": _get_cu_mcp_status()}

    with _CU_MCP_LOCK:
        port = int(_CU_MCP_STATE.get("port") or 8776)
        script = PROJECT_ROOT / "tools" / "computer_use_mcp.py"
        if not script.is_file():
            return {"ok": False, "error": "找不到 tools/computer_use_mcp.py"}
        if not _is_port_available(port):
            err = f"埠位 {port} 已被其他程式占用，無法啟動 Computer-Use MCP"
            push_log(f"❌ [Computer-Use MCP] {err}")
            return {"ok": False, "error": err}
        bind_host = _nova_service_bind_host()
        try:
            proc = spawn_managed_process(
                [sys.executable, "-u", str(script), "--http", "--host", bind_host, "--port", str(port)],
                cwd=PROJECT_ROOT,
                below_normal_priority=False,
                backend="computer_use_mcp",
                port=port,
                model_name="computer_use_mcp",
            )
        except Exception as exc:
            push_log(f"❌ [Computer-Use MCP] 啟動失敗：{exc}")
            return {"ok": False, "error": str(exc)}
        _CU_MCP_STATE["proc"] = proc
        _CU_MCP_STATE["running"] = True
    _start_pipe_drain_thread(proc, "CU-MCP", _CU_MCP_LOCK, _CU_MCP_STATE)
    ok_up, rc = _wait_mcp_startup(proc, port, timeout_s=1.5)
    if not ok_up:
        with _CU_MCP_LOCK:
            if _CU_MCP_STATE.get("proc") is proc:
                _CU_MCP_STATE["proc"] = None
                _CU_MCP_STATE["running"] = False
        _stop_proc_cleanly(proc, graceful_timeout_s=0.5)
        err = f"Computer-Use MCP 啟動後立即退出 (code={rc})"
        push_log(f"❌ [Computer-Use MCP] {err}")
        return {"ok": False, "error": err, "computer_use": _get_cu_mcp_status()}
    push_log(f"🖱️ [Computer-Use MCP] 已啟動於 http://{bind_host}:{port}/mcp（受權限防火牆保護＋雙擊 Esc 急停）")
    return {"ok": True, "computer_use": _get_cu_mcp_status()}


def _get_cam_mcp_status() -> dict:
    with _CAM_MCP_LOCK:
        p = _CAM_MCP_STATE.get("proc")
        running = p is not None and p.poll() is None
        if not running and p is not None:
            _CAM_MCP_STATE["proc"] = None
        _CAM_MCP_STATE["running"] = running
        port = int(_CAM_MCP_STATE.get("port") or 8777)
    return {
        "running": running,
        "port": port,
        "url": f"http://127.0.0.1:{port}/mcp",
    }


def _toggle_cam_mcp() -> dict:
    stop_proc = None
    with _CAM_MCP_LOCK:
        p = _CAM_MCP_STATE.get("proc")
        if p is not None and p.poll() is None:
            _CAM_MCP_STATE["proc"] = None
            _CAM_MCP_STATE["running"] = False
            stop_proc = p
    if stop_proc is not None:
        threading.Thread(
            target=lambda proc_ref=stop_proc: _stop_proc_cleanly(proc_ref, graceful_timeout_s=1.5),
            daemon=True,
        ).start()
        push_log("🛑 [camera_watch MCP] 視訊眼睛服務已停止。")
        return {"ok": True, "camera_watch": _get_cam_mcp_status()}

    with _CAM_MCP_LOCK:
        port = int(_CAM_MCP_STATE.get("port") or 8777)
        script = PROJECT_ROOT / "tools" / "camera_watch_mcp.py"
        if not script.is_file():
            return {"ok": False, "error": "找不到 tools/camera_watch_mcp.py"}
        if not _is_port_available(port):
            err = f"埠位 {port} 已被其他程式占用，無法啟動 camera_watch MCP"
            push_log(f"❌ [camera_watch MCP] {err}")
            return {"ok": False, "error": err}
        bind_host = _nova_service_bind_host()
        try:
            proc = spawn_managed_process(
                [sys.executable, "-u", str(script), "--http", "--host", bind_host, "--port", str(port)],
                cwd=PROJECT_ROOT,
                below_normal_priority=False,
                backend="camera_watch_mcp",
                port=port,
                model_name="camera_watch_mcp",
            )
        except Exception as exc:
            push_log(f"❌ [camera_watch MCP] 啟動失敗：{exc}")
            return {"ok": False, "error": str(exc)}
        _CAM_MCP_STATE["proc"] = proc
        _CAM_MCP_STATE["running"] = True
    _start_pipe_drain_thread(proc, "CAM-MCP", _CAM_MCP_LOCK, _CAM_MCP_STATE)
    ok_up, rc = _wait_mcp_startup(proc, port, timeout_s=1.5)
    if not ok_up:
        with _CAM_MCP_LOCK:
            if _CAM_MCP_STATE.get("proc") is proc:
                _CAM_MCP_STATE["proc"] = None
                _CAM_MCP_STATE["running"] = False
        _stop_proc_cleanly(proc, graceful_timeout_s=0.5)
        err = f"camera_watch MCP 啟動後立即退出 (code={rc})"
        push_log(f"❌ [camera_watch MCP] {err}")
        return {"ok": False, "error": err, "camera_watch": _get_cam_mcp_status()}
    push_log(f"👁️ [camera_watch MCP] 視訊眼睛已啟動於 http://{bind_host}:{port}/mcp（受 camera_watch 隱私防火牆保護）")
    return {"ok": True, "camera_watch": _get_cam_mcp_status()}


_NOVA_UPSTREAM_CACHE: dict = {"ts": 0.0, "data": None, "refreshing": False}


def _get_nova_upstream_cached(force: bool = False) -> dict:
    """Always returns immediately (<2ms); refreshes WSL/Git upstream probe in a background daemon thread."""
    now = time.monotonic()
    stale = _NOVA_UPSTREAM_CACHE["data"] is None or (now - _NOVA_UPSTREAM_CACHE["ts"]) >= 45.0
    if (force or stale) and not _NOVA_UPSTREAM_CACHE["refreshing"]:
        _NOVA_UPSTREAM_CACHE["refreshing"] = True

        def _bg():
            try:
                from core.engine_installer import _detect_agent_ecosystem_statuses
                _NOVA_UPSTREAM_CACHE["data"] = _detect_agent_ecosystem_statuses(PROJECT_ROOT)
                _NOVA_UPSTREAM_CACHE["ts"] = time.monotonic()
            except Exception:
                pass
            finally:
                _NOVA_UPSTREAM_CACHE["refreshing"] = False

        threading.Thread(target=_bg, name="NovaUpstreamProbe", daemon=True).start()

    if _NOVA_UPSTREAM_CACHE["data"] is not None:
        return _NOVA_UPSTREAM_CACHE["data"]

    os_dir = PROJECT_ROOT / "engines" / "opensky"
    return {
        "hermes": {
            "id": "hermes",
            "name": "Hermes-Agent（大腦與靈魂）",
            "installed": False,
            "version": "背景偵測中...",
            "path": "WSL2 Ubuntu",
            "note": "背景非同步偵測中，不阻塞介面",
        },
        "opensky": {
            "id": "opensky",
            "name": "OpenSky（手腳＋語音耳）",
            "installed": (os_dir / ".git").exists(),
            "version": "已安裝" if (os_dir / ".git").exists() else "未安裝",
            "path": str(os_dir),
            "note": "saadkamal/opensky 官方源",
        },
    }


def _get_agent_shield_payload(force_refresh: bool = False) -> dict:
    guard, router = _ensure_agent_shield()
    up_map = _get_nova_upstream_cached(force=force_refresh)
    with _INST_LOCK:
        prog_h = _INST_PROGRESS.get("hermes")
        prog_o = _INST_PROGRESS.get("opensky")
    r_stat = dict(router.get_status())
    if str(r_stat.get("endpoint") or "").startswith("http://0.0.0.0:"):
        r_stat["endpoint"] = r_stat["endpoint"].replace("http://0.0.0.0:", "http://127.0.0.1:", 1)
    r_stat["bind_host"] = str(getattr(router, "host", "127.0.0.1"))
    r_stat["wsl_host_ip"] = str(_WSL_HOST_IP_CACHE.get("ip") or "")
    return {
        "router": r_stat,
        "guard": guard.get_snapshot(),
        "persona": guard.get_config().get("persona") or {},
        "computer_use": _get_cu_mcp_status(),
        "camera_watch": _get_cam_mcp_status(),
        "upstream": {
            "hermes": up_map.get("hermes"),
            "opensky": up_map.get("opensky"),
        },
        "upstream_running": _get_nova_upstream_running(),
        "install_progress": {
            "hermes": prog_h,
            "opensky": prog_o,
        },
    }

_REMOTE_LOCK = threading.Lock()
_REMOTE_SERVER: RemoteControlServer | None = None
_TS_CACHE: dict = {"data": None, "ts": 0.0}

_SCHED_RUN_LOCK = threading.Lock()
_SCHED_STORE_LOCK = threading.Lock()
_SHUTTING_DOWN = False


def push_log(msg: str) -> None:
    with _LOG_LOCK:
        _EVENT_LOGS.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        if len(_EVENT_LOGS) > 800:
            del _EVENT_LOGS[:-800]


try:
    sd_cpp_backend.set_event_log_callback(push_log)
except Exception:
    pass
try:
    comfyui_manager.set_log_callback(push_log)
except Exception:
    pass


def invalidate_model_cache() -> None:
    with _CACHE_LOCK:
        _MODEL_CACHE["ts"] = 0.0


def find_available_port(start_port: int = 8080, max_attempts: int = 20) -> int:
    start = int(start_port)
    attempts = max(1, int(max_attempts))
    for port in range(start, start + attempts):
        if _is_port_available(port):
            return port
    raise RuntimeError(f"埠位 {start}–{start + attempts - 1} 皆已被占用，無可用埠位")


def _write_engine_state(
    backend: str,
    pid: int,
    port: int,
    model_name: str,
    n_slot: int = 1,
    model_id: str = "",
) -> None:
    try:
        bk = str(backend).strip().lower()
        is_mag = bk == "magnitude"
        openai_base = (
            get_magnitude_api_base(port)
            if (is_mag and get_magnitude_api_base)
            else f"http://127.0.0.1:{int(port)}/v1"
        )
        api_key = get_magnitude_api_key() if (is_mag and get_magnitude_api_key) else ""
        payload = {
            "backend": str(backend),
            "pid": int(pid),
            "port": int(port),
            "model_name": str(model_name),
            "model_id": str(model_id or model_name),
            "n_slot": max(1, int(n_slot)),
            "url": openai_base if is_mag else f"http://127.0.0.1:{int(port)}",
            "openai_base_url": openai_base,
            "api_key": api_key,
        }
        tmp = ENGINE_STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(ENGINE_STATE_FILE)
    except Exception:
        pass


def _clear_engine_state() -> None:
    try:
        ENGINE_STATE_FILE.unlink(missing_ok=True)
    except Exception:
        pass


_TELEMETRY_CACHE: dict = {"ts": 0.0, "data": None}


def _query_gpu_telemetry() -> list[dict]:
    gpus: list[dict] = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2.5,
            creationflags=CREATE_NO_WINDOW,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            try:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1].replace("NVIDIA GeForce ", ""),
                    "util_pct": float(parts[2]),
                    "vram_used_gb": round(float(parts[3]) / 1024.0, 2),
                    "vram_total_gb": round(float(parts[4]) / 1024.0, 2),
                    "temp_c": float(parts[5]),
                })
            except ValueError:
                continue
    except Exception:
        pass
    return gpus


def _get_system_telemetry() -> dict:
    now = time.time()
    cached = _TELEMETRY_CACHE.get("data")
    if cached is not None and (now - float(_TELEMETRY_CACHE.get("ts") or 0.0)) < 1.2:
        return cached
    cpu_pct = 0.0
    ram_used_gb = 0.0
    ram_total_gb = 0.0
    ram_pct = 0.0
    disks: list[dict] = []
    if psutil is not None:
        try:
            cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
            vm = psutil.virtual_memory()
            ram_used_gb = round(vm.used / (1024 ** 3), 1)
            ram_total_gb = round(vm.total / (1024 ** 3), 1)
            ram_pct = round(float(vm.percent), 1)
            seen = set()
            for part in psutil.disk_partitions(all=False):
                mp = part.mountpoint
                label = mp.rstrip("\\/")
                if not label or label in seen:
                    continue
                if "cdrom" in (part.opts or "").lower() or not part.fstype:
                    continue
                seen.add(label)
                try:
                    u = psutil.disk_usage(mp)
                    if u.total <= 0:
                        continue
                    disks.append({
                        "mount": label,
                        "free_gb": round(u.free / (1024 ** 3), 0),
                        "total_gb": round(u.total / (1024 ** 3), 0),
                        "used_pct": round(float(u.percent), 1),
                    })
                except Exception:
                    continue
        except Exception:
            pass
    data = {
        "cpu_pct": cpu_pct,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "ram_pct": ram_pct,
        "gpus": _query_gpu_telemetry(),
        "disks": disks,
    }
    _TELEMETRY_CACHE["ts"] = now
    _TELEMETRY_CACHE["data"] = data
    return data


def _read_cpu_temp():
    now = time.monotonic()
    if now - _CPU_TEMP_CACHE["ts"] < 2.5:
        return _CPU_TEMP_CACHE["value"]
    val = None
    if _CPU_SENSOR is not None:
        try:
            val = _CPU_SENSOR.read()
        except Exception:
            val = None
    _CPU_TEMP_CACHE["value"] = val
    _CPU_TEMP_CACHE["ts"] = now
    return val


def _engine_status_map() -> dict:
    out = {}
    with _ENG_LOCK:
        for k, mp in _ENG_PROCS.items():
            alive = mp is not None and mp.poll() is None
            if not alive and mp is not None:
                _ENG_PROCS[k] = None
                if _ENG_RUNTIME["active_backend"] == k:
                    _ENG_RUNTIME["active_backend"] = None
                    _ENG_RUNTIME["active_model"] = ""
            out[k] = "ONLINE" if alive else "OFFLINE"
    mcp_on = _is_mcp_running()
    out["mcp"] = "ONLINE" if mcp_on else "IDLE"
    out["guard"] = "ONLINE" if mcp_on else "IDLE"
    out["dc_bot"] = "ONLINE" if (_DC_BOT_MANAGER is not None and _DC_BOT_MANAGER.is_running()) else "OFFLINE"
    return out


def _hardware_snapshot(force: bool = False) -> dict:
    now = time.monotonic()
    with _CACHE_LOCK:
        if not force and _HW_CACHE["data"] is not None and (now - _HW_CACHE["ts"] < 4.0):
            return _HW_CACHE["data"]

    gpus = []
    try:
        gpus = get_nvidia_gpus(cache_ttl=3.0) or []
    except Exception:
        gpus = []
    total_vram = sum(float(g.get("vram_total_gb", g.get("total_gb", 0)) or 0) for g in gpus)
    ram_total = 0.0
    ram_avail = 0.0
    cpu_cores = 0
    cpu_threads = 0
    if psutil:
        vm = psutil.virtual_memory()
        ram_total = vm.total / (1024 ** 3)
        ram_avail = vm.available / (1024 ** 3)
        cpu_cores = psutil.cpu_count(logical=False) or 0
        cpu_threads = psutil.cpu_count(logical=True) or 0
    snap = {
        "gpus": gpus,
        "total_vram_gb": round(total_vram, 1),
        "ram_total_gb": round(ram_total, 1),
        "ram_avail_gb": round(ram_avail, 1),
        "cpu_name": platform.processor() or "CPU",
        "cpu_cores": cpu_cores,
        "cpu_threads": cpu_threads,
    }
    with _CACHE_LOCK:
        _HW_CACHE["data"] = snap
        _HW_CACHE["ts"] = time.monotonic()
    return snap


def _estimate_speeds(model_name: str, file_gb: float, hw: dict, config: dict | None = None, basalt_variant: str | None = None) -> dict:
    if not estimate_three_engines:
        return {"llama": 0, "strata": 0, "magnitude": 0, "basalt": 0}
    try:
        res = estimate_three_engines(
            model_name,
            file_gb,
            hw["gpus"],
            hw["ram_total_gb"],
            hw["ram_avail_gb"],
            config=config,
            basalt_variant=basalt_variant,
        )
        return {
            k: int(round(res[k].tok_s)) if (k in res and res[k].supported and not res[k].oob) else 0
            for k in ("llama", "strata", "magnitude", "basalt")
        }
    except Exception:
        return {"llama": 0, "strata": 0, "magnitude": 0, "basalt": 0}


def _enrich_recommendations(hw: dict, limit: int | None = None) -> list[dict]:
    items = CURATED_RECOMMENDATIONS[:limit] if limit else CURATED_RECOMMENDATIONS
    out = []
    for item in items:
        quants = []
        for q_label, fname, size_gb in item.get("quants", []):
            speeds = _estimate_speeds(f"{item['name']} {fname}", float(size_gb), hw)
            quants.append({
                "label": q_label,
                "filename": fname,
                "size_gb": float(size_gb),
                "speeds": speeds,
            })
        out.append({
            "name": item.get("name", ""),
            "provider": item.get("provider", ""),
            "tier": item.get("tier", "主力甜區"),
            "vision": bool(item.get("vision", False)),
            "modalities": item.get("modalities", []),
            "repo_id": item.get("repo_id", ""),
            "desc": item.get("desc", ""),
            "tags": item.get("tags", []),
            "quants": quants,
        })
    return out


_PARAM_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:[-_/.]|$)")


def _extract_params_b(repo_id: str) -> float:
    m = _PARAM_RE.search(repo_id or "")
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return 0.0
    return 0.0


def _browse_hf_repos(query: str, sort: str = "trending_score", category: str = "gguf", token: str = "") -> list[dict]:
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    q = (query or "").strip()
    sort_key = sort or "trending_score"
    hf_sort = sort_key if sort_key in {"trending_score", "likes", "downloads", "created_at", "last_modified"} else "downloads"
    fetch_limit = 48 if sort_key in {"params_desc", "params_asc"} else 30

    kwargs: dict = {"sort": hf_sort, "limit": fetch_limit}
    if q:
        kwargs["search"] = q

    cat = (category or "gguf").lower()
    q_low = q.lower()
    if cat == "gguf" and ("basalt" in q_low or "strata" in q_low or "/" in q):
        cat = "all"
    if cat == "gguf":
        kwargs["filter"] = "gguf"
    elif cat == "vlm":
        kwargs["pipeline_tag"] = "image-text-to-text"
        kwargs["filter"] = "gguf"
    elif cat == "unsloth":
        kwargs["author"] = "unsloth"
        kwargs["filter"] = "gguf"
    elif cat == "strata":
        kwargs["search"] = f"{q} strata".strip()
    elif cat == "basalt":
        kwargs["search"] = q if "basalt" in q_low else f"{q} basalt".strip()
    elif cat == "reasoning":
        kwargs["search"] = f"{q} R1 reasoning".strip() if q else "R1"
        kwargs["filter"] = "gguf"
    elif cat == "sd_media":
        curated_ids = [
            "Comfy-Org/Qwen-Image_ComfyUI",
            "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
            "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "ChrisColeTech/LTX-2.3-uncensored-v1.4-FP8",
            "city96/FLUX.1-dev-gguf",
        ]
        rows: list[dict] = []
        seen_ids: set[str] = set()
        if not q:
            for cid in curated_ids:
                try:
                    info = api.model_info(cid)
                    seen_ids.add(cid)
                    lm = getattr(info, "last_modified", None) or getattr(info, "lastModified", None)
                    rows.append({
                        "id": cid,
                        "downloads": int(getattr(info, "downloads", 0) or 0),
                        "likes": int(getattr(info, "likes", 0) or 0),
                        "pipeline_tag": str(getattr(info, "pipeline_tag", "") or "text-to-image"),
                        "vision": True,
                        "params_b": _extract_params_b(cid),
                        "last_modified": str(lm)[:10] if lm else "",
                    })
                except Exception:
                    seen_ids.add(cid)
                    rows.append({
                        "id": cid,
                        "downloads": 0,
                        "likes": 0,
                        "pipeline_tag": "text-to-image",
                        "vision": True,
                        "params_b": _extract_params_b(cid),
                        "last_modified": "",
                    })
        kwargs["search"] = q if q else "Qwen-Image GGUF"
        kwargs["limit"] = 24
        for m in api.list_models(**kwargs):
            mid = str(getattr(m, "id", ""))
            if not mid or mid in seen_ids:
                continue
            seen_ids.add(mid)
            lm = getattr(m, "last_modified", None) or getattr(m, "lastModified", None)
            rows.append({
                "id": mid,
                "downloads": int(getattr(m, "downloads", 0) or 0),
                "likes": int(getattr(m, "likes", 0) or 0),
                "pipeline_tag": str(getattr(m, "pipeline_tag", "") or "text-to-image"),
                "vision": True,
                "params_b": _extract_params_b(mid),
                "last_modified": str(lm)[:10] if lm else "",
            })
        return rows[:30]

    models = list(api.list_models(**kwargs))
    rows: list[dict] = []
    for m in models:
        mid = str(getattr(m, "id", ""))
        ptag = str(getattr(m, "pipeline_tag", "") or "text-generation")
        tags = [str(t) for t in (getattr(m, "tags", None) or [])]
        low = f"{mid} {ptag} {' '.join(tags)}".lower()
        vision = (
            ptag in {"image-text-to-text", "visual-question-answering", "image-to-text", "any-to-any"}
            or any(k in low for k in ("-vl-", "vision", "mmproj", "gemma-4", "gemma-3", "qwen4", "qwen3.5", "mistral-small-3.1"))
        )
        params_b = _extract_params_b(mid)
        lm = getattr(m, "last_modified", None) or getattr(m, "lastModified", None)
        lm_str = str(lm)[:10] if lm else ""
        rows.append({
            "id": mid,
            "downloads": int(getattr(m, "downloads", 0) or 0),
            "likes": int(getattr(m, "likes", 0) or 0),
            "pipeline_tag": ptag,
            "vision": vision,
            "params_b": params_b,
            "last_modified": lm_str,
        })

    if sort_key == "params_desc":
        rows.sort(key=lambda r: (r["params_b"] <= 0, -r["params_b"], -r["downloads"]))
    elif sort_key == "params_asc":
        rows.sort(key=lambda r: (r["params_b"] <= 0, r["params_b"] if r["params_b"] > 0 else 9999.0, -r["downloads"]))

    return rows[:30]


def _scan_all_models(cfg: dict, force: bool = False) -> dict:
    now = time.monotonic()
    with _CACHE_LOCK:
        if not force and _MODEL_CACHE["data"] is not None and (now - _MODEL_CACHE["ts"] < 30.0):
            return _MODEL_CACHE["data"]

    roots = resolve_models_roots(cfg)
    primary_root = str(resolve_models_root(cfg))

    def _norm(raw_items, kind: str) -> list[dict]:
        rows = []
        seen = set()
        for x in raw_items or []:
            raw_dict = dict(x) if isinstance(x, dict) else {}
            if isinstance(x, dict):
                p = str(x.get("path") or x.get("file") or x.get("id") or "")
                n = str(x.get("name") or x.get("label") or Path(p).name)
                sz = float(x.get("size_gb") or 0)
                ple = float(x.get("ple_size_gb") or 0)
            elif isinstance(x, (list, tuple)) and x:
                n = str(x[0])
                p = str(x[1]) if len(x) > 1 else ""
                sz = 0.0
                ple = 0.0
            else:
                p = str(x)
                n = Path(p).name
                sz = 0.0
                ple = 0.0
            if p and p in seen:
                continue
            if p:
                seen.add(p)
                if sz <= 0 and Path(p).is_file():
                    try:
                        sz = round(Path(p).stat().st_size / (1024 ** 3), 2)
                    except Exception:
                        pass
            rows.append({
                "name": n,
                "path": p,
                "kind": kind,
                "size_gb": sz,
                "ple_size_gb": ple,
                "raw": raw_dict,
            })
        return rows

    llama_list = _norm(scan_llama_models(roots, recursive=True, max_depth=3), "llama")
    strata_list = _norm(scan_strata_models(roots, include_system_strata=True), "strata")
    basalt_list = _norm(scan_basalt_models(roots), "basalt")
    mag_list = _norm(scan_magnitude_models_fast(roots) if scan_magnitude_models_fast else [], "magnitude")
    loras = [
        {"name": p.name, "path": str(p.resolve()), "size_mb": round(p.stat().st_size / (1024 ** 2), 1)}
        for p in scan_lora_adapters(roots)
    ]
    mmprojs = [
        {"name": p.name, "path": str(p.resolve()), "size_mb": round(p.stat().st_size / (1024 ** 2), 1)}
        for p in scan_mmproj_models(roots)
    ]

    result = {
        "models_dir": primary_root,
        "models_dirs": [str(r) for r in roots],
        "llama": llama_list,
        "strata": strata_list,
        "basalt": basalt_list,
        "magnitude": mag_list,
        "loras": loras,
        "mmprojs": mmprojs,
        "all": llama_list + strata_list + basalt_list + mag_list,
    }
    with _CACHE_LOCK:
        _MODEL_CACHE["data"] = result
        _MODEL_CACHE["ts"] = time.monotonic()
    return result


def _strip_raw(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "raw"} for r in rows]


_LAST_INSPECTED_MODEL: dict[str, str] = {"backend": "", "model_path": ""}


def _get_basalt_variants_payload(cfg: dict | None = None, hw: dict | None = None) -> dict:
    settings = cfg if isinstance(cfg, dict) else load_settings()
    snap = hw if isinstance(hw, dict) else _hardware_snapshot()
    active_var = normalize_basalt_variant(settings.get("basalt_variant"))
    cached_versions: dict[str, str] = {}
    with _ENGINES_CACHE_LOCK:
        eng_map = (_ENGINES_CACHE_DATA or {}).get("engines") if isinstance(_ENGINES_CACHE_DATA, dict) else None
    if isinstance(eng_map, dict):
        for eid in ("basalt", "basalt_ada", "basalt_ampere"):
            item = eng_map.get(eid)
            if isinstance(item, dict):
                v = str(item.get("version") or "").strip()
                if v and "讀取版本中" not in v and v != "未安裝":
                    cached_versions[eid] = v
    variants = get_basalt_variants_info(
        settings=settings,
        gpus=snap.get("gpus") or [],
        workspace_dir=PROJECT_ROOT,
        versions=cached_versions,
    )
    return {
        "ok": True,
        "active_variant": active_var,
        "variants": variants,
    }


def _inspect_model(body: dict) -> dict:
    backend = str(body.get("backend") or "llama").lower()
    model_path = str(body.get("model_path") or "")
    if model_path:
        _LAST_INSPECTED_MODEL["backend"] = backend
        _LAST_INSPECTED_MODEL["model_path"] = model_path
    cfg = load_settings()
    hw = _hardware_snapshot()
    basalt_variant = normalize_basalt_variant(body.get("basalt_variant") or cfg.get("basalt_variant"))

    max_ctx = 131072
    rec_ctx = 8192
    has_ple = False
    ple_ot = ""
    ple_count = 0
    mtp_path = ""
    mtp_name = ""
    mtp_tag = "MTP"
    mtp_gb = 0.0
    auto_mmproj = ""
    profile: dict = {}
    ledger = ""

    if backend == "llama" and model_path and Path(model_path).is_file():
        p = Path(model_path)
        sz_gb = p.stat().st_size / (1024 ** 3)
        ple_info = detect_gguf_ple_ngram_tensors(p)
        has_ple = bool(ple_info.get("has_ple_ngram"))
        ple_ot = str(ple_info.get("override_tensor") or "")
        ple_count = int(ple_info.get("matched_count") or 0)
        eff_sz = sz_gb * 0.68 if has_ple else sz_gb
        rec_ctx = get_recommended_context_size(eff_sz, hw["total_vram_gb"])
        max_ctx = detect_llama_max_context(p)
        mtp_found = find_mtp_draft_model(p) or ""
        if mtp_found and Path(mtp_found).is_file():
            mp = Path(mtp_found)
            mtp_path = str(mp)
            mtp_name = mp.name
            low = mtp_name.lower()
            mtp_tag = "DFlash 2" if "dflash2" in low else ("DFlash" if "dflash" in low else "MTP")
            mtp_gb = round(mp.stat().st_size / (1024 ** 3), 2)
        auto_mm = find_mmproj_model(str(p)) or ""
        if auto_mm:
            auto_mmproj = Path(auto_mm).name
        prof = get_model_profile(cfg, p.name)
        if prof:
            profile = dict(prof)
            ledger = format_model_ledger_badge(prof)
    elif backend == "strata":
        scanned = _scan_all_models(cfg).get("strata", [])
        entry = next((m for m in scanned if m.get("path") == model_path), None)
        if entry and entry.get("raw"):
            max_ctx = detect_strata_max_context(entry["raw"])
        else:
            max_ctx = 262144
        rec_ctx = min(max_ctx, int(cfg.get("strata_ctx_size", 32768) or 32768))
    elif backend == "magnitude":
        max_ctx = 262144
        rec_ctx = 32768
    else:
        low_b = f"{Path(model_path).name if model_path else ''}".lower()
        if any(k in low_b for k in ("qwen4", "deepseek", "hy4", "inkling", "ernie", "mistral-5", "muse-glimmer")):
            max_ctx = 1048576
        elif any(k in low_b for k in ("qwen3.8", "qwen3.6", "gemma-4", "gemma4")):
            max_ctx = 262144
        else:
            max_ctx = 131072
        ram_tot = float(_hardware_snapshot().get("ram_total_gb") or 32.0)
        rec_ctx = 65536 if ram_tot >= 48.0 else 32768
        if model_path and detect_basalt_has_vision(model_path):
            auto_mmproj = "內建 vision/mmproj (dynamic 0 VRAM)"

    if not profile and model_path:
        prof_key = Path(model_path).name
        prof = get_model_profile(cfg, prof_key)
        if prof:
            profile = dict(prof)
            ledger = format_model_ledger_badge(prof)

    options = build_context_options(max_ctx)
    basalt_info = _get_basalt_variants_payload(cfg=cfg, hw=hw) if backend == "basalt" else None
    return {
        "max_ctx": max_ctx,
        "max_ctx_label": format_context_label(max_ctx),
        "recommended_ctx": rec_ctx,
        "context_options": [{"value": v, "label": format_context_label(v)} for v in options],
        "has_ple": has_ple,
        "ple_override_tensor": ple_ot,
        "ple_count": ple_count,
        "mtp_path": mtp_path,
        "mtp_name": mtp_name,
        "mtp_tag": mtp_tag,
        "mtp_size_gb": mtp_gb,
        "auto_mmproj": auto_mmproj,
        "profile": profile,
        "ledger_badge": ledger,
        "basalt_variant": basalt_variant,
        "basalt_variants": basalt_info["variants"] if basalt_info else [],
    }


def _start_hf_download(repo_id: str, filename: str) -> dict:
    with _DL_LOCK:
        if _DL_STATE["active"]:
            return {"ok": False, "error": "已有背景下載任務進行中，請先等待完成或取消。"}
        _DL_STATE.update({
            "active": True,
            "repo_id": repo_id,
            "filename": filename,
            "percent": 0.0,
            "done_mb": 0.0,
            "total_mb": 0.0,
            "speed_mb_s": 0.0,
            "status": "starting",
            "error": "",
            "proc": None,
        })

    try:
        cfg = load_settings()
        dest = _scan_all_models(cfg)["models_dir"]
        fn_low = str(filename or "").lower()
        repo_low = str(repo_id or "").lower()
        img_root = Path(r"D:\AI-Models\image")
        if img_root.is_dir():
            if any(k in fn_low for k in ("vae", "ae.safetensors", "umt5", "t5xxl")) or "vae/" in fn_low:
                dest = str(img_root / "common")
            elif any(k in repo_low for k in ("qwen-image", "z-image", "flux", "wan_2", "wan2", "ltx", "minimax-h3")):
                dest = str(img_root)
        Path(dest).mkdir(parents=True, exist_ok=True)
        worker_script = PROJECT_ROOT / "core" / "hf_download_worker.py"
        env = os.environ.copy()
        env["HF_DL_REPO"] = repo_id
        env["HF_DL_DEST"] = dest
        env["HF_DL_FILES"] = filename
        if cfg.get("hf_token"):
            env["HF_TOKEN"] = str(cfg["hf_token"])

        proc = subprocess.Popen(
            [sys.executable, "-u", str(worker_script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception as exc:
        with _DL_LOCK:
            _DL_STATE.update({"active": False, "status": "error", "error": str(exc), "proc": None})
        push_log(f"❌ 啟動下載失敗：{exc}")
        return {"ok": False, "error": str(exc)}

    with _DL_LOCK:
        _DL_STATE.update({"status": "downloading", "proc": proc})

    push_log(f"⬇ 開始下載：{repo_id} / {filename} → {dest}")

    def _reader():
        rc = -1
        reader_err = ""
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    if line.startswith("PROGRESS:"):
                        parts = line.split(":")
                        if len(parts) >= 5:
                            try:
                                pct = float(parts[1])
                                done_mb = float(parts[2])
                                total_mb = float(parts[3])
                                spd = float(parts[4])
                                with _DL_LOCK:
                                    _DL_STATE["percent"] = pct
                                    _DL_STATE["done_mb"] = done_mb
                                    _DL_STATE["total_mb"] = total_mb
                                    _DL_STATE["speed_mb_s"] = spd
                            except (ValueError, IndexError):
                                pass
                    elif line.startswith("SAVED:"):
                        push_log(f"✅ 下載完成：{line[6:].strip()}")
                        invalidate_model_cache()
                    else:
                        push_log(f"[HF] {line}")
            rc = proc.wait()
        except Exception as exc:
            reader_err = str(exc)
            try:
                rc = proc.poll() if proc.poll() is not None else -1
            except Exception:
                rc = -1
        finally:
            _close_proc_pipes(proc)
            with _DL_LOCK:
                was_cancelled = _DL_STATE.get("status") == "cancelled"
                _DL_STATE["active"] = False
                if _DL_STATE.get("proc") is proc:
                    _DL_STATE["proc"] = None
                if was_cancelled:
                    pass
                elif rc == 0 and not reader_err:
                    _DL_STATE["percent"] = 100.0
                    _DL_STATE["status"] = "done"
                    invalidate_model_cache()
                else:
                    _DL_STATE["status"] = "error"
                    _DL_STATE["error"] = reader_err or f"下載程序結束 (code={rc})"
                    push_log(f"❌ 下載失敗：{repo_id}/{filename} ({_DL_STATE['error']})")

    threading.Thread(target=_reader, daemon=True).start()
    return {"ok": True}


def _cancel_hf_download() -> dict:
    proc = None
    with _DL_LOCK:
        proc = _DL_STATE.get("proc")
        _DL_STATE["active"] = False
        _DL_STATE["status"] = "cancelled"
        _DL_STATE["proc"] = None
    if proc is not None:
        _stop_proc_cleanly(proc, graceful_timeout_s=1.2)
    push_log("🛑 已取消背景下載任務")
    return {"ok": True}


def _vram_audit(body: dict) -> dict:
    cfg = load_settings()
    hw = _hardware_snapshot()
    model_path = str(body.get("model_path") or "")
    ctx = int(body.get("ctx_size") or 8192)
    kv_type = str(body.get("kv_type") or "q8_0")
    n_slot = int(body.get("n_slot") or 1)
    backend = str(body.get("backend") or "llama")
    ple_offload = bool(body.get("ple_offload", False))
    reasoning = bool(body.get("reasoning")) if "reasoning" in body else bool(cfg.get("llama_reasoning", False))
    mtp_enabled = bool(body.get("mtp_enabled", False))
    mtp_ram = bool(body.get("mtp_ram", True))
    mmproj_mode = str(body.get("mmproj_mode") or "auto")

    scanned = _scan_all_models(cfg).get(backend, [])
    entry = next((m for m in scanned if m.get("path") == model_path), None)
    if not entry and (not model_path or not Path(model_path).exists()):
        return {
            "ok": False,
            "recommended_ctx": 8192,
            "lines": [
                f"⚠ 目前共用模型目錄下未偵測到可用的 {backend} 模型。",
                "請從下方選擇模型，或至「模型 (HF)」下載對應權重。",
            ],
        }

    p = Path(model_path) if model_path else Path("")
    sz_gb = float(entry.get("size_gb") or 0) if entry else 0.0
    ple_gb = float(entry.get("ple_size_gb") or 0) if entry else 0.0
    if sz_gb <= 0 and model_path:
        if p.is_file():
            sz_gb = p.stat().st_size / (1024 ** 3)
        elif p.is_dir():
            sz_gb = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 ** 3)

    mmproj_gb = 0.0
    ple_offload_gb = 0.0
    mtp_ram_gb = 0.0
    mtp_vram_gb = 0.0
    if backend == "llama" and p.is_file():
        if mmproj_mode != "none":
            mm_file = mmproj_mode if (mmproj_mode != "auto" and Path(mmproj_mode).is_file()) else find_mmproj_model(str(p))
            if mm_file and Path(mm_file).is_file():
                mmproj_gb = round(Path(mm_file).stat().st_size / (1024 ** 3), 2)
        if ple_offload:
            ple_info = detect_gguf_ple_ngram_tensors(p)
            if ple_info.get("has_ple_ngram"):
                ple_offload_gb = round(sz_gb * 0.30, 2)
        if mtp_enabled:
            mp = find_mtp_draft_model(p)
            if mp and Path(mp).is_file():
                msz = round(Path(mp).stat().st_size / (1024 ** 3), 2)
                if mtp_ram:
                    mtp_ram_gb = msz
                else:
                    mtp_vram_gb = msz

    total_base_gb = sz_gb + mmproj_gb
    if backend == "strata" and ple_gb > 0:
        vram_model_gb = max(0.0, round(total_base_gb - ple_gb, 2))
        ram_offload_gb = ple_gb
    else:
        vram_model_gb = max(0.0, round(total_base_gb - ple_offload_gb + mtp_vram_gb, 2))
        ram_offload_gb = round(ple_offload_gb + mtp_ram_gb, 2)

    rec_ctx = get_recommended_context_size(vram_model_gb, hw["total_vram_gb"])
    pri_res = max(1024, int(cfg.get("primary_gpu_reserve_mb") or cfg.get("strata_primary_reserve_mb") or 1024))
    sec_res = max(0, min(512, int(cfg.get("secondary_gpu_reserve_mb") or cfg.get("strata_secondary_reserve_mb") or 512)))

    offload_tags = []
    if ple_offload_gb > 0:
        offload_tags.append(f"PLE→RAM {ple_offload_gb:.2f}GB")
    elif ple_gb > 0:
        offload_tags.append(f"PLE常駐RAM {ple_gb:.2f}GB")
    if mtp_ram_gb > 0 or mtp_vram_gb > 0:
        offload_tags.append(f"Draft({'RAM' if mtp_ram_gb > 0 else 'GPU0'}) {mtp_ram_gb or mtp_vram_gb:.2f}GB")
    if mmproj_gb > 0:
        offload_tags.append(f"視覺 {mmproj_gb:.2f}GB")
    tag_txt = f" ({' · '.join(offload_tags)})" if offload_tags else ""

    lines = [
        f"📦 模型：{entry['name'] if entry else p.name} ({backend})",
        f"💾 磁碟總體積：{(total_base_gb + mtp_ram_gb + mtp_vram_gb):.2f} GB{tag_txt}",
    ]
    if backend == "basalt":
        basalt_variant = normalize_basalt_variant(body.get("basalt_variant") or cfg.get("basalt_variant"))
        b_meta = get_basalt_variant_meta(basalt_variant)
        bw = partition_basalt_gpus(hw["gpus"], variant=basalt_variant, primary_reserve_mb=pri_res, secondary_reserve_mb=sec_res)
        bw_gpus = bw.get("supported") or []
        usable_vram_gb = float(bw.get("usable_supported_gb") or 0.0)
        tot_ram_gb = float(hw.get("ram_total_gb") or 32.0)
        usable_ram_gb = max(0.0, tot_ram_gb - 8.0)
        name_up = (entry["name"] if entry else p.name).upper()
        is_qwen4 = "QWEN4" in name_up
        ple_ssd_gb = 0.0
        if is_qwen4 and sz_gb > 20.0:
            ple_ssd_gb = 19.5 if ("PLE-Q8" in name_up or sz_gb >= 52.0) else 10.73
        working_weights_gb = max(0.5, sz_gb - ple_ssd_gb)
        kv_per_1k = 0.011 if is_qwen4 else 0.045
        if str(kv_type or "int8").lower() in ("fp16", "f16"):
            kv_per_1k *= 2.0
        kv_gb = round((ctx / 1024.0) * kv_per_1k * max(1, n_slot), 2)
        ov_gb = 1.0
        total_mem_need = round(working_weights_gb + kv_gb + ov_gb, 2)
        vram_used = round(min(usable_vram_gb, total_mem_need), 2)
        ram_experts = round(max(0.0, total_mem_need - vram_used), 2)
        est_spd = _estimate_speeds(entry["name"] if entry else p.name, sz_gb, hw, basalt_variant=basalt_variant).get("basalt", 0)
        lines.append("")
        lines.append(f"[Basalt {b_meta['label']} 三層架構] 主幹+DFlash2+熱專家快取進 VRAM，冷專家放 RAM，PLE 表直讀 NVMe")
        for g in bw_gpus:
            g_tot = int(g.get("total_mb") or 0)
            g_use = max(0, g_tot - pri_res)
            lines.append(f"• GPU {g['index']} ({g['name']} · {b_meta['arch_label']}): 總 {g_tot} MiB | 預留 {pri_res} MiB | 可用 {g_use} MiB")
        if not bw_gpus:
            lines.append(f"🔴 未偵測到 {b_meta['arch_label']} 顯卡，無法啟動 {b_meta['label']}。")
        lines.append("")
        lines.append(
            f"🧮 有效權重 {working_weights_gb:.2f} GB"
            + (f"（另 {ple_ssd_gb:.2f} GB PLE 表直讀 NVMe SSD，0 VRAM/RAM）" if ple_ssd_gb > 0 else "")
            + f" + KV ({kv_type}, {n_slot} slot, {ctx} ctx) {kv_gb:.2f} GB + 底噪 {ov_gb:.2f} GB = {total_mem_need:.2f} GB"
        )
        lines.append(
            f"🎯 三層佔用：{b_meta['arch_label']} VRAM {vram_used:.2f}/{usable_vram_gb:.2f} GB"
            f" ｜ 系統 RAM 冷專家 {ram_experts:.2f}/{usable_ram_gb:.1f} GB"
            f" ｜ NVMe SSD PLE {ple_ssd_gb:.2f} GB"
            + (f" ｜ 預估約 {est_spd} t/s" if est_spd > 0 else "")
        )
        if ram_experts > usable_ram_gb:
            lines.append(f"🔴 【記憶體不足】冷專家需 {ram_experts:.1f} GB，超出可用系統 RAM ({usable_ram_gb:.1f} GB)！")
        elif ram_experts > 0.2:
            lines.append(f"🟢 【{b_meta['label']} 熱專家快取＋64GB RAM 滿速】熱專家常駐 VRAM（命中率 ~90–99%）＋ DFlash 2 草稿加速，冷專家駐留系統 RAM 零卡頓。")
        else:
            lines.append(f"🟢 【純 {b_meta['arch_label']} VRAM 滿速】全部權重與 KV 常駐顯卡，DFlash 2 全開。")
        return {"ok": True, "recommended_ctx": rec_ctx, "lines": lines, "basalt_variant": basalt_variant}

    if backend == "magnitude" and estimate_magnitude_tiers is not None:
        raw_meta = (entry.get("raw") or {}) if entry else {}
        has_drafter = bool(raw_meta.get("has_drafter"))
        shards = int(raw_meta.get("shards") or 1)
        if shards > 1:
            lines[1] += f"（已合併 {shards} 個分片）"
        if has_drafter:
            lines.append("⚡ Draft 加速：已偵測 DFlash2 / Drafter 掛載（+1.47 GB）")
        try:
            mag_audit = estimate_magnitude_tiers(
                sz_gb,
                ctx,
                hw["gpus"],
                n_slot=n_slot,
                kv_type=kv_type,
                primary_reserve_mb=pri_res,
                secondary_reserve_mb=sec_res,
                total_ram_gb=hw["ram_total_gb"],
                available_ram_gb=hw["ram_avail_gb"],
                has_drafter=has_drafter,
            )
            est_spd = _estimate_speeds(entry["name"] if entry else p.name, sz_gb, hw).get("magnitude", 0)
            lines.append("")
            lines.append(f"[Magnitude 三層串流配額] 主卡 ≥ {pri_res} MiB / 副卡 ≤ {sec_res} MiB")
            for a in mag_audit.get("gpu_allocations", []):
                role = "主卡" if a.get("role") == "main" else "副卡"
                lines.append(
                    f"• GPU {a['index']} ({a['name']} · {role}): "
                    f"總 {a['total_mb']} MiB | 預留 {a['reserved_mb']} MiB | 可用 {a['usable_mb']} MiB | 配置 {a['allocated_mb']} MiB"
                )
            lines.append("")
            lines.append(
                f"🧮 權重 {sz_gb:.2f} GB + KV Cache ({kv_type}, {n_slot} slot, {ctx} ctx) {mag_audit['kv_cache_gb']:.2f} GB"
                + (f" + DFlash2 {mag_audit['drafter_gb']:.2f} GB" if has_drafter else "")
                + f" + 底噪 {mag_audit['runtime_overhead_gb']:.2f} GB = {mag_audit['total_estimate_gb']:.2f} GB"
            )
            lines.append(
                f"🎯 三層佔用：GPU VRAM {mag_audit['vram_used_gb']:.2f}/{mag_audit['total_usable_gb']:.2f} GB"
                f" ｜ 系統 RAM 快取 {mag_audit['ram_used_gb']:.2f}/{mag_audit['usable_ram_gb']:.2f} GB"
                f" ｜ NVMe SSD 串流 {mag_audit['ssd_stream_gb']:.2f} GB"
                + (f" ｜ 預估約 {est_spd} t/s" if est_spd > 0 else "")
            )
            mode_tag = mag_audit.get("mode_tag")
            if mode_tag == "gpu_full":
                lines.append("🟢 【純顯卡滿速】權重與 KV 完整常駐 GPU VRAM，無需 RAM/SSD 串流。")
            elif mode_tag == "vram_ram_hybrid":
                lines.append("🔵 【VRAM + RAM 混合熱快取】熱專家鎖在顯卡、溫專家常駐系統 RAM，預留系統記憶體不卡頓。")
            else:
                lines.append(f"⚡ 【三層 NVMe 專家串流】約 {mag_audit['ssd_stream_gb']:.2f} GB 冷專家由 NVMe SSD 即時串流（Magnitude 原生設計，不會 OOM）。")
        except Exception as e:
            lines.append(f"• Magnitude 試算異常：{e}")
        return {"ok": True, "recommended_ctx": rec_ctx, "lines": lines}

    try:
        audit = estimate_vram_audit(
            backend,
            vram_model_gb,
            ctx,
            hw["gpus"],
            n_slot=n_slot,
            kv_type=kv_type,
            primary_reserve_mb=pri_res,
            secondary_reserve_mb=sec_res,
            ram_offload_gb=ram_offload_gb,
            total_ram_gb=hw["ram_total_gb"],
            available_ram_gb=hw["ram_avail_gb"],
        )
        lines.append("")
        lines.append(f"[R3 多卡預留配額] 主卡 ≥ {pri_res} MiB / 副卡 ≤ {sec_res} MiB")
        for a in audit.get("gpu_allocations", []):
            role = "主卡" if a.get("role") == "main" else "副卡"
            lines.append(
                f"• GPU {a['index']} ({a['name']} · {role}): "
                f"總 {a['total_mb']} MiB | 預留 {a['reserved_mb']} MiB | 可用 {a['usable_mb']} MiB | 配置 {a['allocated_mb']} MiB"
            )
        kv_gb = float(audit.get("kv_cache_gb", 0))
        ov_gb = float(audit.get("runtime_overhead_gb", 1.15))
        tot_gb = float(audit.get("total_estimate_gb", vram_model_gb))
        usable_gb = float(audit.get("total_usable_gb", hw["total_vram_gb"]))
        ssd_spill = float(audit.get("ssd_spill_gb", 0))
        ram_spill = float(audit.get("ram_used_gb", 0))

        lines.append("")
        lines.append(f"🧮 活性權重 {vram_model_gb:.2f} GB + KV Cache ({kv_type}, {n_slot} slot, {ctx} ctx) {kv_gb:.2f} GB + 底噪 {ov_gb:.2f} GB = {tot_gb:.2f} GB")
        lines.append(f"🎯 三層佔用：VRAM {min(tot_gb, usable_gb):.2f}/{usable_gb:.2f} GB ｜ 系統 RAM {ram_spill:.2f} GB ｜ SSD 溢流 {ssd_spill:.2f} GB ｜ 推薦 Context：{rec_ctx}")

        status = audit.get("status", "green")
        if ssd_spill > 0:
            lines.append(f"🔴 【SSD 交換警告】超出 GPU + 可用 RAM，約 {ssd_spill:.2f} GB 將落入硬碟分頁，建議調降 Context 或開啟 PLE RAM！")
        elif tot_gb > usable_gb:
            lines.append(f"🔵 【RAM 協同分流】超出 GPU 可用顯存部分已由系統 RAM 承接卸載層。")
        elif status == "yellow":
            lines.append("🟡 【緊湊平衡】顯存接近飽和，主卡仍守住桌面預留底線。")
        else:
            lines.append("🟢 【顯存充裕】可穩定進駐 GPU VRAM（高速推理）。")
    except Exception as e:
        lines.append(f"• 試算異常：{e}")
    return {"ok": True, "recommended_ctx": rec_ctx, "lines": lines}


def _stop_compaction_proxy() -> None:
    proxy = _ENG_RUNTIME.get("proxy")
    _ENG_RUNTIME["proxy"] = None
    if proxy is not None:
        try:
            proxy.stop()
        except Exception:
            pass


def _stop_all_engines(reason: str = "manual") -> None:
    _ENG_RUNTIME["manual_stop"] = True
    _stop_compaction_proxy()
    with _ENG_LOCK:
        for k, mp in list(_ENG_PROCS.items()):
            if mp is not None:
                try:
                    terminate_process_tree(mp, graceful_timeout_s=2.0)
                except Exception:
                    pass
                _ENG_PROCS[k] = None
            for p in _ENG_CLEANUP.get(k, []):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            _ENG_CLEANUP[k] = []
        _ENG_RUNTIME["active_backend"] = None
        _ENG_RUNTIME["active_model"] = ""
    _clear_engine_state()
    push_log(f"🛑 已停止所有推論引擎並釋放資源 ({reason})。")


def _load_magnitude_model(cli_path: str, model_id: str, done_event: threading.Event | None = None) -> bool:
    """Invoke `magnitude models load <model_id>` once `magnitude serve` is ready."""
    try:
        if not build_magnitude_load_command or not cli_path or not model_id:
            return False
        cmd = build_magnitude_load_command(cli_path, model_id)
        push_log(f"⚡ [Magnitude] 正在載入選定模型：{model_id} ...")
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            push_log(f"✅ [Magnitude] 模型載入完成：{model_id}")
            return True
        detail = (res.stderr or res.stdout or "").strip()[:200]
        push_log(f"⚠️ [Magnitude] 載入模型 {model_id} 回傳 code={res.returncode}: {detail}")
        return False
    except Exception as exc:
        push_log(f"⚠️ [Magnitude] 載入模型 {model_id} 失敗：{exc}")
        return False
    finally:
        if done_event is not None:
            done_event.set()


def _poll_ready_and_attach_proxy(
    *,
    backend: str,
    managed: ManagedProcess,
    public_port: int,
    backend_port: int,
    ctx_size: int,
    n_slot: int,
    model_name: str,
    lan_host: str,
    use_proxy: bool,
    ready_file: Path | None = None,
    mag_cli_path: str = "",
    mag_model_id: str = "",
    mag_load_event: threading.Event | None = None,
) -> None:
    urls = (
        [f"http://127.0.0.1:{backend_port}/health", f"http://127.0.0.1:{backend_port}/v1/models"]
        if backend == "basalt"
        else (
            [f"http://127.0.0.1:{backend_port}/inference/v1/models", f"http://127.0.0.1:{backend_port}/health"]
            if backend == "magnitude"
            else [f"http://127.0.0.1:{backend_port}/health"]
        )
    )
    mag_headers = (
        {"Authorization": f"Bearer {get_magnitude_api_key()}"}
        if (backend == "magnitude" and get_magnitude_api_key)
        else {}
    )
    deadline = time.monotonic() + 240.0
    while time.monotonic() < deadline and not _SHUTTING_DOWN:
        if managed.poll() is not None:
            if mag_load_event is not None:
                mag_load_event.set()
            return
        with _ENG_LOCK:
            if _ENG_PROCS.get(backend) is not managed:
                if mag_load_event is not None:
                    mag_load_event.set()
                return
        ready = False
        if ready_file and ready_file.exists():
            ready = True
        else:
            for url in urls:
                try:
                    req = urllib.request.Request(url, headers=mag_headers)
                    with urllib.request.urlopen(req, timeout=1.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
        if ready:
            with _ENG_LOCK:
                if _SHUTTING_DOWN or _ENG_PROCS.get(backend) is not managed:
                    if mag_load_event is not None:
                        mag_load_event.set()
                    return

            eff_port = public_port
            new_proxy = None
            if use_proxy and backend_port != public_port:
                try:
                    new_proxy = CompactionProxyServer(
                        listen_host=lan_host,
                        listen_port=public_port,
                        backend_port=backend_port,
                        ctx_size=ctx_size,
                        log_callback=push_log,
                    )
                    new_proxy.start()
                except Exception as exc:
                    new_proxy = None
                    eff_port = backend_port
                    push_log(f"⚠️ [Compaction Proxy] 代理掛載失敗，改直連 :{backend_port} ({exc})")

            with _ENG_LOCK:
                if _SHUTTING_DOWN or _ENG_PROCS.get(backend) is not managed:
                    stale_proxy = new_proxy
                    new_proxy = None
                else:
                    stale_proxy = None
                    if new_proxy is not None:
                        old_proxy = _ENG_RUNTIME.get("proxy")
                        _ENG_RUNTIME["proxy"] = new_proxy
                        if old_proxy is not None and old_proxy is not new_proxy:
                            try:
                                old_proxy.stop()
                            except Exception:
                                pass
                    _ENG_RUNTIME["active_port"] = eff_port
                    _ENG_RUNTIME["auto_restart_count"] = 0
                    active_mid = str(_ENG_RUNTIME.get("active_model_id") or model_name)

            if stale_proxy is not None:
                try:
                    stale_proxy.stop()
                except Exception:
                    pass
                if mag_load_event is not None:
                    mag_load_event.set()
                return

            if new_proxy is not None:
                push_log(f"🧠 [Compaction Proxy] 已於 :{public_port} 掛載 AI 壓縮代理 -> 後端 :{backend_port}")

            _write_engine_state(backend, managed.pid, eff_port, model_name, n_slot, model_id=active_mid)
            ready_ep = f"http://127.0.0.1:{eff_port}/inference/v1" if backend == "magnitude" else f"http://127.0.0.1:{eff_port}"
            push_log(f"🎉 [{backend.upper()} 就緒] {ready_ep} 已通過 HTTP 200 校驗！")

            if backend == "magnitude" and mag_cli_path and mag_model_id and build_magnitude_load_command:
                threading.Thread(
                    target=_load_magnitude_model,
                    args=(mag_cli_path, mag_model_id, mag_load_event),
                    name="MagnitudeModelLoad",
                    daemon=True,
                ).start()
            elif mag_load_event is not None:
                mag_load_event.set()

            if _NGROK_MANAGER.is_running:
                dom = str(load_settings().get("ngrok_domain") or "").strip()
                threading.Thread(target=_NGROK_MANAGER.retarget, args=(eff_port,), kwargs={"domain": dom}, daemon=True).start()
            if os.environ.get("STUDIO_NO_BROWSER") != "1":
                try:
                    webbrowser.open(f"http://127.0.0.1:{eff_port}")
                except Exception:
                    pass
            return
        time.sleep(0.5)
    if mag_load_event is not None:
        mag_load_event.set()


_LLAMA_REASONING_FLAG_CACHE: dict[tuple[str, int, int], str] = {}


def _llama_reasoning_args(exe_path: str, enabled: bool) -> list[str]:
    """Probe the installed llama-server once and return safe reasoning CLI flags."""
    p = Path(str(exe_path))
    cache_key: tuple[str, int, int] | None = None
    flag = ""
    try:
        if p.is_file():
            st = p.stat()
            cache_key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
            if cache_key in _LLAMA_REASONING_FLAG_CACHE:
                flag = _LLAMA_REASONING_FLAG_CACHE[cache_key]
    except OSError:
        cache_key = None

    if cache_key is None or cache_key not in _LLAMA_REASONING_FLAG_CACHE:
        try:
            res = subprocess.run(
                [str(exe_path), "--help"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            help_text = (res.stdout or "") + (res.stderr or "")
            if res.returncode == 0:
                if "--reasoning" in help_text:
                    # Check exact option token so --reasoning-format alone doesn't match
                    if re.search(r"(?:^|\s)--reasoning(?:\s|,|=|\[|$)", help_text, re.MULTILINE):
                        flag = "reasoning"
                    elif "--reasoning-budget" in help_text:
                        flag = "reasoning-budget"
                elif "--reasoning-budget" in help_text:
                    flag = "reasoning-budget"
                if cache_key is not None:
                    _LLAMA_REASONING_FLAG_CACHE[cache_key] = flag
        except Exception:
            flag = ""

    if flag == "reasoning":
        return ["--reasoning", "on" if enabled else "off"]
    if flag == "reasoning-budget":
        return ["--reasoning-budget", "-1" if enabled else "0"]
    return []


def _toggle_engine(body: dict) -> dict:
    with _TOGGLE_OP_LOCK:
        return _toggle_engine_locked(body)


def _toggle_engine_locked(body: dict) -> dict:
    backend = str(body.get("backend") or "llama").lower()
    if backend not in _ENG_PROCS:
        return {"ok": False, "error": f"不支援的推論引擎：{backend}"}

    stopped_existing = False
    with _ENG_LOCK:
        existing = _ENG_PROCS.get(backend)
        if existing is not None and existing.poll() is None:
            _ENG_RUNTIME["manual_stop"] = True
            _stop_compaction_proxy()
            terminate_process_tree(existing, graceful_timeout_s=2.0)
            _ENG_PROCS[backend] = None
            for p in _ENG_CLEANUP.get(backend, []):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            _ENG_CLEANUP[backend] = []
            _ENG_RUNTIME["active_backend"] = None
            _ENG_RUNTIME["active_model"] = ""
            _ENG_RUNTIME["active_model_id"] = ""
            _ENG_RUNTIME["mag_load_event"] = None
            stopped_existing = True
        else:
            # Single-slot mutual exclusion: tear down any other running backend cleanly first
            other_active = [k for k, mp in _ENG_PROCS.items() if k != backend and mp is not None and mp.poll() is None]

    if stopped_existing:
        _clear_engine_state()
        push_log(f"🛑 已停止 {backend} 引擎並釋放資源。")
        return {"ok": True, "status": "OFFLINE", "statuses": _engine_status_map(), "active_port": 0}

    if other_active:
        push_log(f"🔄 [槽位互斥] 先停止 {', '.join(other_active)} 並釋放顯存後啟動 {backend}...")
        _stop_all_engines("switch")

    cfg = load_settings()
    if cfg.get("start_mode") == "mcp":
        return {"ok": False, "error": "目前為「僅 MCP 模式」，請至 MCP Tools 切換回完整模型模式。"}

    hw = _hardware_snapshot()
    gpus = hw["gpus"]
    pri_res = max(1024, int(cfg.get("primary_gpu_reserve_mb") or cfg.get("strata_primary_reserve_mb") or 1024))
    sec_res = max(0, min(512, int(cfg.get("secondary_gpu_reserve_mb") or cfg.get("strata_secondary_reserve_mb") or 512)))

    model_path = str(body.get("model_path") or "")
    desired_port = int(body.get("port") or (MAGNITUDE_DEFAULT_PORT if backend == "magnitude" else (8095 if backend == "strata" else 8080)))
    try:
        public_port = find_available_port(desired_port)
        use_proxy = bool(body.get("enable_proxy", cfg.get("enable_compaction_proxy", True))) and backend in {"llama", "strata", "basalt"}
        backend_port = find_available_port(public_port + 10000) if use_proxy else public_port
    except RuntimeError as exc:
        push_log(f"❌ 找不到可用埠位：{exc}")
        return {"ok": False, "error": str(exc)}

    ctx_size = int(body.get("ctx_size") or 8192)
    n_slot = max(1, int(body.get("n_slot") or 1))
    kv_type = str(body.get("kv_type") or "q8_0")
    layer_split = str(body.get("layer_split") or "auto").strip()
    if layer_split.lower() == "auto":
        layer_split = ""
    ple_offload = bool(body.get("ple_offload", False))
    reasoning = bool(body.get("reasoning")) if "reasoning" in body else bool(cfg.get("llama_reasoning", False))
    mtp_enabled = bool(body.get("mtp_enabled", False))
    mtp_ram = bool(body.get("mtp_ram", True))
    lora_path = str(body.get("lora_path") or "").strip()
    mmproj_mode_raw = str(body.get("mmproj_mode") or cfg.get("llama_mmproj", "auto") or "auto").strip()
    host = "0.0.0.0" if (cfg.get("lan_access") or cfg.get("allow_lan_bind")) else "127.0.0.1"

    scanned = _scan_all_models(cfg).get(backend, [])
    entry = next((m for m in scanned if m.get("path") == model_path), None)

    managed: ManagedProcess | None = None
    cleanup_paths: list[Path] = []
    ready_file: Path | None = None
    model_name = backend
    active_model_id = ""
    mag_cli_path = ""
    mag_load_event: threading.Event | None = None

    try:
        if backend == "llama":
            exe = find_llama_server(str(cfg.get("active_llama_dir") or "").strip() or None)
            if not exe and (PROJECT_ROOT / "llama-server.exe").exists():
                exe = str(PROJECT_ROOT / "llama-server.exe")
            if not exe:
                push_log("❌ [llama.cpp] 找不到 llama-server.exe，請先到「設定 → 引擎安裝中心」安裝。")
                return {"ok": False, "error": "找不到 llama-server.exe"}
            if not model_path or not Path(model_path).exists():
                push_log("❌ [llama.cpp] 請先選擇有效的 GGUF 模型檔案。")
                return {"ok": False, "error": "未選擇模型"}

            ensure_mcp_running()
            mp_obj = Path(model_path)
            model_name = mp_obj.name
            active_model_id = model_name
            ot_expr = ""
            if ple_offload:
                ple_info = detect_gguf_ple_ngram_tensors(mp_obj)
                if ple_info.get("has_ple_ngram"):
                    ot_expr = str(ple_info.get("override_tensor") or "")
                    push_log(f"⚡ [PLE/N-gram 卸載] 已啟用 -ot {ot_expr}")

            draft_path = (find_mtp_draft_model(mp_obj) or "") if mtp_enabled else ""
            if draft_path:
                push_log(f"⚡ [MTP/DFlash 加速] 已掛載 Draft：{Path(draft_path).name} ({'RAM: -devd none' if mtp_ram else 'GPU0: -devd CUDA0'})")

            eff_pri = pri_res + (1600 if (draft_path and not mtp_ram) else 0)
            plan = calculate_hardware_plan(gpus, custom_ctx=ctx_size, primary_reserve_mb=eff_pri, secondary_reserve_mb=sec_res)

            if mmproj_mode_raw == "none":
                mm_mode, mm_file = "none", ""
            elif mmproj_mode_raw != "auto" and Path(mmproj_mode_raw).is_file():
                mm_mode, mm_file = "manual", mmproj_mode_raw
            else:
                mm_mode, mm_file = "auto", ""

            cmd = build_llama_command(
                exe_path=exe,
                model_path=model_path,
                port=backend_port,
                ctx_size=ctx_size,
                n_gpu_layers=plan["ngl"],
                parallel_slots=n_slot,
                enable_quant_kv=(kv_type != "fp16"),
                kv_type=kv_type,
                main_gpu=plan["main_gpu"],
                tensor_split=plan["tensor_split"],
                split_mode="layer",
                override_tensor=ot_expr,
                draft_model=draft_path,
                draft_in_ram=mtp_ram,
                lora_path=lora_path,
                mmproj_mode=mm_mode,
                mmproj_path=mm_file,
                host=host,
            )
            reasoning_args = _llama_reasoning_args(exe, reasoning)
            if reasoning_args:
                cmd.extend(reasoning_args)
            else:
                push_log("⚠️ [llama.cpp] 此版本 llama-server 不支援 --reasoning / --reasoning-budget，已略過深度思考參數。")
            push_log(f"🚀 [llama.cpp] 啟動模型：{model_name} | {plan['desc']} | 思考: {'on' if reasoning else 'off'} | 對外 :{public_port} (引擎 :{backend_port})")
            managed = start_managed_llama_server(cmd, port=backend_port, model_name=model_name, below_normal_priority=False)
            with _SETTINGS_LOCK:
                s_cfg = load_settings()
                update_model_profile(s_cfg, model_name, {
                    "ctx_size": ctx_size,
                    "n_slot": n_slot,
                    "kv_type": kv_type,
                    "reasoning": reasoning,
                    "ple_offload": bool(ot_expr),
                    "mtp_enabled": bool(draft_path),
                    "mtp_in_ram": mtp_ram,
                    "lora_path": lora_path,
                })
                s_cfg["llama_reasoning"] = reasoning
                s_cfg["last_model"] = model_path
                save_settings(s_cfg)

        elif backend == "strata":
            strata_cmd = find_strata_cli(cfg.get("strata_cli_path"))
            if not strata_cmd:
                push_log("❌ [Strata] 找不到 strata.cmd，請檢查「設定 → 系統與路徑設定」。")
                return {"ok": False, "error": "找不到 strata.cmd"}
            model_entry = dict(entry["raw"]) if (entry and entry.get("raw")) else {}
            ok, reason = validate_strata_environment(strata_cmd, model_entry, n_slot=n_slot, ctx_size=ctx_size)
            if not ok:
                push_log(f"❌ [Strata] 啟動檢查失敗：{reason}")
                return {"ok": False, "error": reason}
            offline = bool(body.get("offline", cfg.get("strata_offline", False)))
            mcp_url = None if offline else ensure_mcp_running()
            plan = calculate_hardware_plan(gpus, custom_ctx=ctx_size, primary_reserve_mb=pri_res, secondary_reserve_mb=sec_res)
            runtime_path, _ = build_strata_runtime_config(
                model_entry,
                hardware_plan=plan,
                ctx_size=ctx_size,
                kv_type=kv_type if kv_type in {"int8", "fp16", "fp8", "k8v4", "q4_0"} else "int8",
                n_slot=n_slot,
                layer_split=layer_split or None,
                mcp_http_url=mcp_url,
                offline=offline,
                enable_mtp=bool(body.get("mtp_enabled", cfg.get("strata_enable_mtp", True))),
                enable_vision=bool(body.get("enable_vision", cfg.get("strata_enable_vision", True))),
            )
            ready_file = runtime_path.parent / f"strata-ready-{uuid.uuid4().hex[:12]}.json"
            ready_file.unlink(missing_ok=True)
            cleanup_paths = [runtime_path, ready_file]
            cmd = build_strata_serve_command(
                strata_cmd,
                runtime_path,
                host=host,
                port=backend_port,
                n_slot=n_slot,
                offline=offline,
                engine="strata",
                ready_file=ready_file,
                shutdown_timeout=5.0,
                output_format="human",
            )
            model_name = str(model_entry.get("name") or model_entry.get("id") or "strata-model")
            active_model_id = model_name
            push_log(f"🚀 [Strata] 啟動無頭 CLI | 模型: {model_name} | n-slot: {n_slot} | KV: {kv_type} | Port: :{public_port}")
            managed = start_strata_server(cmd, port=backend_port, model_name=model_name, cleanup_paths=cleanup_paths, below_normal_priority=False)
            with _SETTINGS_LOCK:
                s_cfg = load_settings()
                s_cfg["strata_last_model"] = model_name
                save_settings(s_cfg)

        elif backend == "basalt":
            basalt_variant = normalize_basalt_variant(body.get("basalt_variant") or cfg.get("basalt_variant"))
            b_meta = get_basalt_variant_meta(basalt_variant)
            basalt_cmd = find_basalt_cli_for_settings(cfg, variant=basalt_variant, workspace_dir=PROJECT_ROOT)
            if not basalt_cmd:
                msg = f"找不到 {b_meta['label']} 的 basalt.exe（請至「設定 → 引擎安裝與更新中心」安裝 {b_meta['engine_id']}）。"
                push_log(f"❌ [Basalt] {msg}")
                return {"ok": False, "error": msg}
            model_entry = dict(entry["raw"]) if (entry and entry.get("raw")) else {}
            ok, reason, bw_info = validate_basalt_environment(basalt_cmd, model_entry, gpus=gpus, variant=basalt_variant)
            if not ok:
                push_log(f"❌ [Basalt/{basalt_variant}] 啟動檢查失敗：{reason}")
                return {"ok": False, "error": reason}
            bw_gpus = bw_info.get("supported") if isinstance(bw_info.get("supported"), list) else bw_info.get("supported_gpus", [])
            bw_indices = [int(g["index"]) for g in (bw_gpus or []) if isinstance(g, dict) and "index" in g] or [0]
            basalt_ctx = max(8192, int(ctx_size or 65536))
            raw_bv = str(body.get("basalt_vision") or "").strip().lower()
            if raw_bv in ("off", "dynamic", "cpu"):
                basalt_vision_req = raw_bv
            elif mmproj_mode_raw.lower() in ("none", "off"):
                basalt_vision_req = "off"
            elif mmproj_mode_raw.lower() == "cpu":
                basalt_vision_req = "cpu"
            else:
                basalt_vision_req = "dynamic"
            has_b_vision = detect_basalt_has_vision(str(model_entry.get("path") or model_path))
            basalt_vision_eff = basalt_vision_req if (basalt_vision_req in ("dynamic", "cpu") and has_b_vision) else "off"

            basalt_cfg_path = None
            if str(model_entry.get("kind") or "basalt_file") != "basalt_config":
                basalt_cfg_path = build_basalt_runtime_config(
                    model_entry,
                    host=host,
                    port=backend_port,
                    ctx_size=basalt_ctx,
                    kv_type=kv_type or "int8",
                    n_slot=n_slot,
                    gpu_indices=bw_indices,
                    vision_mode=basalt_vision_eff,
                )
                cleanup_paths = [basalt_cfg_path]
            cmd = build_basalt_serve_command(
                basalt_cmd,
                model_entry,
                host=host,
                port=backend_port,
                gpu_indices=bw_indices,
                runtime_config_path=basalt_cfg_path,
            )
            model_name = str(model_entry.get("name") or "basalt-model")
            active_model_id = Path(str(model_entry.get("path") or model_name)).stem
            vis_label = f"{basalt_vision_eff} (內建 mmproj)" if basalt_vision_eff != "off" else "off"
            push_log(f"🚀 [Basalt] 啟動 {b_meta['label']} 引擎 | 模型: {model_name} | Context: {basalt_ctx} | KV: {kv_type or 'int8'} | n-slot: {n_slot} | 視覺: {vis_label} | GPU: {bw_indices} | Port: :{public_port}")
            managed = start_basalt_server(cmd, port=backend_port, model_name=model_name, blackwell_gpu_indices=bw_indices, cleanup_paths=cleanup_paths, below_normal_priority=False)
            with _SETTINGS_LOCK:
                s_cfg = load_settings()
                s_cfg["basalt_variant"] = basalt_variant
                s_cfg["basalt_last_model"] = model_name
                update_model_profile(s_cfg, Path(str(model_entry.get("path") or model_name)).name, {
                    "ctx_size": basalt_ctx,
                    "n_slot": n_slot,
                    "kv_type": kv_type or "int8",
                    "reasoning": reasoning,
                    "basalt_variant": basalt_variant,
                })
                save_settings(s_cfg)

        else:
            ok_env = validate_magnitude_environment() if validate_magnitude_environment else {"ok": False, "issues": ["magnitude_backend 未載入"]}
            if not ok_env.get("ok"):
                err = "; ".join(ok_env.get("issues") or ["找不到 magnitude CLI"])
                push_log(f"❌ [Magnitude] {err}")
                return {"ok": False, "error": err}
            mag_cli_path = str(ok_env["cli_path"])
            cmd = build_magnitude_serve_command(mag_cli_path, port=MAGNITUDE_DEFAULT_PORT)
            public_port = MAGNITUDE_DEFAULT_PORT
            backend_port = MAGNITUDE_DEFAULT_PORT
            raw_meta = (entry.get("raw") or {}) if entry else {}
            model_name = str((entry or {}).get("name") or (Path(model_path).stem if model_path else "Magnitude NVFP4/SSD"))
            active_model_id = str(raw_meta.get("id") or (model_name if entry or model_path else ""))
            mag_load_event = threading.Event()
            push_log(f"⚡ [Magnitude] 啟動 headless service -> http://127.0.0.1:{MAGNITUDE_DEFAULT_PORT}/inference/v1 (模型: {model_name})")
            managed = spawn_managed_process(
                cmd,
                backend="magnitude",
                port=MAGNITUDE_DEFAULT_PORT,
                model_name=model_name,
                below_normal_priority=False,
            )

    except Exception as e:
        push_log(f"❌ 啟動 {backend} 失敗：{e}")
        return {"ok": False, "error": str(e)}

    with _ENG_LOCK:
        _ENG_PROCS[backend] = managed
        _ENG_CLEANUP[backend] = cleanup_paths
        _ENG_RUNTIME.update({
            "active_backend": backend,
            "active_port": public_port,
            "active_model": model_name,
            "active_model_id": active_model_id,
            "active_n_slot": n_slot,
            "manual_stop": False,
            "last_start_body": dict(body),
            "mag_load_event": mag_load_event,
        })
    _write_engine_state(backend, managed.pid, public_port, model_name, n_slot, model_id=active_model_id)

    threading.Thread(
        target=_poll_ready_and_attach_proxy,
        kwargs={
            "backend": backend,
            "managed": managed,
            "public_port": public_port,
            "backend_port": backend_port,
            "ctx_size": ctx_size,
            "n_slot": n_slot,
            "model_name": model_name,
            "lan_host": host,
            "use_proxy": use_proxy,
            "ready_file": ready_file,
            "mag_cli_path": mag_cli_path,
            "mag_model_id": active_model_id if backend == "magnitude" else "",
            "mag_load_event": mag_load_event,
        },
        daemon=True,
    ).start()

    def _stream():
        stdout = managed.stdout
        last_tps_write = 0.0
        if stdout is not None:
            try:
                for line in iter(stdout.readline, ""):
                    s = line.strip()
                    if s:
                        push_log(f"[{backend.upper()}] {s}")
                        obs_tps = None
                        if backend == "llama":
                            obs_tps = parse_tok_s_from_log(s)
                        elif backend == "basalt":
                            m_b = _BASALT_DONE_TPS_RE.search(s)
                            if m_b and int(m_b.group(1)) >= 20:
                                obs_tps = float(m_b.group(2))
                        elif backend in ("strata", "magnitude") and ("done" in s.lower() or "decode" in s.lower()):
                            m_s = _STRATA_TPS_RE.search(s)
                            if m_s:
                                obs_tps = float(m_s.group(1))

                        if obs_tps is not None and obs_tps >= 1.0:
                            now_ts = time.monotonic()
                            if now_ts - last_tps_write >= 2.0:
                                last_tps_write = now_ts
                                try:
                                    if backend == "llama":
                                        with _SETTINGS_LOCK:
                                            cur_cfg = load_settings()
                                            record_model_tps(cur_cfg, model_name, obs_tps)
                                            save_settings(cur_cfg)
                                    if _record_observed_speed is not None and estimate_three_engines is not None:
                                        est_gb = float((entry or {}).get("size_gb") or 0.0)
                                        if est_gb >= 0.5:
                                            pred = estimate_three_engines(model_name, est_gb, _hardware_snapshot()["gpus"], _hardware_snapshot()["ram_total_gb"]).get(backend)
                                            if pred and pred.tok_s >= 1.0:
                                                _record_observed_speed(backend, model_name, obs_tps, pred.tok_s)
                                except Exception:
                                    pass
                    if managed.poll() is not None:
                        break
            except Exception:
                pass
        rc = managed.poll()
        is_current = False
        should_restart = False
        restart_body: dict = {}
        restart_attempt = 0
        with _ENG_LOCK:
            if _ENG_PROCS.get(backend) is managed:
                is_current = True
                _ENG_PROCS[backend] = None
                if _ENG_RUNTIME["active_backend"] == backend:
                    _ENG_RUNTIME["active_backend"] = None
                    _ENG_RUNTIME["active_model"] = ""
                    _ENG_RUNTIME["active_model_id"] = ""
                    _ENG_RUNTIME["mag_load_event"] = None
        push_log(f"⏹ [{backend.upper()}] 進程結束 (code={rc})")

        if is_current:
            _stop_compaction_proxy()
            _clear_engine_state()
            # auto_restart parity — strictly scoped to current engine instance
            try:
                cur_cfg = load_settings()
            except Exception:
                cur_cfg = {}
            with _ENG_LOCK:
                if (
                    not _SHUTTING_DOWN
                    and not _ENG_RUNTIME["manual_stop"]
                    and cur_cfg.get("auto_restart", False)
                    and _ENG_RUNTIME["auto_restart_count"] < 2
                    and _ENG_RUNTIME.get("last_start_body")
                    and not any(mp is not None and mp.poll() is None for mp in _ENG_PROCS.values())
                ):
                    _ENG_RUNTIME["auto_restart_count"] += 1
                    restart_attempt = int(_ENG_RUNTIME["auto_restart_count"])
                    restart_body = dict(_ENG_RUNTIME["last_start_body"])
                    should_restart = True
            if should_restart:
                push_log(f"🔄 [auto_restart] 偵測到 {backend} 非預期結束，2 秒後嘗試自動重啟（{restart_attempt}/2）...")
                time.sleep(2.0)
                with _ENG_LOCK:
                    still_clear = (
                        not _SHUTTING_DOWN
                        and not _ENG_RUNTIME["manual_stop"]
                        and not any(mp is not None and mp.poll() is None for mp in _ENG_PROCS.values())
                    )
                if still_clear:
                    _toggle_engine(restart_body)

    threading.Thread(target=_stream, daemon=True).start()
    return {
        "ok": True,
        "status": "ONLINE",
        "statuses": _engine_status_map(),
        "active_port": public_port,
        "active_backend": backend,
    }


def _toggle_ngrok(body: dict) -> dict:
    global _NGROK_PUBLIC_URL, _NGROK_ERR
    if _NGROK_MANAGER.is_running:
        res = _NGROK_MANAGER.stop()
        _NGROK_PUBLIC_URL = ""
        _NGROK_ERR = ""
        push_log("🛑 已關閉 ngrok 穿透通道。")
        return {"ok": bool(res.get("ok", True)), "running": False, "url": ""}

    port = int(body.get("port") or _ENG_RUNTIME.get("active_port") or 8080)
    domain = str(body.get("domain") or load_settings().get("ngrok_domain") or "").strip()
    res = _NGROK_MANAGER.start(port, domain=domain, timeout_secs=12)
    if res.get("ok"):
        _NGROK_PUBLIC_URL = str(res.get("public_url") or (f"https://{domain}" if domain else f"http://127.0.0.1:{port}"))
        _NGROK_ERR = ""
        push_log(f"🌐 [ngrok] 通道已綁定 localhost:{port} (--host-header=rewrite) → {_NGROK_PUBLIC_URL}")
        return {"ok": True, "running": True, "url": _NGROK_PUBLIC_URL}
    _NGROK_PUBLIC_URL = ""
    _NGROK_ERR = str(res.get("error") or "啟動失敗")
    push_log(f"❌ [ngrok] {_NGROK_ERR}")
    return {"ok": False, "running": False, "error": _NGROK_ERR}


def _is_mcp_running() -> bool:
    with _MCP_LOCK:
        p = _MCP_STATE.get("proc")
        alive = p is not None and p.poll() is None
        _MCP_STATE["running"] = alive
        if not alive:
            _MCP_STATE["proc"] = None
        return alive


def ensure_mcp_running() -> str | None:
    if _SHUTTING_DOWN:
        return None
    with _MCP_LOCK:
        p = _MCP_STATE.get("proc")
        if p is not None and p.poll() is None:
            return f"http://127.0.0.1:{_MCP_STATE['port']}/mcp"
        try:
            port = find_available_port(8765)
        except RuntimeError as exc:
            push_log(f"❌ [MCP] 找不到可用埠位：{exc}")
            return None
        try:
            bind_host = _nova_service_bind_host()
            proc = spawn_managed_process(
                [sys.executable, "-u", "-m", "tools.mcp_server", "--http", "--host", bind_host, "--port", str(port), "--parent-pid", str(os.getpid())],
                cwd=PROJECT_ROOT,
                below_normal_priority=False,
                backend="mcp",
                port=port,
                model_name="pan-tools-mcp",
            )
        except Exception as exc:
            push_log(f"❌ [MCP] 啟動本地 MCP Server 失敗：{exc}")
            return None
        _MCP_STATE.update({"proc": proc, "port": port, "running": True})

    _start_pipe_drain_thread(proc, "MCP", _MCP_LOCK, _MCP_STATE)
    ok_up, rc = _wait_mcp_startup(proc, port, timeout_s=1.5)
    if not ok_up:
        with _MCP_LOCK:
            if _MCP_STATE.get("proc") is proc:
                _MCP_STATE["proc"] = None
                _MCP_STATE["running"] = False
        _stop_proc_cleanly(proc, graceful_timeout_s=0.5)
        push_log(f"❌ [MCP] 本地 MCP Server 啟動後立即退出 (code={rc})")
        return None
    url = f"http://127.0.0.1:{port}/mcp"
    push_log(f"🧩 [MCP] 本地 MCP Server 已啟動 ({url})")
    return url


def _toggle_mcp() -> dict:
    stop_proc = None
    with _MCP_LOCK:
        p = _MCP_STATE.get("proc")
        if p is not None and p.poll() is None:
            _MCP_STATE["proc"] = None
            _MCP_STATE["running"] = False
            stop_proc = p
    if stop_proc is not None:
        _stop_proc_cleanly(stop_proc, graceful_timeout_s=1.5)
        push_log("🛑 [MCP] 本地 MCP Server 已停止。")
        return {"ok": True, "running": False, "mcp": _get_mcp()}
    url = ensure_mcp_running()
    return {"ok": bool(url), "running": bool(url), "mcp": _get_mcp()}


def _list_all_models_for_schedule() -> list[dict]:
    cfg = load_settings()
    models = _scan_all_models(cfg)
    has_llama = bool(find_llama_server(str(cfg.get("active_llama_dir") or "").strip() or None) or (PROJECT_ROOT / "llama-server.exe").is_file())
    has_strata = bool(find_strata_cli(cfg.get("strata_cli_path")))
    has_mag = bool(find_magnitude_cli()) if find_magnitude_cli else False
    has_basalt = bool(find_basalt_cli(cfg.get("basalt_cli_path")))
    has_bw = bool(partition_blackwell_gpus(_hardware_snapshot()["gpus"]).get("supported"))

    def _judge(path_str: str, kind_str: str, fb: str) -> tuple[str, str]:
        if _rust_ext is not None and hasattr(_rust_ext, "select_best_engine_for_model"):
            try:
                return _rust_ext.select_best_engine_for_model(
                    path_str, kind_str, has_llama, has_strata, has_mag, has_basalt, has_bw
                )
            except Exception:
                pass
        return fb, ""

    out: list[dict] = []
    seen: set[str] = set()
    for m in models["all"]:
        kind = m["kind"]
        if kind == "magnitude":
            raw_id = str((m.get("raw") or {}).get("id") or m["name"])
            eng = "magnitude"
            reason = "Magnitude NVFP4 / VRAM+RAM+SSD 串流"
            target_id = raw_id
        else:
            fb = "llama.cpp" if kind == "llama" else kind
            eng, reason = _judge(m["path"], "gguf" if kind == "llama" else kind, fb)
            target_id = m["name"] if kind in {"strata", "basalt"} else m["path"]
        val = f"model::{eng}::{target_id}"
        if val in seen:
            continue
        seen.add(val)
        drive = f"[{m['path'][:2]}] " if len(m["path"]) >= 2 and m["path"][1] == ":" else ""
        sz_txt = f" ({m['size_gb']} GB)" if m["size_gb"] > 0 else ""
        tag = "⚡ Magnitude" if eng == "magnitude" else f"Rust ➔ {eng}"
        out.append({
            "engine": eng,
            "label": f"[{tag}] {drive}{m['name']}{sz_txt}",
            "value": val,
            "reason": reason,
        })
    return out


def _get_schedule() -> dict:
    if load_schedule_store:
        store = load_schedule_store()
    else:
        p = PROJECT_ROOT / "config" / "scheduled_tasks.json"
        store = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"tasks": [], "channels": []}
    store["model_options"] = _list_all_models_for_schedule()
    return store


def _save_schedule(store: dict) -> None:
    clean = {"tasks": store.get("tasks", []), "channels": store.get("channels", [])}
    if save_schedule_store:
        save_schedule_store(clean)
    else:
        p = PROJECT_ROOT / "config" / "scheduled_tasks.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")


def _wait_active_port_ready(port: int, timeout_s: float = 90.0, backend: str = "") -> bool:
    deadline = time.monotonic() + timeout_s
    bk = str(backend or _ENG_RUNTIME.get("active_backend") or "").lower()
    if bk == "magnitude":
        probe_urls = (f"http://127.0.0.1:{port}/inference/v1/models", f"http://127.0.0.1:{port}/health")
        headers = {"Authorization": f"Bearer {get_magnitude_api_key()}"} if get_magnitude_api_key else {}
    else:
        probe_urls = (f"http://127.0.0.1:{port}/health", f"http://127.0.0.1:{port}/v1/models")
        headers = {}
    while time.monotonic() < deadline and not _SHUTTING_DOWN:
        for url in probe_urls:
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
        with _ENG_LOCK:
            any_alive = any(mp is not None and mp.poll() is None for mp in _ENG_PROCS.values())
        if not any_alive:
            return False
        time.sleep(1.0)
    return False


def _warmup_engine_weights(port: int, backend: str = "", timeout_s: float = 120.0) -> bool:
    """For lazy-loaded engines (e.g. Basalt), force weights into VRAM/RAM with a 1-token warmup call before task start."""
    bk = str(backend or _ENG_RUNTIME.get("active_backend") or "").lower()
    if bk != "basalt":
        return True
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    model_id = str(_ENG_RUNTIME.get("active_model_id") or "local-model")
    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    push_log(f"🔥 [排程預熱] 正在將 {bk} 模型權重載入顯存/記憶體（請稍候約 10–25 秒）...")
    try:
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status == 200:
                resp.read(512)
                push_log(f"✅ [排程預熱] {bk} 模型權重已完全載入就緒，開始執行定時任務！")
                return True
    except Exception as exc:
        push_log(f"⚠️ [排程預熱] 權重預熱回應異常（將繼續嘗試執行任務）：{exc}")
    with _ENG_LOCK:
        mp = _ENG_PROCS.get(bk)
        return mp is not None and mp.poll() is None


def _run_schedule_task_now(task_id: str) -> dict:
    if not _SCHED_RUN_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "目前已有排程任務正在執行中"}
    try:
        store = _get_schedule()
        task = next((t for t in store.get("tasks", []) if t.get("id") == task_id), None)
        if not task:
            _SCHED_RUN_LOCK.release()
            return {"ok": False, "error": "找不到指定任務"}

        push_log(f"⏰ 開始執行定時任務：{task.get('name', task_id)}")

        def _worker():
            auto_started = False
            ok = False
            output = ""
            push_logs: list = []
            ts = datetime.now().isoformat(timespec="seconds")
            try:
                mode = str(task.get("model_mode") or "local_current")
                mode_error = ""
                if mode not in {"custom_openai", "custom_api"}:
                    statuses = _engine_status_map()
                    any_running = any(statuses.get(k) == "ONLINE" for k in ("llama", "strata", "magnitude", "basalt"))
                    if not any_running and task.get("auto_start_local", task.get("auto_start_model", True)):
                        start_body = None
                        if mode.startswith("model::") or mode.startswith("auto:"):
                            parts = mode.split("::", 2) if mode.startswith("model::") else mode.split(":", 2)
                            if len(parts) < 3 or not parts[1].strip() or not parts[2].strip():
                                mode_error = f"無效的模型排程格式：{mode}"
                                push_log(f"❌ [排程判斷器] {mode_error}")
                            else:
                                eng = parts[1].strip()
                                target = parts[2].strip()
                                eng_key = "llama" if eng == "llama.cpp" else eng
                                models = _scan_all_models(load_settings())
                                match = next(
                                    (
                                        m
                                        for m in models.get(eng_key, [])
                                        if m["path"] == target
                                        or m["name"] == target
                                        or str((m.get("raw") or {}).get("id") or "") == target
                                    ),
                                    None,
                                )
                                if match:
                                    start_body = {"backend": eng_key, "model_path": match["path"]}
                                    push_log(f"🦀 [排程判斷器] 自動指派並啟動 {eng_key} ➔ {match['name']}")
                                else:
                                    mode_error = f"找不到排程指定的模型：{eng_key} / {target}"
                                    push_log(f"⚠️ [排程判斷器] {mode_error}")
                        else:
                            models = _scan_all_models(load_settings())
                            if models["llama"]:
                                start_body = {"backend": "llama", "model_path": models["llama"][0]["path"]}
                        if start_body:
                            cfg_now = load_settings()
                            bk_target = str(start_body.get("backend") or "llama").lower()
                            prof = get_model_profile(cfg_now, Path(str(start_body["model_path"])).name) or {}
                            min_ctx = 65536 if bk_target in ("basalt", "strata", "magnitude") else 32768
                            saved_ctx = int(prof.get("ctx_size") or 0)
                            start_body["ctx_size"] = max(min_ctx, saved_ctx)
                            start_body["n_slot"] = 1
                            start_body["kv_type"] = str(prof.get("kv_type") or ("int8" if bk_target in ("basalt", "strata") else "q8_0"))
                            push_log(
                                f"⚙️ [排程自動啟動] 參數配置：{bk_target} | Context={start_body['ctx_size']} | "
                                f"n-slot={start_body['n_slot']} | KV={start_body['kv_type']}"
                            )
                            res = _toggle_engine(start_body)
                            if not res.get("ok"):
                                mode_error = f"排程自動啟動 {bk_target} 失敗：{res.get('error') or '未知錯誤'}"
                                push_log(f"❌ [排程自動啟動] {mode_error}")
                            else:
                                auto_started = True
                                bk_started = bk_target
                                wait_port = int(res.get("active_port") or _ENG_RUNTIME["active_port"] or 8080)
                                push_log(f"⏳ [排程自動啟動] 等待 {bk_started} 端點 :{wait_port} 就緒...")
                                ready = _wait_active_port_ready(
                                    wait_port,
                                    timeout_s=180.0,
                                    backend=bk_started,
                                )
                                if not ready:
                                    mode_error = f"本地引擎 {bk_started} 未能在 180 秒內進入就緒狀態（請檢查日誌）"
                                    push_log(f"❌ [排程自動啟動] {mode_error}")
                                elif bk_started == "magnitude":
                                    ev = _ENG_RUNTIME.get("mag_load_event")
                                    if isinstance(ev, threading.Event):
                                        ev.wait(timeout=120.0)
                                    elif build_magnitude_load_command and validate_magnitude_environment:
                                        env_info = validate_magnitude_environment()
                                        mid = str(_ENG_RUNTIME.get("active_model_id") or "")
                                        if env_info.get("ok") and mid:
                                            _load_magnitude_model(str(env_info["cli_path"]), mid)
                                else:
                                    if not _warmup_engine_weights(wait_port, backend=bk_started, timeout_s=120.0):
                                        mode_error = f"本地引擎 {bk_started} 載入模型權重失敗或進程已中止"
                                        push_log(f"❌ [排程自動啟動] {mode_error}")

                if mode_error:
                    ok, output = False, mode_error
                else:
                    active_bk = str(_ENG_RUNTIME.get("active_backend") or "").lower()
                    api_port = int(_ENG_RUNTIME.get("active_port") or 8080)
                    if active_bk == "magnitude":
                        local_base = get_magnitude_api_base(api_port) if get_magnitude_api_base else f"http://127.0.0.1:{api_port}/inference/v1"
                        local_key = get_magnitude_api_key() if get_magnitude_api_key else "sk-local"
                        local_model = str(_ENG_RUNTIME.get("active_model_id") or _ENG_RUNTIME.get("active_model") or "local-model")
                    else:
                        local_base = f"http://127.0.0.1:{api_port}"
                        local_key = "sk-local"
                        local_model = "local-model"
                    ts = datetime.now().isoformat(timespec="seconds")

                    # Normalize custom_openai field names between 1.5 and 2.0
                    norm_task = dict(task)
                    if norm_task.get("model_mode") == "custom_api":
                        norm_task["model_mode"] = "custom_openai"
                        norm_task.setdefault("custom_base_url", norm_task.get("custom_api_base", ""))
                        norm_task.setdefault("custom_model", norm_task.get("custom_api_model", ""))
                    norm_task.setdefault("notify_on_failure", norm_task.get("notify_on_fail", True))

                    if execute_task_with_nanobot_or_local:
                        ok, output = execute_task_with_nanobot_or_local(
                            norm_task,
                            local_api_base=local_base,
                            local_model_name=local_model,
                            local_api_key=local_key,
                        )
                    else:
                        ok, output = False, "scheduled_agent 模組未載入"

                    if dispatch_task_notifications:
                        push_logs = dispatch_task_notifications(norm_task, store.get("channels") or [], ok=ok, output=output)
                    for pl in push_logs:
                        push_log(f"📤 [推播] {pl}")
            except Exception as exc:
                ok = False
                output = f"排程執行異常：{exc}"
                push_log(f"❌ 定時任務異常：{task.get('name', task_id)} ({exc})")
            finally:
                try:
                    with _SCHED_STORE_LOCK:
                        cur = _get_schedule()
                        for t in cur.get("tasks", []):
                            if t.get("id") == task_id:
                                t["last_status"] = "上次成功" if ok else "上次失敗"
                                t["last_run_at"] = ts
                                if str(t.get("schedule_type") or "").lower() == "once":
                                    t["enabled"] = False
                                if t.get("save_result", True):
                                    t.setdefault("results", []).insert(0, {
                                        "timestamp": ts,
                                        "ok": ok,
                                        "output": str(output)[:8000],
                                        "push_logs": push_logs,
                                    })
                                    t["results"] = t["results"][:30]
                        _save_schedule(cur)
                except Exception as save_exc:
                    push_log(f"⚠️ 儲存排程執行結果失敗：{save_exc}")
                push_log(f"{'✅' if ok else '❌'} 定時任務完成：{task.get('name')} ({'成功' if ok else '失敗'})")
                if auto_started and task.get("auto_stop_after", task.get("auto_stop_model", False)):
                    _stop_all_engines("schedule_auto_stop")
                _SCHED_RUN_LOCK.release()

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True}
    except Exception as exc:
        try:
            _SCHED_RUN_LOCK.release()
        except RuntimeError:
            pass
        push_log(f"❌ 啟動排程任務失敗：{exc}")
        return {"ok": False, "error": str(exc)}


def _schedule_poll_loop() -> None:
    # Startup grace delay so hardware snapshot, model scan, MCP, and router initialize before catchup tasks
    for _ in range(6):
        if _SHUTTING_DOWN:
            return
        time.sleep(1.0)
    while not _SHUTTING_DOWN:
        try:
            if is_task_due:
                store = _get_schedule()
                now = datetime.now()
                for t in store.get("tasks", []):
                    if is_task_due(t, now=now, catchup_hours=12) and not _SCHED_RUN_LOCK.locked():
                        _run_schedule_task_now(str(t.get("id") or ""))
                        break
        except Exception:
            pass
        for _ in range(30):
            if _SHUTTING_DOWN:
                break
            time.sleep(1.0)


# --- Tailscale Remote Control Server ---
def _get_tailscale_status_payload() -> dict:
    cfg = load_settings()
    now = time.monotonic()
    if _TS_CACHE["data"] is None or (now - _TS_CACHE["ts"] > 10.0):
        try:
            _TS_CACHE["data"] = get_tailscale_status()
        except Exception as exc:
            _TS_CACHE["data"] = {"installed": False, "running": False, "self_ip": "", "peers": [], "error": str(exc)}
        _TS_CACHE["ts"] = now
    ts = dict(_TS_CACHE["data"] or {})
    port = int(cfg.get("remote_app_port", 8780) or 8780)
    token = str(cfg.get("remote_app_token") or cfg.get("admin_secret_key") or "").strip()
    if not token:
        token = uuid.uuid4().hex[:16]
        cfg["remote_app_token"] = token
        save_settings(cfg)
    running = bool(_REMOTE_SERVER and _REMOTE_SERVER.is_running())
    ip = str(ts.get("self_ip") or "")
    url = f"http://{ip or '127.0.0.1'}:{port}/?token={token}" if token else f"http://{ip or '127.0.0.1'}:{port}/"
    return {
        "installed": bool(ts.get("installed")),
        "connected": bool(ts.get("running")),
        "running": running,
        "ip": ip,
        "self_name": ts.get("self_name", ""),
        "peers": [p for p in (ts.get("peers") or []) if p.get("online")][:6],
        "port": port,
        "token": token,
        "enabled": bool(cfg.get("remote_app_enabled", True)),
        "url": url,
        "error": ts.get("error", ""),
    }


def _get_remote_snapshot() -> dict:
    cfg = load_settings()
    hw = _hardware_snapshot()
    models = _scan_all_models(cfg)
    sched = _get_schedule()
    tasks = [
        {
            "id": t.get("id"),
            "name": t.get("name"),
            "enabled": bool(t.get("enabled", True)),
            "schedule": t.get("time") or t.get("time_str") or "",
            "last_status": t.get("last_status") or "",
            "last_run_at": t.get("last_run_at") or "",
            "last_output": str((t.get("results") or [{}])[0].get("output") or "")[:240],
        }
        for t in sched.get("tasks", [])
    ]
    gpus = hw.get("gpus") or []
    vram_used = sum(float(g.get("used_gb", 0) or 0) for g in gpus)
    return {
        "active_backend": _ENG_RUNTIME["active_backend"],
        "active_port": int(_ENG_RUNTIME["active_port"] or 0) if _ENG_RUNTIME["active_backend"] else 0,
        "active_model": _ENG_RUNTIME["active_model"],
        "hardware": hw,
        "memory_bars": {
            "vram_used_gb": round(vram_used, 2),
            "vram_usable_gb": round(max(1.0, hw["total_vram_gb"] - 1.5), 2),
            "ram_used_gb": round(max(0.0, hw["ram_total_gb"] - hw["ram_avail_gb"]), 2),
            "ram_total_gb": hw["ram_total_gb"],
            "ssd_spill_gb": 0.0,
        },
        "connections": {
            "tailscale_url": str(_get_tailscale_status_payload().get("url") or "").split("?", 1)[0],
            "ngrok_running": _NGROK_MANAGER.is_running,
            "ngrok_domain": str(cfg.get("ngrok_domain") or ""),
            "mcp_running": _is_mcp_running(),
            "mcp_port": int(_MCP_STATE["port"]),
            "admin_key": "",
            "admin_key_set": bool(cfg.get("admin_secret_key")),
        },
        "settings": {
            "model_roots": models["models_dirs"],
            "auto_restart": bool(cfg.get("auto_restart", False)),
            "lan_access": bool(cfg.get("lan_access", False)),
            "primary_reserve_mb": int(cfg.get("primary_gpu_reserve_mb") or 1024),
            "secondary_reserve_mb": int(cfg.get("secondary_gpu_reserve_mb") or 512),
        },
        "models": {
            "llama.cpp": [{"id": m["path"], "label": m["name"]} for m in models["llama"]],
            "strata": [{"id": m["name"], "label": m["name"]} for m in models["strata"]],
            "basalt": [{"id": m["name"], "label": m["name"]} for m in models["basalt"]],
        },
        "tasks": tasks,
        "logs": _EVENT_LOGS[-50:],
    }


def _dispatch_remote_action(action: str, payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "Invalid payload"}
    if action == "stop_engine":
        _stop_all_engines("remote")
        return {"ok": True, "message": "已停止推論引擎"}
    if action == "start_engine":
        backend = str(payload.get("backend") or "llama.cpp")
        bkey = "llama" if "llama" in backend else backend
        try:
            ctx_val = int(payload.get("ctx_size") or 32768)
        except (ValueError, TypeError):
            return {"ok": False, "error": "無效的 ctx_size 數值"}
        res = _toggle_engine({
            "backend": bkey,
            "model_path": str(payload.get("model_id") or ""),
            "ctx_size": ctx_val,
        })
        return res if isinstance(res, dict) else {"ok": True, "message": "已送出啟動指令"}
    if action == "run_schedule":
        return _run_schedule_task_now(str(payload.get("task_id") or payload.get("id") or ""))
    if action == "toggle_schedule":
        tid = str(payload.get("task_id") or payload.get("id") or "").strip()
        if not tid:
            return {"ok": False, "error": "缺少 task_id"}
        enabled = bool(payload.get("enabled", True))
        with _SCHED_STORE_LOCK:
            store = _get_schedule()
            matched = False
            for t in store.get("tasks", []):
                if t.get("id") == tid:
                    t["enabled"] = enabled
                    matched = True
                    break
            if not matched:
                return {"ok": False, "error": f"找不到排程任務：{tid}"}
            _save_schedule(store)
        push_log(f"📱 [遠端遙控] 排程 {tid} 已{'啟用' if enabled else '停用'}")
        return {"ok": True, "id": tid, "enabled": enabled}
    if action == "save_remote_cfg":
        with _SETTINGS_LOCK:
            cfg = load_settings()
            if "primary_reserve_mb" in payload:
                try:
                    pri = max(1024, int(payload["primary_reserve_mb"]))
                    cfg["primary_gpu_reserve_mb"] = pri
                    cfg["strata_primary_reserve_mb"] = pri
                except (ValueError, TypeError):
                    return {"ok": False, "error": "無效的 primary_reserve_mb"}
            if "secondary_reserve_mb" in payload:
                try:
                    sec = max(0, min(512, int(payload["secondary_reserve_mb"])))
                    cfg["secondary_gpu_reserve_mb"] = sec
                    cfg["strata_secondary_reserve_mb"] = sec
                except (ValueError, TypeError):
                    return {"ok": False, "error": "無效的 secondary_reserve_mb"}
            if "auto_restart" in payload:
                cfg["auto_restart"] = bool(payload["auto_restart"])
            if "lan_access" in payload:
                cfg["lan_access"] = bool(payload["lan_access"])
            save_settings(cfg)
        push_log("📱 [遠端遙控] 已儲存系統設定")
        return {"ok": True, "message": "遠端設定已儲存"}
    if action == "toggle_ngrok":
        return _toggle_ngrok(payload)
    if action == "restart_mcp":
        if _is_mcp_running():
            _toggle_mcp()
        return _toggle_mcp()
    return {"ok": False, "error": f"不支援的遠端指令：{action}"}


def _start_remote_server() -> dict:
    global _REMOTE_SERVER
    with _REMOTE_LOCK:
        if _REMOTE_SERVER is not None and _REMOTE_SERVER.is_running():
            return _get_tailscale_status_payload()
        cfg = load_settings()
        port = int(cfg.get("remote_app_port", 8780) or 8780)
        token = str(cfg.get("remote_app_token") or cfg.get("admin_secret_key") or "").strip()
        try:
            srv = RemoteControlServer(
                host="0.0.0.0",
                port=port,
                token=token,
                get_status_cb=_get_remote_snapshot,
                dispatch_action_cb=_dispatch_remote_action,
            )
            bound = srv.start()
            _REMOTE_SERVER = srv
            push_log(f"📡 [Tailscale Remote] 遠端遙控 PWA 已就緒 (:{bound})")
        except Exception as exc:
            push_log(f"⚠️ [Tailscale Remote] 啟動失敗：{exc}")
    return _get_tailscale_status_payload()


def _toggle_remote_server() -> dict:
    global _REMOTE_SERVER
    with _REMOTE_LOCK:
        if _REMOTE_SERVER is not None and _REMOTE_SERVER.is_running():
            _REMOTE_SERVER.stop()
            _REMOTE_SERVER = None
            push_log("🛑 [Tailscale Remote] 遠端遙控伺服器已停止。")
            return _get_tailscale_status_payload()
    return _start_remote_server()


_ENGINES_CACHE_LOCK = threading.Lock()
_ENGINES_PROBE_LOCK = threading.Lock()
_ENGINES_CACHE_DATA: Optional[dict] = None
_ENGINES_CACHE_TS: float = 0.0
_ENGINES_CACHE_UPDATED_AT: float = 0.0
_ENGINES_CACHE_STALE: bool = True
_ENGINES_CACHE_DISK_PATH = PROJECT_ROOT / "config" / "engines_status_cache.json"
_ENGINES_BG_REFRESH_INTERVAL_S: float = 600.0
_ENGINES_BG_SCANNING: bool = False
_ENGINES_BG_STARTED_AT: float = 0.0


def _load_engines_disk_snapshot() -> Optional[dict]:
    """Load persisted engine status snapshot (<1ms) so cold-start UI renders immediately."""
    try:
        if _ENGINES_CACHE_DISK_PATH.is_file():
            data = json.loads(_ENGINES_CACHE_DISK_PATH.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(data, dict) and isinstance(data.get("engines"), dict) and data["engines"]:
                return {
                    "engines": data["engines"],
                    "llama_versions": data.get("llama_versions") if isinstance(data.get("llama_versions"), list) else [],
                    "active_llama_dir": str(data.get("active_llama_dir") or ""),
                    "updated_at": float(data.get("updated_at") or 0.0),
                }
    except Exception:
        pass
    return None


def _save_engines_disk_snapshot(payload: dict) -> None:
    try:
        _ENGINES_CACHE_DISK_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _ENGINES_CACHE_DISK_PATH.with_suffix(".tmp")
        clean = {
            "engines": payload.get("engines") or {},
            "llama_versions": payload.get("llama_versions") or [],
            "active_llama_dir": str(payload.get("active_llama_dir") or ""),
            "updated_at": float(payload.get("updated_at") or round(time.time(), 1)),
        }
        tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(_ENGINES_CACHE_DISK_PATH)
    except Exception:
        pass


def _refresh_engines_status_now() -> dict:
    """Run full parallel engine probe (single-flight, bounded wait), update memory cache and disk snapshot."""
    global _ENGINES_CACHE_DATA, _ENGINES_CACHE_TS, _ENGINES_CACHE_UPDATED_AT, _ENGINES_CACHE_STALE
    global _ENGINES_BG_SCANNING, _ENGINES_BG_STARTED_AT
    acquired = _ENGINES_PROBE_LOCK.acquire(blocking=False)
    if not acquired:
        with _ENGINES_CACHE_LOCK:
            if _ENGINES_CACHE_DATA is not None:
                return dict(_ENGINES_CACHE_DATA)
        return {"engines": {}, "llama_versions": [], "active_llama_dir": "", "updated_at": 0.0}
    with _ENGINES_CACHE_LOCK:
        _ENGINES_BG_SCANNING = True
        _ENGINES_BG_STARTED_AT = time.monotonic()
    try:
        cfg = load_settings()
        statuses = {}
        llama_versions = []
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            f_st = pool.submit(detect_engine_statuses, cfg=cfg, workspace_dir=PROJECT_ROOT) if detect_engine_statuses else None
            f_lv = pool.submit(list_installed_llama_versions, PROJECT_ROOT) if list_installed_llama_versions else None
            if f_st is not None:
                try:
                    statuses = f_st.result(timeout=8.5)
                except Exception as exc:
                    push_log(f"⚠️ [引擎掃描] detect_engine_statuses 逾時或異常：{exc}")
            if f_lv is not None:
                try:
                    llama_versions = f_lv.result(timeout=4.0)
                except Exception as exc:
                    push_log(f"⚠️ [引擎掃描] list_installed_llama_versions 逾時或異常：{exc}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if not statuses and detect_engine_statuses_fast:
            try:
                statuses = detect_engine_statuses_fast(cfg=cfg, workspace_dir=PROJECT_ROOT)
            except Exception:
                statuses = {}
        if not llama_versions and list_installed_llama_versions:
            try:
                llama_versions = list_installed_llama_versions(PROJECT_ROOT, fast=True)
            except Exception:
                llama_versions = []

        now_wall = round(time.time(), 1)
        base_payload = {
            "engines": statuses,
            "llama_versions": llama_versions,
            "active_llama_dir": str(cfg.get("active_llama_dir") or ""),
            "updated_at": now_wall,
        }
        with _ENGINES_CACHE_LOCK:
            _ENGINES_CACHE_DATA = dict(base_payload)
            _ENGINES_CACHE_TS = time.monotonic()
            _ENGINES_CACHE_UPDATED_AT = now_wall
            _ENGINES_CACHE_STALE = False
        _save_engines_disk_snapshot(base_payload)
        return base_payload
    finally:
        with _ENGINES_CACHE_LOCK:
            _ENGINES_BG_SCANNING = False
            _ENGINES_BG_STARTED_AT = 0.0
        _ENGINES_PROBE_LOCK.release()


def _trigger_engines_bg_refresh() -> None:
    global _ENGINES_BG_SCANNING
    with _ENGINES_CACHE_LOCK:
        if _ENGINES_BG_SCANNING:
            # Watchdog: only suppress if the active scan started less than 25s ago
            if _ENGINES_BG_STARTED_AT > 0 and (time.monotonic() - _ENGINES_BG_STARTED_AT) < 25.0:
                return
            _ENGINES_BG_SCANNING = False
    threading.Thread(target=_refresh_engines_status_now, name="EngineProbeRefresh", daemon=True).start()


def _invalidate_engines_cache() -> None:
    """Keep existing cache readable (zero blank UI) and refresh asynchronously in background."""
    global _ENGINES_CACHE_STALE
    with _ENGINES_CACHE_LOCK:
        _ENGINES_CACHE_STALE = True
    _trigger_engines_bg_refresh()


def _engine_probe_daemon_loop() -> None:
    """Dedicated background daemon: probes immediately at startup, then refreshes quietly every 10 min."""
    try:
        _refresh_engines_status_now()
    except Exception:
        pass
    while True:
        time.sleep(_ENGINES_BG_REFRESH_INTERVAL_S)
        try:
            _refresh_engines_status_now()
        except Exception:
            pass


def _finalize_engines_response(payload: dict, *, stale: bool = False) -> dict:
    out = {
        "engines": dict(payload.get("engines") or {}),
        "llama_versions": list(payload.get("llama_versions") or []),
        "active_llama_dir": str(payload.get("active_llama_dir") or ""),
        "updated_at": float(payload.get("updated_at") or 0.0),
    }
    with _ENGINES_CACHE_LOCK:
        out["scanning"] = bool(_ENGINES_BG_SCANNING)
        out["stale"] = bool(stale or _ENGINES_CACHE_STALE)
    with _INST_LOCK:
        out["progress"] = dict(_INST_PROGRESS)
    return out


def _ensure_basalt_variant_entries(payload: dict) -> dict:
    """Backfill basalt_ada / basalt_ampere keys when hydrating an older disk cache snapshot."""
    eng_map = payload.get("engines")
    if not isinstance(eng_map, dict):
        return payload
    if "basalt_ada" in eng_map and "basalt_ampere" in eng_map:
        return payload
    if detect_engine_statuses_fast:
        try:
            fast_fill = detect_engine_statuses_fast(cfg=load_settings(), workspace_dir=PROJECT_ROOT)
            merged = dict(eng_map)
            for k in ("basalt_ada", "basalt_ampere"):
                if k not in merged and k in fast_fill:
                    merged[k] = fast_fill[k]
            payload = dict(payload)
            payload["engines"] = merged
        except Exception:
            pass
    _trigger_engines_bg_refresh()
    return payload


def _get_engines_status(force: bool = False) -> dict:
    """Non-blocking (<200ms guaranteed) engine status getter. `force=True` triggers async refresh."""
    global _ENGINES_CACHE_DATA, _ENGINES_CACHE_UPDATED_AT, _ENGINES_CACHE_STALE
    if force:
        with _ENGINES_CACHE_LOCK:
            _ENGINES_CACHE_STALE = True
        _trigger_engines_bg_refresh()

    cached = None
    with _ENGINES_CACHE_LOCK:
        if _ENGINES_CACHE_DATA is not None:
            cached = dict(_ENGINES_CACHE_DATA)
    if cached is not None:
        cached = _ensure_basalt_variant_entries(cached)
        return _finalize_engines_response(cached, stale=force)

    # Cold-start instant path (<1ms disk snapshot, or <25ms zero-subprocess fast probe)
    snap = _load_engines_disk_snapshot()
    if snap is not None:
        snap = _ensure_basalt_variant_entries(snap)
        with _ENGINES_CACHE_LOCK:
            if _ENGINES_CACHE_DATA is None:
                _ENGINES_CACHE_DATA = dict(snap)
                _ENGINES_CACHE_UPDATED_AT = float(snap.get("updated_at") or 0.0)
                _ENGINES_CACHE_STALE = True
        _trigger_engines_bg_refresh()
        return _finalize_engines_response(snap, stale=True)

    cfg = load_settings()
    fast_statuses = {}
    fast_lv = []
    try:
        fast_statuses = detect_engine_statuses_fast(cfg=cfg, workspace_dir=PROJECT_ROOT) if detect_engine_statuses_fast else {}
    except Exception:
        fast_statuses = {}
    try:
        fast_lv = list_installed_llama_versions(PROJECT_ROOT, fast=True) if list_installed_llama_versions else []
    except Exception:
        fast_lv = []
    fast_payload = {
        "engines": fast_statuses,
        "llama_versions": fast_lv,
        "active_llama_dir": str(cfg.get("active_llama_dir") or ""),
        "updated_at": round(time.time(), 1),
    }
    with _ENGINES_CACHE_LOCK:
        if _ENGINES_CACHE_DATA is None:
            _ENGINES_CACHE_DATA = dict(fast_payload)
            _ENGINES_CACHE_STALE = True
    _trigger_engines_bg_refresh()
    return _finalize_engines_response(fast_payload, stale=True)


def _pick_directory_dialog() -> str:
    try:
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import tkinter as tk; from tkinter import filedialog; r=tk.Tk(); r.withdraw(); r.attributes('-topmost', True); print(filedialog.askdirectory() or '')",
            ],
            text=True,
            timeout=90,
            creationflags=CREATE_NO_WINDOW,
        ).strip()
        return out
    except Exception:
        return ""


def _get_overview(force: bool = False) -> dict:
    cfg = load_settings()
    hw = _hardware_snapshot(force=force)
    models = _scan_all_models(cfg, force=force)
    disk_free = 0.0
    if psutil:
        try:
            disk_free = round(psutil.disk_usage(models["models_dir"]).free / (1024 ** 3), 1)
        except Exception:
            pass

    sched = _get_schedule()
    tasks = sched.get("tasks", [])
    enabled_tasks = [t for t in tasks if t.get("enabled", True)]

    vram = hw["total_vram_gb"]
    if vram >= 24:
        tier_headline = f"雙卡 {vram} GB VRAM | 流暢執行 35B MoE / 24B 稠密模型" if len(hw["gpus"]) >= 2 else f"{vram} GB VRAM | 流暢執行 32B 模型"
    elif vram >= 12:
        tier_headline = f"{vram} GB VRAM | 流暢執行 14B 稠密 / 30B MoE 模型"
    else:
        tier_headline = f"{vram} GB VRAM | 建議 7B–8B 輕量模型"

    return {
        "headline": tier_headline,
        "hardware": hw,
        "disk_free_gb": disk_free,
        "models_dir": models["models_dir"],
        "last_model": cfg.get("last_model") or "尚未選擇模型",
        "active_backend": cfg.get("active_backend", "llama"),
        "mcp_running": _is_mcp_running(),
        "mcp_port": int(_MCP_STATE["port"]),
        "installed_counts": {
            "total": len(models["all"]),
            "llama": len(models["llama"]),
            "strata": len(models["strata"]),
            "magnitude": len(models["magnitude"]),
            "basalt": len(models["basalt"]),
        },
        "schedule_summary": {"enabled": len(enabled_tasks), "total": len(tasks)},
        "recommendations": _enrich_recommendations(hw, limit=3),
    }


def _get_models(force: bool = False) -> dict:
    cfg = load_settings()
    hw = _hardware_snapshot()
    models = _scan_all_models(cfg, force=force)
    return {
        "models_dir": models["models_dir"],
        "installed": _strip_raw(models["all"]),
        "by_backend": {
            "llama": _strip_raw(models["llama"]),
            "strata": _strip_raw(models["strata"]),
            "basalt": _strip_raw(models["basalt"]),
            "magnitude": _strip_raw(models["magnitude"]),
        },
        "loras": models["loras"],
        "mmprojs": models["mmprojs"],
        "recommended": _enrich_recommendations(hw),
        "hf_token_set": bool(cfg.get("hf_token")),
    }


def _get_mcp() -> dict:
    mcp_dir = PROJECT_ROOT / "mcp_tools"
    mcp_dir.mkdir(parents=True, exist_ok=True)
    folder_tools = scan_mcp_tools_folder(mcp_dir)
    installed_ids = {f.stem.replace(".mcp", "") for f in mcp_dir.iterdir() if f.is_file()}
    shop = [{**item, "installed": item["id"] in installed_ids} for item in OFFICIAL_MCP_SHOP]
    cfg = load_settings()
    running = _is_mcp_running()
    port = int(_MCP_STATE["port"])
    return {
        "mcp_dir": str(mcp_dir),
        "server_url": f"127.0.0.1:{port}/mcp",
        "running": running,
        "port": port,
        "start_mode": str(cfg.get("start_mode") or "model"),
        "shop": shop,
        "builtin_tools": BUILTIN_PAN_TOOLS,
        "folder_tools": folder_tools,
    }


def shutdown_all() -> None:
    global _SHUTTING_DOWN, _REMOTE_SERVER
    _SHUTTING_DOWN = True
    try:
        _cancel_hf_download()
    except Exception:
        pass
    try:
        sd_cpp_backend.cancel_job()
        sd_cpp_backend.undeploy_model()
    except Exception:
        pass
    try:
        comfyui_manager.stop_comfyui()
    except Exception:
        pass
    _stop_all_engines("shutdown")
    try:
        _NGROK_MANAGER.stop()
    except Exception:
        pass
    mcp_proc = None
    with _MCP_LOCK:
        mcp_proc = _MCP_STATE.get("proc")
        _MCP_STATE["proc"] = None
        _MCP_STATE["running"] = False
    if mcp_proc is not None:
        _stop_proc_cleanly(mcp_proc, graceful_timeout_s=1.2)

    cu_proc = None
    with _CU_MCP_LOCK:
        cu_proc = _CU_MCP_STATE.get("proc")
        _CU_MCP_STATE["proc"] = None
        _CU_MCP_STATE["running"] = False
    if cu_proc is not None:
        _stop_proc_cleanly(cu_proc, graceful_timeout_s=1.2)

    cam_proc = None
    with _CAM_MCP_LOCK:
        cam_proc = _CAM_MCP_STATE.get("proc")
        _CAM_MCP_STATE["proc"] = None
        _CAM_MCP_STATE["running"] = False
    if cam_proc is not None:
        _stop_proc_cleanly(cam_proc, graceful_timeout_s=1.2)

    up_procs = []
    with _NOVA_UPSTREAM_LOCK:
        for k, p in list(_NOVA_UPSTREAM_PROCS.items()):
            if p is not None:
                up_procs.append(p)
            _NOVA_UPSTREAM_PROCS[k] = None
        _NOVA_UPSTREAM_STARTING.clear()
    for p in up_procs:
        _stop_proc_cleanly(p, graceful_timeout_s=1.2)

    if _DC_BOT_MANAGER is not None:
        try:
            _DC_BOT_MANAGER.stop()
        except Exception:
            pass
    if _DUAL_ROUTER is not None:
        try:
            _DUAL_ROUTER.stop()
        except Exception:
            pass
    with _REMOTE_LOCK:
        if _REMOTE_SERVER is not None:
            try:
                _REMOTE_SERVER.stop()
            except Exception:
                pass
            _REMOTE_SERVER = None


def _notify_cu_reset_esc() -> None:
    """Best-effort notify Computer-Use MCP (:8776) to clear double-Esc emergency lock."""
    port = int(_CU_MCP_STATE.get("port") or 8776)
    url = f"http://127.0.0.1:{port}/reset_esc"
    for method in ("POST", "GET"):
        try:
            req = urllib.request.Request(url, data=(b"{}" if method == "POST" else None), method=method)
            if method == "POST":
                req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    push_log("🔓 [Computer-Use MCP] 已同步解除雙擊 Esc 急停鎖定。")
                    return
        except Exception:
            continue


def _test_router_cloud_with_overrides(router: DualBrainRouter, body: dict) -> dict:
    """Test cloud API connection supporting unsaved provider_id/api_key/base_url/model from request body."""
    raw_key = body.get("cloud_api_key") if "cloud_api_key" in body else body.get("api_key")
    raw_url = body.get("cloud_base_url") if "cloud_base_url" in body else body.get("base_url")
    raw_model = body.get("cloud_model") if "cloud_model" in body else body.get("model")
    raw_pid = body.get("provider_id")
    has_override = any(v is not None and str(v).strip() != "" for v in (raw_key, raw_url, raw_model, raw_pid))
    if not has_override:
        return router.test_cloud_connection()

    saved = router._resolve_cloud_provider() if hasattr(router, "_resolve_cloud_provider") else {}
    pid = str(raw_pid or saved.get("provider_id") or "nvidia").strip().lower()
    base_url = str(raw_url or saved.get("base_url") or "https://integrate.api.nvidia.com/v1").strip().rstrip("/")
    api_key = str(raw_key if (raw_key is not None and str(raw_key).strip() != "") else (saved.get("api_key") or "")).strip()
    if not api_key:
        return {"ok": False, "message": f"尚未填寫 {pid} 的 API Key"}
    if not base_url.startswith(("http://", "https://")):
        return {"ok": False, "message": f"❌ 無效的 API Base URL：{base_url}"}
    req = urllib.request.Request(
        f"{base_url}/models",
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return {"ok": resp.status == 200, "message": f"✅ {pid} 連線正常 (HTTP {resp.status})"}
    except urllib.error.HTTPError as he:
        return {"ok": False, "message": f"❌ HTTP {he.code}：請檢查 API Key 或端點網址"}
    except Exception as exc:
        return {"ok": False, "message": f"❌ 連線失敗：{exc}"}


class SidecarHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _send_media_file(self, filename: str) -> None:
        fpath = sd_cpp_backend.get_gallery_file_path(filename)
        if fpath is None:
            return self._send_json(404, {"ok": False, "error": "Media file not found"})
        mime = _MEDIA_MIME_MAP.get(fpath.suffix.lower(), "application/octet-stream")
        file_size = fpath.stat().st_size
        range_hdr = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = 200
        if range_hdr and range_hdr.startswith("bytes="):
            try:
                spec = range_hdr[6:].split(",", 1)[0].strip()
                s_part, e_part = spec.split("-", 1)
                if s_part:
                    start = int(s_part)
                    end = int(e_part) if e_part else file_size - 1
                elif e_part:
                    suffix_len = int(e_part)
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                start = max(0, min(start, max(0, file_size - 1)))
                end = max(start, min(end, max(0, file_size - 1)))
                status = 206
            except (ValueError, TypeError):
                return self._send_json(416, {"ok": False, "error": "Invalid Range header"})
        length = (end - start + 1) if file_size > 0 else 0
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Connection", "close")
            self.end_headers()
            if length > 0:
                with open(fpath, "rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _send_static_ui(self, rel_path: str):
        dist_dir = (SIDECAR_DIR.parent / "dist").resolve()
        if not dist_dir.exists():
            return self._send_json(404, {"error": "UI dist/ not built yet"})
        clean = urllib.parse.unquote(rel_path).lstrip("/")
        if not clean or clean == "/":
            target = dist_dir / "index.html"
        else:
            target = (dist_dir / clean).resolve()
            if dist_dir not in target.parents and target != dist_dir:
                return self._send_json(403, {"error": "Forbidden"})
            if not target.exists() or not target.is_file():
                target = dist_dir / "index.html"
        if not target.exists():
            return self._send_json(404, {"error": "index.html not found"})
        ext = target.suffix.lower()
        mime_map = {
            ".html": "text/html; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".mjs": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".ico": "image/x-icon",
            ".json": "application/json; charset=utf-8",
            ".woff2": "font/woff2",
        }
        ctype = mime_map.get(ext, "application/octet-stream")
        raw = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        if ext == ".html":
            self.send_header("Cache-Control", "no-store, max-age=0")
        else:
            self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self):
        self._send_json(200, {"ok": True})

    def do_GET(self):
        try:
            self._handle_get()
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": f"Internal server error: {exc}"})

    def _handle_get(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        path = parsed.path
        force = (qs.get("refresh") or ["0"])[0] == "1"

        if path == "/api/health":
            return self._send_json(200, {"ok": True, "port": PORT})
        if path == "/api/telemetry":
            return self._send_json(200, _get_system_telemetry())
        if path == "/api/telemetry_extra":
            return self._send_json(200, {
                "cpu_temp_c": _read_cpu_temp(),
                "engines": _engine_status_map(),
                "active_port": int(_ENG_RUNTIME["active_port"] or 0),
                "active_backend": _ENG_RUNTIME["active_backend"],
                "ngrok": {"running": _NGROK_MANAGER.is_running, "url": _NGROK_PUBLIC_URL},
            })
        if path == "/api/overview":
            return self._send_json(200, _get_overview(force=force))
        if path == "/api/models":
            return self._send_json(200, _get_models(force=force))
        if path == "/api/hf/download_status":
            with _DL_LOCK:
                return self._send_json(200, {k: v for k, v in _DL_STATE.items() if k != "proc"})
        if path == "/api/hf/search":
            q = (qs.get("q") or [""])[0]
            sort = (qs.get("sort") or ["trending_score"])[0]
            category = (qs.get("category") or ["gguf"])[0]
            token = (qs.get("token") or [load_settings().get("hf_token", "")])[0]
            try:
                return self._send_json(200, {"repos": _browse_hf_repos(q, sort=sort, category=category, token=token)})
            except Exception as e:
                return self._send_json(200, {"repos": [], "error": str(e)})
        if path == "/api/hf/tree":
            repo_id = (qs.get("repo") or [""])[0]
            token = (qs.get("token") or [load_settings().get("hf_token", "")])[0]
            if not repo_id or not fetch_hf_repo_tree:
                return self._send_json(200, {"files": []})
            try:
                files, _cfg = fetch_hf_repo_tree(repo_id, token=token or None)
                hw = _hardware_snapshot()
                # Sum total weight size in repo & per shard base so Strata/Basalt/Magnitude packs & manifests get accurate speed estimates
                repo_weight_gb = sum(
                    f.size_gb for f in files if f.category in ("model_weight", "strata_pack") and f.size_gb >= 0.05
                )
                shard_re = re.compile(r"^(?P<base>.+)-\d{5}-of-\d{5}\.[^.]+$", re.IGNORECASE)
                shard_totals: dict[str, float] = {}
                for f in files:
                    m = shard_re.match(f.path)
                    if m:
                        k = m.group("base").lower()
                        shard_totals[k] = shard_totals.get(k, 0.0) + f.size_gb
                rows = []
                for f in files:
                    eff_gb = f.size_gb
                    sm = shard_re.match(f.path)
                    if sm:
                        eff_gb = shard_totals.get(sm.group("base").lower(), f.size_gb)
                    elif eff_gb < 0.05 and repo_weight_gb >= 0.1:
                        eff_gb = repo_weight_gb
                    speeds = _estimate_speeds(f"{repo_id} {f.path}", eff_gb, hw, config=_cfg) if (is_speed_estimable_file and is_speed_estimable_file(f.category, f.path) and eff_gb >= 0.05) else None
                    if speeds and f.path.lower().endswith(".basalt"):
                        speeds = {"llama": 0, "strata": 0, "magnitude": 0, "basalt": speeds.get("basalt", 0)}
                    rows.append({"path": f.path, "size_bytes": f.size_bytes, "size_gb": round(f.size_gb, 2), "size_text": f.size_text, "category": f.category, "speeds": speeds})
                return self._send_json(200, {"repo_id": repo_id, "files": rows})
            except Exception as e:
                return self._send_json(200, {"repo_id": repo_id, "files": [], "error": str(e)})
        if path == "/api/run/logs":
            with _LOG_LOCK:
                return self._send_json(200, {"logs": list(_EVENT_LOGS)})
        if path == "/api/schedule":
            return self._send_json(200, _get_schedule())
        if path == "/api/mcp":
            return self._send_json(200, _get_mcp())
        if path == "/api/tailscale/status":
            return self._send_json(200, _get_tailscale_status_payload())
        if path == "/api/engines/status":
            force_ref = (qs.get("refresh") or [""])[0] in ("1", "true", "yes")
            return self._send_json(200, _get_engines_status(force=force_ref))
        if path == "/api/basalt/variants":
            return self._send_json(200, _get_basalt_variants_payload())
        if path == "/api/agent/shield":
            return self._send_json(200, _get_agent_shield_payload())
        if path == "/api/dc_bot/status":
            return self._send_json(200, _ensure_dc_bot_manager().get_status())
        if path == "/api/media/status":
            return self._send_json(200, sd_cpp_backend.get_status())
        if path == "/api/comfy/status":
            cdir = str(load_settings().get("comfyui_dir", "") or "")
            return self._send_json(200, comfyui_manager.get_status(custom_dir=cdir))
        if path == "/api/comfy/workflows":
            cdir = str(load_settings().get("comfyui_dir", "") or "")
            return self._send_json(200, {"ok": True, "workflows": comfyui_manager.list_workflows(custom_dir=cdir)})
        if path == "/api/comfy/workflow_content":
            cdir = str(load_settings().get("comfyui_dir", "") or "")
            fname = (qs.get("filename") or [""])[0]
            return self._send_json(200, comfyui_manager.get_workflow_content(fname, custom_dir=cdir))
        if path.startswith("/api/media/file/"):
            raw_name = urllib.parse.unquote(path[len("/api/media/file/"):])
            return self._send_media_file(raw_name)
        if path == "/api/nova/chat/history":
            return self._send_json(200, {"ok": True, "messages": _load_nova_chat_history()})
        if path == "/api/settings":
            cfg = load_settings()
            cfg.setdefault("models_dirs", _scan_all_models(cfg)["models_dirs"])
            cfg["basalt_variant"] = normalize_basalt_variant(cfg.get("basalt_variant"))
            return self._send_json(200, cfg)

        if not path.startswith("/api/"):
            return self._send_static_ui(path)

        return self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self):
        try:
            self._handle_post()
        except (ValueError, TypeError) as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid request parameter: {exc}"})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": f"Internal server error: {exc}"})

    def _handle_post(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None or str(raw_cl).strip() == "":
            length = 0
        else:
            try:
                length = int(str(raw_cl).strip())
            except (ValueError, TypeError):
                return self._send_json(400, {"ok": False, "error": "Invalid Content-Length header"})
            if length < 0:
                return self._send_json(400, {"ok": False, "error": "Negative Content-Length header"})
            max_body = MAX_MEDIA_POST_BODY_BYTES if path in ("/api/media/generate", "/api/comfy/workflows/import") else MAX_POST_BODY_BYTES
            if length > max_body:
                return self._send_json(413, {"ok": False, "error": f"Payload too large (max {max_body} bytes)"})

        body: dict = {}
        if length > 0:
            raw_bytes = self.rfile.read(length)
            if raw_bytes.strip():
                try:
                    parsed_body = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return self._send_json(400, {"ok": False, "error": "Malformed JSON body"})
                if not isinstance(parsed_body, dict):
                    return self._send_json(400, {"ok": False, "error": "JSON body must be an object"})
                body = parsed_body

        if path == "/api/shutdown":
            def _do_shutdown():
                shutdown_all()
                if _HTTP_SERVER is not None:
                    try:
                        _HTTP_SERVER.shutdown()
                    except Exception:
                        pass
            threading.Thread(target=_do_shutdown, name="SidecarShutdown", daemon=True).start()
            return self._send_json(200, {"ok": True})

        if path == "/api/settings":
            prof_backend = str(body.pop("profile_backend", "") or "").strip().lower()
            prof_model = str(body.pop("profile_model_path", "") or "").strip()
            prof_ctx = body.pop("profile_ctx_size", None)
            if not prof_model and any(k in body for k in ("llama_n_slot", "llama_kv_type", "llama_reasoning", "llama_ple_offload", "llama_mtp_enabled", "llama_lora_path")):
                prof_model = str(_LAST_INSPECTED_MODEL.get("model_path") or "").strip()
            basalt_paths_changed = any(
                k in body for k in ("basalt_cli_path", "basalt_ada_cli_path", "basalt_ampere_cli_path")
            )
            with _SETTINGS_LOCK:
                cfg = load_settings()
                cfg.update(body)
                if "basalt_variant" in body:
                    cfg["basalt_variant"] = normalize_basalt_variant(body.get("basalt_variant"))
                if "primary_gpu_reserve_mb" in body:
                    cfg["strata_primary_reserve_mb"] = body["primary_gpu_reserve_mb"]
                if "secondary_gpu_reserve_mb" in body:
                    cfg["strata_secondary_reserve_mb"] = body["secondary_gpu_reserve_mb"]
                if prof_model:
                    prof_patch: dict = {}
                    if "llama_n_slot" in body:
                        prof_patch["n_slot"] = max(1, int(body["llama_n_slot"] or 1))
                    if "llama_kv_type" in body:
                        prof_patch["kv_type"] = str(body["llama_kv_type"] or "q8_0")
                    if "llama_reasoning" in body:
                        prof_patch["reasoning"] = bool(body["llama_reasoning"])
                    if "llama_ple_offload" in body:
                        prof_patch["ple_offload"] = bool(body["llama_ple_offload"])
                    if "llama_mtp_enabled" in body:
                        prof_patch["mtp_enabled"] = bool(body["llama_mtp_enabled"])
                    if "llama_mtp_ram" in body:
                        prof_patch["mtp_in_ram"] = bool(body["llama_mtp_ram"])
                    if "llama_lora_path" in body:
                        prof_patch["lora_path"] = str(body["llama_lora_path"] or "")
                    if prof_ctx is not None:
                        try:
                            prof_patch["ctx_size"] = max(1024, int(prof_ctx))
                        except (TypeError, ValueError):
                            pass
                    if prof_patch:
                        update_model_profile(cfg, Path(prof_model).name, prof_patch)
                save_settings(cfg)
            invalidate_model_cache()
            if basalt_paths_changed:
                _invalidate_engines_cache()
            push_log("💾 已儲存系統設定至 config/settings.json")
            return self._send_json(200, {"ok": True, "settings": cfg})

        if path == "/api/run/save_profile":
            prof_model = str(body.get("model_path") or "").strip()
            prof_backend = str(body.get("backend") or "").strip().lower()
            has_bv = "basalt_variant" in body
            norm_bv = normalize_basalt_variant(body.get("basalt_variant")) if has_bv else None
            if prof_model or (has_bv and prof_backend == "basalt"):
                with _SETTINGS_LOCK:
                    cfg = load_settings()
                    if has_bv and prof_backend == "basalt":
                        cfg["basalt_variant"] = norm_bv
                    if prof_model:
                        patch = {k: v for k, v in body.items() if k not in ("backend", "model_path")}
                        if has_bv:
                            patch["basalt_variant"] = norm_bv
                        if patch:
                            update_model_profile(cfg, Path(prof_model).name, patch)
                    save_settings(cfg)
            return self._send_json(200, {"ok": True})

        if path == "/api/settings/pick_dir":
            return self._send_json(200, {"path": _pick_directory_dialog()})

        if path in ("/api/run/inspect_model", "/api/run/inspect"):
            return self._send_json(200, _inspect_model(body))

        if path == "/api/run/vram_audit":
            return self._send_json(200, _vram_audit(body))

        if path in ("/api/run/toggle_engine", "/api/run/start"):
            return self._send_json(200, _toggle_engine(body))

        if path == "/api/run/ngrok_toggle":
            return self._send_json(200, _toggle_ngrok(body))

        if path == "/api/run/open_url":
            url = str(body.get("url") or "").strip()
            if url:
                webbrowser.open(url)
            return self._send_json(200, {"ok": True})

        if path == "/api/run/log":
            msg = str(body.get("message", "")).strip()
            if msg:
                push_log(msg)
            return self._send_json(200, {"ok": True})

        if path == "/api/hf/download":
            return self._send_json(200, _start_hf_download(str(body.get("repo_id") or ""), str(body.get("filename") or "")))

        if path == "/api/hf/download_cancel":
            return self._send_json(200, _cancel_hf_download())

        if path == "/api/schedule/save":
            with _SCHED_STORE_LOCK:
                store = _get_schedule()
                tasks = store.setdefault("tasks", [])
                task = dict(body)
                t_str = str(task.get("time_str") or task.get("time") or "08:30").strip() or "08:30"
                task["time_str"] = t_str
                task["time"] = t_str
                # Keep 1.5 and 2.0 boolean keys strictly synchronized so stale flags never conflict
                if "auto_start_local" in task:
                    task["auto_start_model"] = bool(task["auto_start_local"])
                elif "auto_start_model" in task:
                    task["auto_start_local"] = bool(task["auto_start_model"])
                if "auto_stop_after" in task:
                    task["auto_stop_model"] = bool(task["auto_stop_after"])
                elif "auto_stop_model" in task:
                    task["auto_stop_after"] = bool(task["auto_stop_model"])
                if "notify_on_fail" in task:
                    task["notify_on_failure"] = bool(task["notify_on_fail"])
                elif "notify_on_failure" in task:
                    task["notify_on_fail"] = bool(task["notify_on_failure"])
                if "weekday" in task and task["weekday"] is not None:
                    task["weekday"] = max(0, min(6, int(task["weekday"])))
                elif str(task.get("schedule_type") or "").lower() == "weekly":
                    task.setdefault("weekday", 0)
                if "interval_minutes" in task and task["interval_minutes"] is not None:
                    task["interval_minutes"] = max(1, int(task["interval_minutes"]))
                elif str(task.get("schedule_type") or "").lower() == "interval":
                    task.setdefault("interval_minutes", 60)

                if not task.get("id"):
                    task["id"] = f"task_{uuid.uuid4().hex[:8]}"
                    tasks.append(task)
                else:
                    replaced = False
                    for i, t in enumerate(tasks):
                        if t.get("id") == task["id"]:
                            merged = {**t, **task}
                            merged["time_str"] = t_str
                            merged["time"] = t_str
                            tasks[i] = merged
                            replaced = True
                            break
                    if not replaced:
                        tasks.append(task)
                _save_schedule(store)
                saved_store = _get_schedule()
            push_log(f"⏰ 已儲存定時任務：{task.get('name', task['id'])}")
            return self._send_json(200, {"ok": True, "id": task["id"], "store": saved_store})

        if path == "/api/schedule/toggle":
            with _SCHED_STORE_LOCK:
                store = _get_schedule()
                tid = body.get("id")
                enabled = bool(body.get("enabled", True))
                for t in store.get("tasks", []):
                    if t.get("id") == tid:
                        t["enabled"] = enabled
                _save_schedule(store)
                saved_store = _get_schedule()
            return self._send_json(200, {"ok": True, "store": saved_store})

        if path == "/api/schedule/delete":
            with _SCHED_STORE_LOCK:
                store = _get_schedule()
                tid = body.get("id")
                store["tasks"] = [t for t in store.get("tasks", []) if t.get("id") != tid]
                _save_schedule(store)
                saved_store = _get_schedule()
            return self._send_json(200, {"ok": True, "store": saved_store})

        if path == "/api/schedule/run_now":
            return self._send_json(200, _run_schedule_task_now(str(body.get("id") or "")))

        if path == "/api/schedule/channels/save":
            with _SCHED_STORE_LOCK:
                store = _get_schedule()
                channels = store.setdefault("channels", [])
                ch = dict(body)
                if not ch.get("id"):
                    ch["id"] = f"ch_{uuid.uuid4().hex[:8]}"
                    channels.append(ch)
                else:
                    replaced = False
                    for i, c in enumerate(channels):
                        if c.get("id") == ch["id"]:
                            channels[i] = {**c, **ch}
                            replaced = True
                            break
                    if not replaced:
                        channels.append(ch)
                _save_schedule(store)
                saved_store = _get_schedule()
            return self._send_json(200, {"ok": True, "id": ch["id"], "store": saved_store})

        if path == "/api/schedule/channels/delete":
            with _SCHED_STORE_LOCK:
                store = _get_schedule()
                cid = body.get("id")
                store["channels"] = [c for c in store.get("channels", []) if c.get("id") != cid]
                _save_schedule(store)
                saved_store = _get_schedule()
            return self._send_json(200, {"ok": True, "store": saved_store})

        if path == "/api/schedule/channels/test":
            if not send_push_message:
                return self._send_json(200, {"ok": False, "message": "push_channels 模組未載入"})
            ok, msg = send_push_message(body, "AI Director Studio 測試推播", "這是一則來自 2.0 控制台的測試通知。")
            return self._send_json(200, {"ok": ok, "message": msg})

        if path == "/api/schedule/channels/tg_lookup":
            if not fetch_telegram_chat_id:
                return self._send_json(200, {"ok": False, "chat_id": "", "message": "fetch_telegram_chat_id 未載入"})
            ok, cid, msg = fetch_telegram_chat_id(str(body.get("bot_token") or ""), str(body.get("api_base") or ""))
            return self._send_json(200, {"ok": ok, "chat_id": cid, "message": msg})

        if path == "/api/tailscale/toggle":
            return self._send_json(200, _toggle_remote_server())

        if path == "/api/agent/router/config":
            guard, router = _ensure_agent_shield()
            guard.update_router_config(body)
            if "enabled" in body:
                if body.get("enabled"):
                    router.start()
                else:
                    router.stop()
            elif not router.is_running and (guard.get_config().get("router") or {}).get("enabled", True):
                router.start()
            return self._send_json(200, {"ok": True, "shield": _get_agent_shield_payload()})

        if path == "/api/agent/guard/policy":
            guard, _ = _ensure_agent_shield()
            if "emergency_stop" in body:
                en = bool(body.get("emergency_stop"))
                guard.set_emergency_stop(en)
                if not en:
                    threading.Thread(target=_notify_cu_reset_esc, name="ResetCuEsc", daemon=True).start()
            if isinstance(body.get("permissions"), dict):
                guard.update_permissions(body["permissions"])
            return self._send_json(200, {"ok": True, "shield": _get_agent_shield_payload()})

        if path == "/api/agent/guard/check":
            guard, _ = _ensure_agent_shield()
            res = guard.check_or_request(
                str(body.get("capability") or "computer_use"),
                str(body.get("action") or "unknown"),
                str(body.get("detail") or ""),
                timeout_s=float(body.get("timeout_s") or 90.0),
            )
            return self._send_json(200, res)

        if path == "/api/agent/guard/decide":
            guard, _ = _ensure_agent_shield()
            ok = guard.decide(str(body.get("id") or ""), bool(body.get("approved", False)))
            return self._send_json(200, {"ok": ok, "shield": _get_agent_shield_payload()})

        if path == "/api/agent/computer_use/toggle":
            return self._send_json(200, _toggle_cu_mcp())

        if path == "/api/agent/camera_watch/toggle":
            return self._send_json(200, _toggle_cam_mcp())

        if path == "/api/agent/router/test":
            _, router = _ensure_agent_shield()
            return self._send_json(200, _test_router_cloud_with_overrides(router, body))

        if path == "/api/nova/upstream/toggle":
            return self._send_json(200, _toggle_nova_upstream(str(body.get("target") or "")))

        if path == "/api/nova/config/sync":
            return self._send_json(200, _sync_nova_bridge_configs())

        if path == "/api/nova/persona":
            guard, _ = _ensure_agent_shield()
            guard.update_persona(body)
            _sync_nova_bridge_configs()
            return self._send_json(200, {"ok": True, "shield": _get_agent_shield_payload()})

        if path == "/api/nova/master_toggle":
            return self._send_json(200, _toggle_nova_master())

        if path == "/api/dc_bot/config":
            return self._send_json(200, _ensure_dc_bot_manager().save_config(body))

        if path == "/api/dc_bot/install":
            return self._send_json(200, _ensure_dc_bot_manager().install_deps())

        if path == "/api/dc_bot/toggle":
            return self._send_json(200, _ensure_dc_bot_manager().toggle(body.get("action")))

        if path == "/api/dc_bot/test_api":
            return self._send_json(200, _ensure_dc_bot_manager().test_api(body))

        if path == "/api/dc_bot/clear_logs":
            return self._send_json(200, _ensure_dc_bot_manager().clear_logs())

        if path == "/api/engines/set_llama_version":
            with _SETTINGS_LOCK:
                cfg = load_settings()
                cfg["active_llama_dir"] = str(body.get("dir") or "").strip()
                save_settings(cfg)
            _invalidate_engines_cache()
            push_log(f"🔄 [引擎切換] 指定 llama.cpp 版本：{cfg['active_llama_dir'] or '內建預設'}")
            return self._send_json(200, _get_engines_status(force=True))

        if path in ("/api/engines/install", "/api/engines/update"):
            eng = str(body.get("engine") or "").strip()
            if eng and install_or_update_engine:
                with _INST_LOCK:
                    if (_INST_PROGRESS.get(eng) or {}).get("active"):
                        return self._send_json(409, {"ok": False, "error": f"{eng} 正在安裝／更新中，請勿重複觸發"})
                    _INST_PROGRESS[eng] = {"active": True, "percent": 2, "label": "比對版本中...", "error": ""}

                def _inst():
                    push_log(f"🧩 開始檢查／更新引擎：{eng}")
                    try:
                        def _pct(pct: int, lbl: str):
                            with _INST_LOCK:
                                _INST_PROGRESS[eng] = {"active": True, "percent": int(pct), "label": str(lbl), "error": ""}

                        inst_cfg = load_settings()
                        old_llama_dir = str(inst_cfg.get("active_llama_dir") or "")
                        ok, msg = install_or_update_engine(
                            eng,
                            cfg=inst_cfg,
                            workspace_dir=PROJECT_ROOT,
                            pct_cb=_pct,
                            log_cb=push_log,
                        )
                        if ok and eng == "llama":
                            new_llama_dir = str(inst_cfg.get("active_llama_dir") or "")
                            if new_llama_dir and new_llama_dir != old_llama_dir:
                                with _SETTINGS_LOCK:
                                    cur_s = load_settings()
                                    cur_s["active_llama_dir"] = new_llama_dir
                                    save_settings(cur_s)
                        with _INST_LOCK:
                            _INST_PROGRESS[eng] = {"active": False, "percent": 100 if ok else 0, "label": "完成" if ok else "失敗", "error": "" if ok else msg}
                        _invalidate_engines_cache()
                        push_log(f"{'✅' if ok else '❌'} 引擎結果 ({eng})：{msg}")
                    except Exception as e:
                        with _INST_LOCK:
                            _INST_PROGRESS[eng] = {"active": False, "percent": 0, "label": f"失敗: {e}", "error": str(e)}
                        push_log(f"❌ 引擎安裝失敗 ({eng})：{e}")
                threading.Thread(target=_inst, daemon=True).start()
                return self._send_json(200, {"ok": True})
            return self._send_json(400, {"ok": False, "error": "缺少 engine 參數或安裝模組未載入"})

        if path == "/api/mcp/toggle":
            return self._send_json(200, _toggle_mcp())

        if path == "/api/mcp/mode":
            with _SETTINGS_LOCK:
                cfg = load_settings()
                cfg["start_mode"] = "mcp" if body.get("start_mode") == "mcp" else "model"
                save_settings(cfg)
            return self._send_json(200, {"ok": True, "mcp": _get_mcp()})

        if path == "/api/mcp/open_dir":
            mcp_dir = PROJECT_ROOT / "mcp_tools"
            mcp_dir.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(str(mcp_dir))
            return self._send_json(200, {"ok": True})

        if path == "/api/mcp/install":
            item_id = str(body.get("id", ""))
            match = next((x for x in OFFICIAL_MCP_SHOP if x["id"] == item_id), None)
            if match:
                mcp_dir = PROJECT_ROOT / "mcp_tools"
                mcp_dir.mkdir(parents=True, exist_ok=True)
                target = mcp_dir / f"{item_id}.mcp.json"
                target.write_text(json.dumps({
                    "name": match["name"],
                    "description": match["description"],
                    "command": match["command"],
                    "args": match["args"].split(),
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                push_log(f"🧩 已安裝 MCP 工具：{match['name']}")
                return self._send_json(200, {"ok": True, "mcp": _get_mcp()})
            return self._send_json(404, {"ok": False})

        if path == "/api/models/open_dir":
            target = str(body.get("path") or _scan_all_models(load_settings())["models_dir"])
            if sys.platform == "win32" and Path(target).exists():
                p = Path(target)
                os.startfile(str(p.parent if p.is_file() else p))
            return self._send_json(200, {"ok": True})

        if path == "/api/media/generate":
            return self._send_json(200, sd_cpp_backend.start_job(body))
        if path == "/api/media/cancel":
            return self._send_json(200, sd_cpp_backend.cancel_job())
        if path == "/api/media/delete":
            return self._send_json(200, sd_cpp_backend.delete_gallery_item(str(body.get("id") or body.get("item_id") or "")))
        if path == "/api/media/open_dir":
            return self._send_json(200, sd_cpp_backend.open_gallery_dir())
        if path == "/api/media/update_engine":
            return self._send_json(200, sd_cpp_backend.start_engine_update(log_cb=push_log))

        if path == "/api/media/deploy":
            return self._send_json(
                200,
                sd_cpp_backend.deploy_model(
                    model_id=str(body.get("model_id") or ""),
                    gpu_target=str(body.get("gpu_target") or "cuda1"),
                    offload_to_cpu=body.get("offload_to_cpu"),
                ),
            )

        if path == "/api/media/undeploy":
            return self._send_json(200, sd_cpp_backend.undeploy_model())

        if path == "/api/comfy/start":
            cdir = str(load_settings().get("comfyui_dir", "") or "")
            return self._send_json(
                200,
                comfyui_manager.start_comfyui(
                    gpu_target=str(body.get("gpu_target") or "cuda0"),
                    custom_dir=cdir,
                ),
            )
        if path == "/api/comfy/stop":
            return self._send_json(200, comfyui_manager.stop_comfyui())
        if path == "/api/comfy/workflows/import":
            cdir = str(load_settings().get("comfyui_dir", "") or "")
            return self._send_json(
                200,
                comfyui_manager.import_workflow(
                    filename=str(body.get("filename") or "custom_workflow.json"),
                    content=str(body.get("content") or ""),
                    overwrite=bool(body.get("overwrite", True)),
                    custom_dir=cdir,
                ),
            )
        if path == "/api/comfy/workflows/delete":
            cdir = str(load_settings().get("comfyui_dir", "") or "")
            return self._send_json(
                200,
                comfyui_manager.delete_workflow(
                    filename=str(body.get("filename") or ""),
                    custom_dir=cdir,
                ),
            )
        if path == "/api/comfy/workflows/open_dir":
            cdir = str(load_settings().get("comfyui_dir", "") or "")
            return self._send_json(200, comfyui_manager.open_workflows_dir(custom_dir=cdir))
        if path == "/api/comfy/open_output":
            cdir = str(load_settings().get("comfyui_dir", "") or "")
            return self._send_json(200, comfyui_manager.open_output_dir(custom_dir=cdir))
        if path == "/api/comfy/open_browser":
            return self._send_json(200, comfyui_manager.open_in_browser())
        if path == "/api/comfy/download_encoder":
            return self._send_json(
                200,
                comfyui_manager.start_encoder_download(str(body.get("encoder_id") or "")),
            )

        if path == "/api/nova/chat/clear":
            return self._send_json(200, _clear_nova_chat_history())
        if path == "/api/nova/chat":
            return self._send_json(200, _handle_nova_chat(str(body.get("message") or "")))

        return self._send_json(404, {"error": f"Unknown endpoint: {path}"})


def main():
    global _HTTP_SERVER

    def _warm():
        try:
            cfg = load_settings()
            _hardware_snapshot(force=True)
            m = _scan_all_models(cfg, force=True)
            push_log(
                f"📦 模型庫已載入：GGUF {len(m['llama'])} · Strata {len(m['strata'])} · "
                f"Magnitude {len(m['magnitude'])} · Basalt {len(m['basalt'])}"
            )
            if os.environ.get("STUDIO_NO_REMOTE") != "1" and cfg.get("remote_app_enabled", True):
                _start_remote_server()
            guard, router = _ensure_agent_shield()
            if (guard.get_config().get("router") or {}).get("enabled", True):
                router.start()
        except Exception as e:
            push_log(f"⚠ 初始掃描提示：{e}")

    # Hydrate disk snapshot immediately (<1ms) and launch dedicated background engine probe daemon at t=0
    _init_snap = _load_engines_disk_snapshot()
    if _init_snap is not None:
        with _ENGINES_CACHE_LOCK:
            _ENGINES_CACHE_DATA = dict(_init_snap)
    threading.Thread(target=_engine_probe_daemon_loop, name="EngineProbeDaemon", daemon=True).start()
    threading.Thread(target=_warm, daemon=True).start()
    threading.Thread(target=_schedule_poll_loop, daemon=True).start()

    ThreadingHTTPServer.allow_reuse_address = (sys.platform != "win32")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), SidecarHandler)
    _HTTP_SERVER = server
    print(f"[Sidecar] Listening on http://127.0.0.1:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_all()
        server.server_close()
        _HTTP_SERVER = None


if __name__ == "__main__":
    main()
