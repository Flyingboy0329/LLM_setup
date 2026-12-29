from __future__ import annotations

import copy
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.agent_guard import EXTERNAL_API_PRESETS
from core.config_manager import _atomic_write_json, _backup_corrupt_file
from core.process_manager import (
    CREATE_NO_WINDOW,
    ManagedProcess,
    _is_pid_alive,
    spawn_managed_process,
    terminate_process_tree,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DC_BOT_DIR = PROJECT_ROOT / "engines" / "dc_bot"
DC_BOT_SCRIPT = DC_BOT_DIR / "bot.mjs"
DC_BOT_CONFIG_FILE = PROJECT_ROOT / "config" / "dc_bot.json"
DEFAULT_DUAL_BRAIN_URL = "http://127.0.0.1:18780/v1"

VERIFIED_FAST_NVIDIA_MODELS: List[str] = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "qwen/qwen4-35b-a3b",
    "z-ai/glm-5.3-flash",
]

VALID_MODES = ("external", "local", "dual_brain")

MCP_TOOL_CATALOG: List[Dict[str, str]] = [
    {
        "id": "tool_web_search",
        "name": "tool_web_search",
        "label": "聯網搜尋",
        "desc": "DuckDuckGo 查詢最新新聞與資訊",
        "description": "DuckDuckGo 查詢最新新聞與資訊",
        "risk": "safe",
    },
    {
        "id": "tool_read_webpage",
        "name": "tool_read_webpage",
        "label": "讀取網頁",
        "desc": "擷取指定網址的純文字內容",
        "description": "擷取指定網址的純文字內容",
        "risk": "safe",
    },
    {
        "id": "tool_get_stock",
        "name": "tool_get_stock",
        "label": "即時股價",
        "desc": "查詢美股/台股行情與漲跌",
        "description": "查詢美股/台股行情與漲跌",
        "risk": "safe",
    },
    {
        "id": "tool_symbolic_math",
        "name": "tool_symbolic_math",
        "label": "符號數學",
        "desc": "SymPy 解方程式、微積分與化簡",
        "description": "SymPy 解方程式、微積分與化簡",
        "risk": "safe",
    },
    {
        "id": "tool_linear_programming",
        "name": "tool_linear_programming",
        "label": "線性規劃",
        "desc": "最佳化資源分配求解",
        "description": "最佳化資源分配求解",
        "risk": "safe",
    },
    {
        "id": "tool_system_telemetry",
        "name": "tool_system_telemetry",
        "label": "主機監控",
        "desc": "讀取 CPU/RAM/GPU 負載與溫度",
        "description": "讀取 CPU/RAM/GPU 負載與溫度",
        "risk": "safe",
    },
    {
        "id": "tool_list_models",
        "name": "tool_list_models",
        "label": "模型清單",
        "desc": "列出本機已掃描的 LLM 模型",
        "description": "列出本機已掃描的 LLM 模型",
        "risk": "safe",
    },
    {
        "id": "tool_active_backend",
        "name": "tool_active_backend",
        "label": "目前引擎",
        "desc": "查詢 Studio 執行中的本地推論引擎",
        "description": "查詢 Studio 執行中的本地推論引擎",
        "risk": "safe",
    },
    {
        "id": "tool_read_file",
        "name": "tool_read_file",
        "label": "讀取本機檔案",
        "desc": "⚠️ 高風險：讀取專案目錄檔案",
        "description": "⚠️ 高風險：讀取專案目錄檔案",
        "risk": "high",
    },
    {
        "id": "tool_write_file",
        "name": "tool_write_file",
        "label": "寫入本機檔案",
        "desc": "⚠️ 高風險：寫入專案目錄檔案",
        "description": "⚠️ 高風險：寫入專案目錄檔案",
        "risk": "high",
    },
    {
        "id": "tool_execute_command",
        "name": "tool_execute_command",
        "label": "執行系統指令",
        "desc": "⚠️ 高風險：執行本機 Shell 指令",
        "description": "⚠️ 高風險：執行本機 Shell 指令",
        "risk": "high",
    },
]

DEFAULT_SAFE_MCP_TOOLS: List[str] = [
    item["name"] for item in MCP_TOOL_CATALOG if item["risk"] == "safe"
]

DEFAULT_DC_BOT_CONFIG: Dict[str, Any] = {
    "discord_token": "",
    "allowed_guild_id": "",
    "mode": "external",
    "provider_id": "nvidia",
    "base_url": "https://integrate.api.nvidia.com/v1",
    "api_key": "",
    "provider_keys": {},
    "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "fallback_models": ["qwen/qwen4-35b-a3b", "z-ai/glm-5.3-flash"],
    "local_base_url": "http://127.0.0.1:8080/v1",
    "local_model": "",
    "local_api_key": "",
    "dual_brain_url": DEFAULT_DUAL_BRAIN_URL,
    "temperature": 0.7,
    "max_tokens": 2048,
    "history_limit": 6,
    "strip_thinking_tags": True,
    "system_prompt": "你是 Discord 伺服器裡的 AI 助理，請用自然、友善、簡潔的繁體中文回答問題。",
    "mcp_enabled": True,
    "mcp_url": "",
    "mcp_allowed_tools": list(DEFAULT_SAFE_MCP_TOOLS),
    "mcp_admin_user_ids": "",
}

_READY_RE = re.compile(r"✅\s*機器人已上線：(.+)")
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def build_dc_bot_presets() -> List[Dict[str, Any]]:
    presets = copy.deepcopy(EXTERNAL_API_PRESETS)
    for preset in presets:
        if preset.get("id") == "nvidia":
            existing = [str(m).strip() for m in (preset.get("models") or []) if str(m).strip()]
            merged: List[str] = []
            for m in (*VERIFIED_FAST_NVIDIA_MODELS, *existing):
                if m not in merged:
                    merged.append(m)
            preset["models"] = merged
    return presets


def _mask_secret(value: str) -> str:
    s = str(value or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * min(len(s), 4) + "..."
    prefix_len = 6 if s.startswith("nvapi-") else 4
    if len(s) <= prefix_len + 4:
        return f"{s[:2]}...{s[-2:]}"
    return f"{s[:prefix_len]}...{s[-4:]}"


def _normalize_base_url(raw: str, *, ensure_v1: bool = False) -> str:
    s = str(raw or "").strip().rstrip("/")
    if not s:
        return ""
    if ensure_v1 and not s.lower().endswith("/v1"):
        s = f"{s}/v1"
    return s


def _normalize_fallback_models(raw: Any) -> List[str]:
    if isinstance(raw, list):
        items = [str(x or "").strip() for x in raw]
    elif isinstance(raw, str):
        items = [x.strip() for x in re.split(r"[\r\n,]+", raw)]
    else:
        return []
    out: List[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def _normalize_mcp_allowed_tools(raw: Any) -> List[str]:
    if isinstance(raw, (list, tuple, set)):
        items = [x.strip() for x in raw if isinstance(x, str)]
    elif isinstance(raw, str):
        items = [x.strip() for x in re.split(r"[\r\n,]+", raw)]
    else:
        return []
    out: List[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def _normalize_mcp_admin_user_ids(raw: Any) -> str:
    if isinstance(raw, (list, tuple, set)):
        items = [str(x or "").strip() for x in raw if isinstance(x, (str, int))]
    else:
        items = [x.strip() for x in re.split(r"[\r\n,;\s]+", str(raw or ""))]
    out: List[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return ",".join(out)


def _is_tcp_open(url: str, timeout_s: float = 0.15) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port
        if port is None:
            port = 443 if parsed.scheme == "https" else 80
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _now_ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


class DcBotManager:
    """Thread-safe manager for the bundled generic Discord AI Bot engine."""

    def __init__(
        self,
        *,
        config_path: Optional[Path] = None,
        bot_dir: Optional[Path] = None,
        engine_state_path: Optional[Path] = None,
        log_cb: Optional[Callable[[str], None]] = None,
        mcp_url_provider: Optional[Callable[[bool], str]] = None,
    ) -> None:
        self._config_path = Path(config_path) if config_path is not None else DC_BOT_CONFIG_FILE
        self._bot_dir = Path(bot_dir) if bot_dir is not None else DC_BOT_DIR
        self._bot_script = self._bot_dir / "bot.mjs"
        self._engine_state_override = Path(engine_state_path) if engine_state_path is not None else None
        self._log_cb = log_cb
        self._mcp_url_provider = mcp_url_provider

        self._lock = threading.RLock()
        self._logs: deque[str] = deque(maxlen=250)
        self._proc: Optional[ManagedProcess] = None
        self._install_proc: Optional[ManagedProcess] = None
        self._installing: bool = False
        self._bot_tag: str = ""
        self._presets: List[Dict[str, Any]] = build_dc_bot_presets()
        self._node_cache: Optional[tuple[bool, str, Optional[str]]] = None

    def _append_log(self, line: str, *, forward: bool = False) -> None:
        text = str(line or "").rstrip("\r\n")
        if not text:
            return
        entry = f"[{_now_ts()}] {text}"
        with self._lock:
            self._logs.append(entry)
        if forward and self._log_cb is not None:
            try:
                self._log_cb(f"🤖 [DC Bot] {text}")
            except Exception:
                pass

    def _get_preset(self, provider_id: str) -> Optional[Dict[str, Any]]:
        pid = str(provider_id or "").strip().lower()
        return next((p for p in self._presets if p.get("id") == pid), None)

    def _detect_node(self, *, force: bool = False) -> tuple[bool, str, Optional[str]]:
        with self._lock:
            if not force and self._node_cache is not None and self._node_cache[0]:
                return self._node_cache
        node_bin = shutil.which("node")
        if not node_bin:
            result = (False, "", None)
            with self._lock:
                self._node_cache = result
            return result
        version = ""
        try:
            kwargs: Dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 5,
            }
            if os.name == "nt":
                kwargs["creationflags"] = CREATE_NO_WINDOW
            proc = subprocess.run([node_bin, "--version"], **kwargs)
            if proc.returncode == 0:
                version = (proc.stdout or "").strip()
        except Exception:
            version = ""
        result = (True, version, node_bin)
        with self._lock:
            self._node_cache = result
        return result

    def _deps_installed(self) -> bool:
        return (self._bot_dir / "node_modules" / "discord.js" / "package.json").is_file()

    def _read_config_unlocked(self) -> Dict[str, Any]:
        merged = copy.deepcopy(DEFAULT_DC_BOT_CONFIG)
        if not self._config_path.is_file():
            return merged
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                raw = self._config_path.read_text(encoding="utf-8-sig")
                data = json.loads(raw)
                if not isinstance(data, dict):
                    _backup_corrupt_file(self._config_path)
                    return merged
                merged.update(copy.deepcopy(data))
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.01 * (attempt + 1))
            except json.JSONDecodeError:
                _backup_corrupt_file(self._config_path)
                return merged
            except OSError:
                return merged
        if last_err is not None and not isinstance(merged.get("provider_keys"), dict):
            return copy.deepcopy(DEFAULT_DC_BOT_CONFIG)

        if not isinstance(merged.get("provider_keys"), dict):
            merged["provider_keys"] = {}
        else:
            clean_pkeys: Dict[str, str] = {}
            for k, v in merged["provider_keys"].items():
                sk = str(k or "").strip().lower()
                sv = str(v or "").strip()
                if sk and sv:
                    clean_pkeys[sk] = sv
            merged["provider_keys"] = clean_pkeys

        pid = str(merged.get("provider_id") or "nvidia").strip().lower() or "nvidia"
        merged["provider_id"] = pid
        if not merged.get("api_key") and pid in merged["provider_keys"]:
            merged["api_key"] = merged["provider_keys"][pid]
        elif merged.get("api_key") and pid not in merged["provider_keys"]:
            merged["provider_keys"][pid] = str(merged["api_key"]).strip()

        mode = str(merged.get("mode") or "external").strip().lower()
        merged["mode"] = mode if mode in VALID_MODES else "external"
        merged["fallback_models"] = _normalize_fallback_models(merged.get("fallback_models"))
        merged["dual_brain_url"] = _normalize_base_url(
            str(merged.get("dual_brain_url") or DEFAULT_DUAL_BRAIN_URL)
        ) or DEFAULT_DUAL_BRAIN_URL
        merged["mcp_enabled"] = bool(merged.get("mcp_enabled", True))
        merged["mcp_url"] = _normalize_base_url(str(merged.get("mcp_url") or ""))
        raw_tools = merged.get("mcp_allowed_tools")
        if isinstance(raw_tools, (list, tuple, set, str)):
            merged["mcp_allowed_tools"] = _normalize_mcp_allowed_tools(raw_tools)
        else:
            merged["mcp_allowed_tools"] = list(DEFAULT_SAFE_MCP_TOOLS)
        merged["mcp_admin_user_ids"] = _normalize_mcp_admin_user_ids(merged.get("mcp_admin_user_ids"))
        return merged

    def load_config(self) -> Dict[str, Any]:
        with self._lock:
            return self._read_config_unlocked()

    def _masked_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        token = str(cfg.get("discord_token") or "").strip()
        api_key = str(cfg.get("api_key") or "").strip()
        local_api_key = str(cfg.get("local_api_key") or "").strip()
        pkeys_raw = cfg.get("provider_keys") if isinstance(cfg.get("provider_keys"), dict) else {}

        provider_keys_saved: Dict[str, bool] = {}
        for preset in self._presets:
            pid = str(preset.get("id") or "").strip().lower()
            if pid:
                provider_keys_saved[pid] = bool(str(pkeys_raw.get(pid) or "").strip())
        for k, v in pkeys_raw.items():
            sk = str(k or "").strip().lower()
            if sk and sk not in provider_keys_saved:
                provider_keys_saved[sk] = bool(str(v or "").strip())

        return {
            "has_discord_token": bool(token),
            "discord_token_masked": _mask_secret(token),
            "has_api_key": bool(api_key),
            "api_key_masked": _mask_secret(api_key),
            "has_local_api_key": bool(local_api_key),
            "local_api_key_masked": _mask_secret(local_api_key),
            "provider_keys_saved": provider_keys_saved,
            "mode": str(cfg.get("mode") or "external"),
            "provider_id": str(cfg.get("provider_id") or "nvidia"),
            "base_url": str(cfg.get("base_url") or ""),
            "model": str(cfg.get("model") or ""),
            "fallback_models": _normalize_fallback_models(cfg.get("fallback_models")),
            "local_base_url": str(cfg.get("local_base_url") or ""),
            "local_model": str(cfg.get("local_model") or ""),
            "dual_brain_url": str(cfg.get("dual_brain_url") or DEFAULT_DUAL_BRAIN_URL),
            "allowed_guild_id": str(cfg.get("allowed_guild_id") or ""),
            "temperature": float(cfg.get("temperature", 0.7)),
            "max_tokens": int(cfg.get("max_tokens", 2048)),
            "history_limit": int(cfg.get("history_limit", 6)),
            "strip_thinking_tags": bool(cfg.get("strip_thinking_tags", True)),
            "system_prompt": str(cfg.get("system_prompt") or ""),
            "mcp_enabled": bool(cfg.get("mcp_enabled", True)),
            "mcp_url": str(cfg.get("mcp_url") or ""),
            "mcp_allowed_tools": _normalize_mcp_allowed_tools(cfg.get("mcp_allowed_tools")),
            "mcp_admin_user_ids": str(cfg.get("mcp_admin_user_ids") or ""),
        }

    def save_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        patch = patch if isinstance(patch, dict) else {}
        with self._lock:
            cfg = self._read_config_unlocked()
            old_pid = str(cfg.get("provider_id") or "nvidia").strip().lower() or "nvidia"
            pkeys: Dict[str, str] = dict(cfg.get("provider_keys") or {})
            old_key = str(cfg.get("api_key") or "").strip()
            if old_key and old_pid not in pkeys:
                pkeys[old_pid] = old_key

            # Discord token update / preserve / clear
            if patch.get("clear_discord_token") is True:
                cfg["discord_token"] = ""
            elif "discord_token" in patch:
                new_token = str(patch.get("discord_token") or "").strip()
                if new_token:
                    cfg["discord_token"] = new_token

            # Provider switching
            if "provider_id" in patch:
                new_pid = str(patch.get("provider_id") or "").strip().lower() or "nvidia"
            else:
                new_pid = old_pid
            cfg["provider_id"] = new_pid

            preset = self._get_preset(new_pid)
            switched_provider = new_pid != old_pid

            if "base_url" in patch:
                raw_url = _normalize_base_url(str(patch.get("base_url") or ""))
                if raw_url:
                    cfg["base_url"] = raw_url
                elif switched_provider and preset is not None:
                    cfg["base_url"] = _normalize_base_url(str(preset.get("base_url") or ""))
            elif switched_provider and preset is not None:
                cfg["base_url"] = _normalize_base_url(str(preset.get("base_url") or ""))

            if "model" in patch:
                new_model = str(patch.get("model") or "").strip()
                if new_model or not switched_provider:
                    cfg["model"] = new_model
                elif preset is not None and preset.get("models"):
                    cfg["model"] = str(preset["models"][0])
            elif switched_provider and preset is not None and preset.get("models"):
                cfg["model"] = str(preset["models"][0])

            # API key update / preserve / switch / clear
            if patch.get("clear_api_key") is True:
                pkeys.pop(new_pid, None)
                cfg["api_key"] = ""
            elif "api_key" in patch and str(patch.get("api_key") or "").strip():
                new_key = str(patch.get("api_key") or "").strip()
                pkeys[new_pid] = new_key
                cfg["api_key"] = new_key
            else:
                cfg["api_key"] = str(pkeys.get(new_pid, "") or "").strip()
            cfg["provider_keys"] = pkeys

            # Local API key update / preserve / clear
            if patch.get("clear_local_api_key") is True:
                cfg["local_api_key"] = ""
            elif "local_api_key" in patch:
                new_local_key = str(patch.get("local_api_key") or "").strip()
                if new_local_key:
                    cfg["local_api_key"] = new_local_key

            if "mode" in patch:
                m = str(patch.get("mode") or "").strip().lower()
                if m in VALID_MODES:
                    cfg["mode"] = m

            if "fallback_models" in patch:
                cfg["fallback_models"] = _normalize_fallback_models(patch.get("fallback_models"))
            if "local_base_url" in patch:
                cfg["local_base_url"] = _normalize_base_url(str(patch.get("local_base_url") or ""))
            if "local_model" in patch:
                cfg["local_model"] = str(patch.get("local_model") or "").strip()
            if "dual_brain_url" in patch:
                cfg["dual_brain_url"] = _normalize_base_url(
                    str(patch.get("dual_brain_url") or DEFAULT_DUAL_BRAIN_URL)
                ) or DEFAULT_DUAL_BRAIN_URL
            if "allowed_guild_id" in patch:
                cfg["allowed_guild_id"] = str(patch.get("allowed_guild_id") or "").strip()
            if "temperature" in patch:
                try:
                    t = float(patch["temperature"])
                    cfg["temperature"] = round(min(2.0, max(0.0, t)), 3)
                except (TypeError, ValueError):
                    pass
            if "max_tokens" in patch:
                try:
                    mt = int(patch["max_tokens"])
                    cfg["max_tokens"] = min(32768, max(1, mt))
                except (TypeError, ValueError):
                    pass
            if "history_limit" in patch:
                try:
                    hl = int(patch["history_limit"])
                    cfg["history_limit"] = min(50, max(0, hl))
                except (TypeError, ValueError):
                    pass
            if "strip_thinking_tags" in patch:
                cfg["strip_thinking_tags"] = bool(patch["strip_thinking_tags"])
            if "system_prompt" in patch:
                cfg["system_prompt"] = str(patch.get("system_prompt") or "").strip()
            if "mcp_enabled" in patch:
                cfg["mcp_enabled"] = bool(patch["mcp_enabled"])
            if "mcp_url" in patch:
                cfg["mcp_url"] = _normalize_base_url(str(patch.get("mcp_url") or ""))
            if "mcp_allowed_tools" in patch:
                cfg["mcp_allowed_tools"] = _normalize_mcp_allowed_tools(patch.get("mcp_allowed_tools"))
            if "mcp_admin_user_ids" in patch:
                cfg["mcp_admin_user_ids"] = _normalize_mcp_admin_user_ids(patch.get("mcp_admin_user_ids"))

            _atomic_write_json(self._config_path, cfg, indent=2)

        self._append_log(
            f"💾 已儲存設定（mode={cfg['mode']}, provider={cfg['provider_id']}, model={cfg['model'] or 'auto'}）",
            forward=True,
        )
        return self.get_status()

    def _read_active_local_engine(self) -> Dict[str, Any]:
        inactive: Dict[str, Any] = {
            "running": False,
            "backend": None,
            "api_base": "",
            "model_id": "",
            "port": 0,
        }
        candidates = (
            [self._engine_state_override]
            if self._engine_state_override is not None
            else [PROJECT_ROOT / ".engine_state.json", PROJECT_ROOT / "runtime" / ".engine_state.json"]
        )
        for path in candidates:
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue

            raw_pid = data.get("pid")
            if raw_pid is not None and not isinstance(raw_pid, bool):
                try:
                    pid = int(raw_pid)
                    if pid > 0 and not _is_pid_alive(pid):
                        continue
                except (TypeError, ValueError):
                    continue

            port = 0
            raw_port = data.get("port")
            if raw_port is not None and not isinstance(raw_port, bool):
                try:
                    cand = int(raw_port)
                    if 1 <= cand <= 65535:
                        port = cand
                except (TypeError, ValueError):
                    port = 0

            api_base = _normalize_base_url(
                str(data.get("openai_base_url") or data.get("api_base") or "")
            )
            if not api_base and port > 0:
                api_base = f"http://127.0.0.1:{port}/v1"
            if not api_base and data.get("url"):
                api_base = _normalize_base_url(str(data.get("url") or ""), ensure_v1=True)
            if not api_base:
                continue

            return {
                "running": True,
                "backend": str(data.get("backend") or "local"),
                "api_base": api_base,
                "model_id": str(data.get("model_id") or data.get("model_name") or "").strip(),
                "port": port,
            }
        return inactive

    def _read_local_api_key_from_state(self) -> str:
        candidates = (
            [self._engine_state_override]
            if self._engine_state_override is not None
            else [PROJECT_ROOT / ".engine_state.json", PROJECT_ROOT / "runtime" / ".engine_state.json"]
        )
        for path in candidates:
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    return str(data.get("api_key") or "").strip()
            except Exception:
                continue
        return ""

    def _sync_proc_state_unlocked(self) -> tuple[bool, Optional[int], str]:
        mp = self._proc
        if mp is not None and mp.poll() is not None:
            self._proc = None
            self._bot_tag = ""
            mp = None
        if mp is None:
            return False, None, ""
        return True, int(mp.pid), self._bot_tag

    def is_running(self) -> bool:
        with self._lock:
            running, _pid, _tag = self._sync_proc_state_unlocked()
            return running

    def clear_logs(self) -> Dict[str, Any]:
        with self._lock:
            self._logs.clear()
        return {"ok": True, "logs": []}

    def _query_mcp_url(self, ensure: bool = False) -> str:
        provider = self._mcp_url_provider
        if provider is None:
            return ""
        try:
            return _normalize_base_url(str(provider(ensure) or ""))
        except Exception as exc:
            if ensure:
                self._append_log(f"⚠️ 取得/啟動 MCP Server URL 失敗：{exc}", forward=True)
            return ""

    def get_status(self) -> Dict[str, Any]:
        node_available, node_version, _node_bin = self._detect_node()
        deps_installed = self._deps_installed()
        active_local_engine = self._read_active_local_engine()
        live_mcp_url = self._query_mcp_url(ensure=False)
        with self._lock:
            running, pid, bot_tag = self._sync_proc_state_unlocked()
            installing = self._installing
            cfg = self._read_config_unlocked()
            logs = list(self._logs)
        dual_brain_url = str(cfg.get("dual_brain_url") or DEFAULT_DUAL_BRAIN_URL)
        dual_brain_running = _is_tcp_open(dual_brain_url, timeout_s=0.15)
        return {
            "ok": True,
            "running": running,
            "pid": pid,
            "bot_tag": bot_tag,
            "node_available": node_available,
            "node_version": node_version,
            "deps_installed": deps_installed,
            "installing": installing,
            "active_local_engine": active_local_engine,
            "dual_brain_running": dual_brain_running,
            "dual_brain_url": dual_brain_url,
            "mcp_server": {
                "running": bool(live_mcp_url),
                "url": live_mcp_url or "",
            },
            "mcp_tool_catalog": copy.deepcopy(MCP_TOOL_CATALOG),
            "presets": copy.deepcopy(self._presets),
            "config": self._masked_config(cfg),
            "logs": logs,
        }

    def _stream_bot_output(self, mp: ManagedProcess) -> None:
        try:
            stream = mp.stdout
            if stream is not None:
                for raw_line in iter(stream.readline, ""):
                    line = str(raw_line or "").rstrip("\r\n")
                    if not line:
                        continue
                    self._append_log(line)
                    m = _READY_RE.search(line)
                    if m:
                        tag = m.group(1).strip()
                        with self._lock:
                            if self._proc is mp:
                                self._bot_tag = tag
                        self._append_log(f"🟢 Bot 已就緒：{tag}", forward=True)
        except Exception as exc:
            self._append_log(f"⚠️ 讀取日誌異常：{exc}")
        finally:
            exit_code: Optional[int] = None
            try:
                exit_code = mp.wait(timeout=1.0)
            except Exception:
                exit_code = mp.poll()
            with self._lock:
                if self._proc is mp:
                    self._proc = None
                    self._bot_tag = ""
            if exit_code is not None and exit_code != 0:
                self._append_log(f"❌ DC Bot 已異常退出（code={exit_code}）", forward=True)
            else:
                self._append_log("⏹ DC Bot 已停止。", forward=True)

    def start(self) -> Dict[str, Any]:
        node_available, _node_ver, node_bin = self._detect_node()
        if not node_available or not node_bin:
            return {"ok": False, "error": "找不到 Node.js，請先安裝 Node.js 18 以上版本並加入 PATH。"}

        if not self._bot_script.is_file():
            return {"ok": False, "error": f"找不到 DC Bot 主程式：{self._bot_script}"}

        if not self._deps_installed():
            return {"ok": False, "error": "尚未安裝 discord.js 依賴套件，請先點擊「安裝依賴」。"}

        with self._lock:
            running, pid, _tag = self._sync_proc_state_unlocked()
            if running:
                return {"ok": True, "running": True, "pid": pid, "status": self.get_status()}
            cfg = self._read_config_unlocked()

        if not str(cfg.get("discord_token") or "").strip():
            return {"ok": False, "error": "請先填入 Discord Bot Token 並儲存設定。"}

        mode = str(cfg.get("mode") or "external").strip().lower()
        if mode == "external":
            provider_id = str(cfg.get("provider_id") or "nvidia").strip().lower()
            if not str(cfg.get("base_url") or "").strip():
                return {"ok": False, "error": "外部 API 模式請填寫 base_url。"}
            if not str(cfg.get("model") or "").strip():
                return {"ok": False, "error": "外部 API 模式請填寫 model。"}
            if provider_id != "custom" and not str(cfg.get("api_key") or "").strip():
                return {"ok": False, "error": f"外部 API 模式（{provider_id}）請先填入 API Key 並儲存。"}
        elif mode == "local":
            live = self._read_active_local_engine()
            if not live["running"] and not str(cfg.get("local_base_url") or "").strip():
                return {"ok": False, "error": "本地模式未偵測到執行中的引擎，請先啟動本地引擎或填寫 local_base_url。"}
        elif mode == "dual_brain":
            db_url = str(cfg.get("dual_brain_url") or DEFAULT_DUAL_BRAIN_URL)
            if not _is_tcp_open(db_url, timeout_s=0.15):
                self._append_log(f"⚠️ 提醒：雙腦 Router（{db_url}）目前尚未連線，請確認已開啟。")

        # Ensure config file exists before launching Node process
        with self._lock:
            if not self._config_path.is_file():
                _atomic_write_json(self._config_path, cfg, indent=2)

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["DC_BOT_CONFIG_PATH"] = str(self._config_path)
        if self._engine_state_override is not None:
            env["DC_BOT_ENGINE_STATE_PATH"] = str(self._engine_state_override)

        if bool(cfg.get("mcp_enabled", True)):
            custom_mcp_url = _normalize_base_url(str(cfg.get("mcp_url") or ""))
            resolved_mcp_url = custom_mcp_url
            if not resolved_mcp_url and self._mcp_url_provider is not None:
                resolved_mcp_url = self._query_mcp_url(ensure=True)
                if not resolved_mcp_url:
                    self._append_log(
                        "⚠️ 內建 MCP Server 暫時無法啟動，DC Bot 將先以純對話模式啟動。",
                        forward=True,
                    )
            if resolved_mcp_url:
                env["DC_BOT_MCP_URL"] = resolved_mcp_url
            else:
                env.pop("DC_BOT_MCP_URL", None)
        else:
            env["DC_BOT_MCP_URL"] = ""

        try:
            mp = spawn_managed_process(
                [node_bin, str(self._bot_script)],
                cwd=self._bot_dir,
                env=env,
                below_normal_priority=False,
                text=True,
                encoding="utf-8",
                errors="replace",
                backend="dc_bot",
                model_name=str(cfg.get("model") or mode),
            )
        except Exception as exc:
            msg = f"啟動 DC Bot 失敗：{exc}"
            self._append_log(f"❌ {msg}", forward=True)
            return {"ok": False, "error": msg}

        with self._lock:
            self._proc = mp
            self._bot_tag = ""

        self._append_log(f"🚀 正在啟動 DC Bot（PID {mp.pid}, mode={mode}）...", forward=True)
        threading.Thread(
            target=self._stream_bot_output,
            args=(mp,),
            name="DcBotStdout",
            daemon=True,
        ).start()
        return {"ok": True, "running": True, "pid": int(mp.pid), "status": self.get_status()}

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            mp = self._proc
            self._proc = None
            self._bot_tag = ""
        if mp is not None:
            try:
                terminate_process_tree(mp, graceful_timeout_s=2.0)
            except Exception as exc:
                self._append_log(f"⚠️ 停止 DC Bot 時發生例外：{exc}")
            self._append_log("⏹ 已手動停止 DC Bot。", forward=True)
        return {"ok": True, "running": False, "status": self.get_status()}

    def toggle(self, action: Optional[str] = None) -> Dict[str, Any]:
        act = str(action or "").strip().lower()
        if act == "start":
            return self.start()
        if act == "stop":
            return self.stop()
        if self.is_running():
            return self.stop()
        return self.start()

    def install_deps(self) -> Dict[str, Any]:
        node_available, _node_ver, _node_bin = self._detect_node()
        if not node_available:
            return {"ok": False, "error": "找不到 Node.js，請先安裝 Node.js 18 以上版本。"}
        npm_bin = shutil.which("npm") or (shutil.which("npm.cmd") if os.name == "nt" else None)
        if not npm_bin:
            return {"ok": False, "error": "找不到 npm 指令，請確認 Node.js 環境是否完整。"}

        with self._lock:
            if self._installing:
                return {"ok": False, "error": "依賴套件正在安裝中，請稍候..."}
            self._installing = True

        self._append_log("📦 開始執行 npm install --no-audit --no-fund ...", forward=True)

        def _worker() -> None:
            mp: Optional[ManagedProcess] = None
            ok = False
            try:
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                mp = spawn_managed_process(
                    [npm_bin, "install", "--no-audit", "--no-fund"],
                    cwd=self._bot_dir,
                    env=env,
                    below_normal_priority=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    backend="dc_bot_npm",
                )
                with self._lock:
                    self._install_proc = mp
                if mp.stdout is not None:
                    for raw_line in iter(mp.stdout.readline, ""):
                        line = str(raw_line or "").rstrip("\r\n")
                        if line:
                            self._append_log(f"[npm] {line}")
                rc = mp.wait(timeout=300)
                ok = rc == 0 and self._deps_installed()
                if ok:
                    self._append_log("✅ discord.js 依賴安裝完成！", forward=True)
                else:
                    self._append_log(f"❌ npm install 結束（code={rc}），請查看日誌。", forward=True)
            except Exception as exc:
                self._append_log(f"❌ 安裝依賴失敗：{exc}", forward=True)
            finally:
                if mp is not None:
                    try:
                        mp.close_job_handle()
                    except Exception:
                        pass
                with self._lock:
                    self._install_proc = None
                    self._installing = False

        threading.Thread(target=_worker, name="DcBotNpmInstall", daemon=True).start()
        return {"ok": True, "installing": True, "status": self.get_status()}

    def test_api(self, override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cfg = self.load_config()
        ov = override if isinstance(override, dict) else {}
        mode = str(ov.get("mode") or cfg.get("mode") or "external").strip().lower()
        if mode not in VALID_MODES:
            mode = "external"

        if mode == "external":
            provider_id = str(ov.get("provider_id") or cfg.get("provider_id") or "nvidia").strip().lower()
            base_url = _normalize_base_url(str(ov.get("base_url") or cfg.get("base_url") or ""))
            raw_ov_key = str(ov.get("api_key") or "").strip()
            pkeys = cfg.get("provider_keys") if isinstance(cfg.get("provider_keys"), dict) else {}
            saved_key = str(pkeys.get(provider_id) or (cfg.get("api_key") if provider_id == str(cfg.get("provider_id") or "").strip().lower() else "") or "").strip()
            api_key = raw_ov_key or saved_key
            model = str(ov.get("model") or cfg.get("model") or "").strip()
            if not base_url or not model:
                return {"ok": False, "latency_ms": 0, "model": model, "reply": "", "error": "缺少 base_url 或 model 設定"}
            if provider_id != "custom" and not api_key:
                return {"ok": False, "latency_ms": 0, "model": model, "reply": "", "error": "尚未填入外部 API Key"}
        elif mode == "local":
            live = self._read_active_local_engine()
            if live["running"]:
                base_url = live["api_base"]
                model = live["model_id"] or str(ov.get("local_model") or cfg.get("local_model") or "local-model")
                api_key = self._read_local_api_key_from_state() or str(cfg.get("local_api_key") or "").strip()
            else:
                base_url = _normalize_base_url(str(ov.get("local_base_url") or cfg.get("local_base_url") or ""))
                model = str(ov.get("local_model") or cfg.get("local_model") or "local-model").strip() or "local-model"
                api_key = str(cfg.get("local_api_key") or "").strip()
                if not base_url:
                    return {"ok": False, "latency_ms": 0, "model": model, "reply": "", "error": "本地引擎未啟動且未設定 local_base_url"}
        else:
            base_url = _normalize_base_url(str(cfg.get("dual_brain_url") or DEFAULT_DUAL_BRAIN_URL))
            model = "dual-brain-auto"
            api_key = ""

        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": "請只回覆 OK"}],
                "max_tokens": 24,
                "temperature": 0,
                "stream": False,
            }
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            latency_ms = int((time.monotonic() - t0) * 1000)
            data = json.loads(raw) if raw.strip() else {}
            content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            if cfg.get("strip_thinking_tags", True):
                content = _THINK_RE.sub("", content).strip()
            return {
                "ok": True,
                "latency_ms": latency_ms,
                "model": str(data.get("model") or model),
                "reply": content.strip(),
                "error": "",
            }
        except urllib.error.HTTPError as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            detail = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
                err_json = json.loads(err_body)
                detail = str((err_json.get("error") or {}).get("message") or err_json.get("detail") or err_body[:200])
            except Exception:
                detail = f"HTTP {exc.code}"
            return {
                "ok": False,
                "latency_ms": latency_ms,
                "model": model,
                "reply": "",
                "error": detail,
            }
        except Exception as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            return {
                "ok": False,
                "latency_ms": latency_ms,
                "model": model,
                "reply": "",
                "error": str(exc),
            }
