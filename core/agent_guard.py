"""External Permission Firewall & Human-in-the-Loop Approval Queue for AI Agents."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHIELD_CONFIG_PATH = PROJECT_ROOT / "config" / "agent_shield.json"
_CONFIG_WRITE_LOCK = threading.Lock()

VALID_MODES = ("deny", "ask", "allow")

CAPABILITY_CATALOG: List[Dict[str, str]] = [
    {
        "id": "db_read",
        "label": "查詢 E/F 槽資料庫與 MausBot/Orca 進度",
        "desc": "唯讀檢索本地資產庫、筆記與背景任務狀態",
        "default": "allow",
    },
    {
        "id": "bg_research",
        "label": "背景自主聯網查詢與循環研究",
        "desc": "允許 Agent 在背景定時或循環查詢網路資料與整理報告",
        "default": "allow",
    },
    {
        "id": "db_write",
        "label": "寫入／修改 E/F 槽資料庫與檔案",
        "desc": "寫入筆記、修改檔案或匯入資料進本地資料庫",
        "default": "ask",
    },
    {
        "id": "self_skill",
        "label": "自主尋找與安裝新 Skill",
        "desc": "允許 Agent 搜尋、下載或自我撰寫新技能 SOP",
        "default": "ask",
    },
    {
        "id": "self_mcp",
        "label": "自主安裝與掛載新 MCP Server",
        "desc": "允許 Agent 自行新增外部 MCP 工具伺服器（高風險）",
        "default": "deny",
    },
    {
        "id": "soul_edit",
        "label": "自主修改 SOUL 與人格風格",
        "desc": "允許 Agent 根據相處經驗自行更新靈魂設定與互動習慣",
        "default": "ask",
    },
    {
        "id": "computer_use",
        "label": "操控電腦鍵鼠（Windows Computer-Use）",
        "desc": "透過截圖座標點擊、agent-desktop 與鍵鼠注入操作桌面軟體（雙擊 Esc 急停）",
        "default": "ask",
    },
    {
        "id": "camera_watch",
        "label": "視訊鏡頭主動觀察桌前動態",
        "desc": "允許桌寵透過攝影機定期觀察你並主動搭話（隱私開關）",
        "default": "deny",
    },
]

VALID_CAPABILITIES = {item["id"] for item in CAPABILITY_CATALOG}

EXTERNAL_API_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "nvidia",
        "name": "NVIDIA NIM（免費額度）",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "key_placeholder": "貼上 NVIDIA API Key (nvapi-...)",
        "signup_url": "https://build.nvidia.com",
        "models": [
            "meta/llama-3.3-70b-instruct",
            "qwen/qwen3-235b-a22b",
            "deepseek-ai/deepseek-r1",
            "nvidia/llama-3.1-nemotron-ultra-253b-v1",
        ],
    },
    {
        "id": "opencode",
        "name": "OpenCode Zen（免費模型）",
        "base_url": "https://opencode.ai/zen/v1",
        "key_placeholder": "貼上 OpenCode Zen API Key",
        "signup_url": "https://opencode.ai/zen",
        "models": [
            "deepseek-v4-flash-free",
            "qwen3.6-plus-free",
            "minimax-m3-free",
            "nemotron-3-ultra-free",
            "mimo-v2.5-free",
            "big-pickle",
        ],
    },
    {
        "id": "gemini",
        "name": "Google Gemini（免費額度）",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_placeholder": "貼上 Google AI Studio API Key (AIza...)",
        "signup_url": "https://aistudio.google.com/apikey",
        "models": [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
        ],
    },
    {
        "id": "groq",
        "name": "Groq（免費極速）",
        "base_url": "https://api.groq.com/openai/v1",
        "key_placeholder": "貼上 Groq API Key (gsk_...)",
        "signup_url": "https://console.groq.com/keys",
        "models": [
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "deepseek-r1-distill-llama-70b",
        ],
    },
    {
        "id": "openrouter",
        "name": "OpenRouter（:free 免費池）",
        "base_url": "https://openrouter.ai/api/v1",
        "key_placeholder": "貼上 OpenRouter API Key (sk-or-...)",
        "signup_url": "https://openrouter.ai/keys",
        "models": [
            "meta-llama/llama-3.3-70b-instruct:free",
            "deepseek/deepseek-r1:free",
            "qwen/qwen3-235b-a22b:free",
        ],
    },
    {
        "id": "custom",
        "name": "自訂 OpenAI 相容 API",
        "base_url": "https://api.openai.com/v1",
        "key_placeholder": "貼上自訂 API Key (sk-...)",
        "signup_url": "",
        "models": ["gpt-4o-mini"],
    },
]

DEFAULT_SHIELD_CONFIG: Dict[str, Any] = {
    "router": {
        "enabled": True,
        "host": "127.0.0.1",
        "port": 18780,
        "mode": "auto",  # auto | cloud | nvidia | local
        "provider_id": "nvidia",
        "cloud_base_url": "https://integrate.api.nvidia.com/v1",
        "cloud_api_key": "",
        "cloud_model": "meta/llama-3.3-70b-instruct",
        "provider_keys": {},
        "nvidia_base_url": "https://integrate.api.nvidia.com/v1",
        "nvidia_api_key": "",
        "nvidia_model": "meta/llama-3.3-70b-instruct",
        "auto_fallback_local": True,
        "fallback_on_refusal": True,
    },
    "permissions": {item["id"]: item["default"] for item in CAPABILITY_CATALOG},
    "persona": {
        "name": "Nova",
        "user_callname": "阿潘",
        "style_preset": "comrade",  # comrade | companion | researcher | speed
        "wake_word": "Hey Nova, 諾娃",
        "tts_engine": "edge_tts",  # edge_tts | fish_audio | gpt_sovits | openai_tts
        "tts_voice": "zh-TW-HsiaoChenNeural",
        "live2d_model": "shizuku-local",
        "vtuber_url": "http://127.0.0.1:12393",
        "soul_prompt": "你是 Nova，常駐在阿潘電腦裡的專屬戰友兼生活夥伴。講話自然口語、像平輩戰友一樣有主見又偶爾幽默吐槽，禁用客服腔；在桌前能陪他研究、看鏡頭給情緒價值，在背景能幫他盯進度與做研究。",
    },
    "emergency_stop": False,
    "computer_use_port": 8776,
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_shield_config(path: Optional[Path] = None) -> Dict[str, Any]:
    target = path or SHIELD_CONFIG_PATH
    if not target.is_file():
        return _deep_merge(DEFAULT_SHIELD_CONFIG, {})
    try:
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict):
            return _deep_merge(DEFAULT_SHIELD_CONFIG, raw)
    except Exception:
        pass
    return _deep_merge(DEFAULT_SHIELD_CONFIG, {})


def save_shield_config(cfg: Dict[str, Any], path: Optional[Path] = None) -> None:
    target = path or SHIELD_CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    merged = _deep_merge(DEFAULT_SHIELD_CONFIG, cfg)
    payload = json.dumps(merged, ensure_ascii=False, indent=2) + "\n"
    with _CONFIG_WRITE_LOCK:
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.stem}_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
                tmp_path = Path(fh.name)
            last_err: Optional[OSError] = None
            for attempt in range(6):
                try:
                    os.replace(tmp_path, target)
                    tmp_path = None
                    last_err = None
                    break
                except OSError as exc:
                    last_err = exc
                    time.sleep(0.015 * (attempt + 1))
            if last_err is not None:
                raise last_err
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass


class AgentGuard:
    """Thread-safe policy enforcer + blocking human-in-the-loop approval queue."""

    def __init__(
        self,
        config_path: Optional[Path] = None,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._path = config_path or SHIELD_CONFIG_PATH
        self._log_cb = log_cb
        self._lock = threading.RLock()
        self._cfg = load_shield_config(self._path)
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._events: Dict[str, threading.Event] = {}
        self._decisions: Dict[str, str] = {}
        self._audit_log: List[Dict[str, Any]] = []

    def _log(self, msg: str) -> None:
        if self._log_cb:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    def _record_audit(self, capability: str, action: str, outcome: str, detail: str = "") -> None:
        with self._lock:
            self._audit_log.append({
                "ts": datetime.now().strftime("%H:%M:%S"),
                "capability": capability,
                "action": action,
                "outcome": outcome,
                "detail": detail[:240],
            })
            if len(self._audit_log) > 80:
                self._audit_log = self._audit_log[-80:]

    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return _deep_merge(DEFAULT_SHIELD_CONFIG, self._cfg)

    def update_permissions(self, updates: Dict[str, str]) -> Dict[str, Any]:
        applied: Dict[str, str] = {}
        with self._lock:
            perms = dict(self._cfg.get("permissions") or {})
            for k, v in (updates or {}).items():
                if k not in VALID_CAPABILITIES:
                    continue
                mode = str(v).strip().lower()
                if mode in VALID_MODES:
                    perms[k] = mode
                    applied[k] = mode
            self._cfg["permissions"] = perms
            save_shield_config(self._cfg, self._path)
        if applied:
            self._log(f"🛡️ [權限防火牆] 已更新權限矩陣：{applied}")
        return self.get_config()

    def update_persona(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            persona = dict(self._cfg.get("persona") or {})
            for k, v in (updates or {}).items():
                if k in DEFAULT_SHIELD_CONFIG["persona"]:
                    persona[k] = str(v)
            self._cfg["persona"] = persona
            save_shield_config(self._cfg, self._path)
        self._log(f"✨ [Nova 人物設定] 已更新：{persona.get('name')} ({persona.get('style_preset')})")
        return self.get_config()

    def update_router_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        updates = updates or {}
        with self._lock:
            router = dict(self._cfg.get("router") or {})
            pkeys = dict(router.get("provider_keys") or {})
            if "nvidia" not in pkeys and str(router.get("nvidia_api_key") or "").strip():
                pkeys["nvidia"] = str(router["nvidia_api_key"]).strip()
            for k, v in updates.items():
                if k == "mode" and str(v) not in ("auto", "cloud", "nvidia", "local"):
                    continue
                if k == "provider_keys" and isinstance(v, dict):
                    for pk, pv in v.items():
                        clean_val = str(pv or "").strip()
                        if clean_val:
                            pkeys[str(pk).strip().lower()] = clean_val
                        else:
                            pkeys.pop(str(pk).strip().lower(), None)
                    continue
                router[k] = v

            pid = str(router.get("provider_id") or "nvidia").strip().lower()
            router["provider_id"] = pid

            # Auto-apply preset base_url/model when switching provider_id without explicit overrides
            if "provider_id" in updates:
                preset = next((p for p in EXTERNAL_API_PRESETS if p.get("id") == pid), None)
                if preset is not None:
                    if "cloud_base_url" not in updates and not (pid == "nvidia" and "nvidia_base_url" in updates):
                        router["cloud_base_url"] = str(preset.get("base_url") or "")
                    if "cloud_model" not in updates and not (pid == "nvidia" and "nvidia_model" in updates):
                        models = preset.get("models") or []
                        if models:
                            router["cloud_model"] = str(models[0])

            # Keep cloud_* and per-provider saved keys in sync (including explicit empty-string clearing)
            if "cloud_api_key" in updates:
                ck = str(updates["cloud_api_key"] or "").strip()
                router["cloud_api_key"] = ck
                if ck:
                    pkeys[pid] = ck
                else:
                    pkeys.pop(pid, None)
                    if pid == "nvidia":
                        router["nvidia_api_key"] = ""
            if "nvidia_api_key" in updates:
                nk = str(updates["nvidia_api_key"] or "").strip()
                router["nvidia_api_key"] = nk
                if nk:
                    pkeys["nvidia"] = nk
                else:
                    pkeys.pop("nvidia", None)
                if pid == "nvidia" and "cloud_api_key" not in updates:
                    router["cloud_api_key"] = nk
            if ("provider_id" in updates or "provider_keys" in updates) and "cloud_api_key" not in updates:
                router["cloud_api_key"] = pkeys.get(pid, "")
            if pid == "nvidia":
                router["nvidia_api_key"] = pkeys.get("nvidia", "")
                if router.get("cloud_model"):
                    router["nvidia_model"] = router["cloud_model"]
                if router.get("cloud_base_url"):
                    router["nvidia_base_url"] = router["cloud_base_url"]
            router["provider_keys"] = pkeys
            self._cfg["router"] = router
            save_shield_config(self._cfg, self._path)
        self._log(
            f"🧠 [Nova 雙腦 Router] 已更新：mode={router.get('mode')} | provider={router.get('provider_id')} | model={router.get('cloud_model')}"
        )
        return self.get_config()

    def set_emergency_stop(self, active: bool) -> Dict[str, Any]:
        save_err: Optional[Exception] = None
        with self._lock:
            self._cfg["emergency_stop"] = bool(active)
            if active:
                cancelled: List[Dict[str, Any]] = []
                for req_id, ev in list(self._events.items()):
                    req = self._pending.pop(req_id, None)
                    self._events.pop(req_id, None)
                    self._decisions[req_id] = "emergency_stop"
                    ev.set()
                    if req is not None:
                        cancelled.append(req)
                for req in list(self._pending.values()):
                    cancelled.append(req)
                self._pending.clear()
                for req in cancelled:
                    self._record_audit(
                        str(req.get("capability") or "unknown"),
                        str(req.get("action") or ""),
                        "EMERGENCY_BLOCKED",
                        str(req.get("detail") or ""),
                    )
            try:
                save_shield_config(self._cfg, self._path)
            except Exception as exc:
                save_err = exc
        if save_err is not None:
            self._log(f"⚠️ [急停持久化警告] 記憶體急停已生效，但設定檔寫入失敗：{save_err}")
        if active:
            self._log("🛑 [急停啟動] 已鎖死所有修改權限與鍵鼠操控，並拒絕全部待審批請求！")
        else:
            self._log("✅ [急停解除] 權限防火牆恢復正常審批機制。")
        return self.get_config()

    def list_pending(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._pending.values())

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "catalog": CAPABILITY_CATALOG,
                "permissions": dict(self._cfg.get("permissions") or {}),
                "emergency_stop": bool(self._cfg.get("emergency_stop", False)),
                "pending": list(self._pending.values()),
                "audit_log": list(reversed(self._audit_log[-25:])),
            }

    def decide(self, request_id: str, approved: bool) -> bool:
        with self._lock:
            if self._cfg.get("emergency_stop", False):
                return False
            ev = self._events.get(request_id)
            req = self._pending.get(request_id)
            if ev is None or req is None:
                return False
            self._pending.pop(request_id, None)
            self._events.pop(request_id, None)
            self._decisions[request_id] = "approved" if approved else "denied"
            ev.set()
        tag = "APPROVED" if approved else "DENIED"
        self._record_audit(req["capability"], req["action"], tag, req.get("detail", ""))
        self._log(
            f"{'✅ [已核准]' if approved else '❌ [已拒絕]'} {req['capability']} ➔ {req['action']}"
        )
        return True

    def check_or_request(
        self,
        capability: str,
        action: str,
        detail: str = "",
        *,
        timeout_s: float = 90.0,
    ) -> Dict[str, Any]:
        """Evaluate policy for capability; if 'ask', block until user approves or times out."""
        req_id = ""
        ev: Optional[threading.Event] = None
        immediate_log: Optional[str] = None
        immediate_result: Optional[Dict[str, Any]] = None

        with self._lock:
            if self._cfg.get("emergency_stop", False) and capability not in ("db_read",):
                self._record_audit(capability, action, "EMERGENCY_BLOCKED", detail)
                immediate_result = {
                    "allowed": False,
                    "decision": "emergency_stop",
                    "reason": "急停開關已啟動，所有修改與鍵鼠操控已鎖死。",
                }
            else:
                mode = str((self._cfg.get("permissions") or {}).get(capability, "ask")).lower()
                if mode == "allow":
                    self._record_audit(capability, action, "AUTO_ALLOW", detail)
                    immediate_result = {"allowed": True, "decision": "allow", "reason": "權限矩陣已設為放行"}
                elif mode == "deny":
                    self._record_audit(capability, action, "POLICY_DENY", detail)
                    immediate_log = f"🔒 [權限攔截] 拒絕 {capability} ➔ {action}"
                    immediate_result = {
                        "allowed": False,
                        "decision": "deny",
                        "reason": f"權限 '{capability}' 目前為鎖定狀態，請於 Studio 2.0 調整權限。",
                    }
                else:
                    # mode == "ask": atomically enqueue inside the same lock to eliminate TOCTOU
                    req_id = uuid.uuid4().hex[:10]
                    ev = threading.Event()
                    ticket = {
                        "id": req_id,
                        "capability": capability,
                        "action": action,
                        "detail": detail[:500],
                        "created_at": datetime.now().strftime("%H:%M:%S"),
                        "expires_in": max(0, int(timeout_s)),
                    }
                    self._pending[req_id] = ticket
                    self._events[req_id] = ev

        if immediate_log:
            self._log(immediate_log)
        if immediate_result is not None:
            return immediate_result

        assert ev is not None
        self._log(f"✋ [待審批 #{req_id}] {capability} 請求執行：{action}（請至 Studio 2.0 核准）")
        wait_sec = max(0.0, float(timeout_s))
        signaled = ev.wait(timeout=wait_sec)

        with self._lock:
            self._pending.pop(req_id, None)
            self._events.pop(req_id, None)
            decision_tag = self._decisions.pop(req_id, "denied") if signaled else "timeout"

        if not signaled:
            self._record_audit(capability, action, "TIMEOUT_DENY", detail)
            self._log(f"⏱️ [審批逾時] #{req_id} 未獲回應，已自動拒絕。")
            return {"allowed": False, "decision": "timeout", "reason": "等待人工審批逾時，已自動拒絕。"}

        if decision_tag == "emergency_stop":
            return {
                "allowed": False,
                "decision": "emergency_stop",
                "reason": "急停開關已啟動，待審批請求已強制中止。",
            }

        approved = decision_tag == "approved"
        return {
            "allowed": approved,
            "decision": "approved" if approved else "denied",
            "reason": "使用者已核准本次操作" if approved else "使用者已拒絕本次操作",
        }
