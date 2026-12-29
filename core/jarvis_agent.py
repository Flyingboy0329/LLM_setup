"""Streaming Jarvis Agent loop with Mini-ICM prompt, tool gating, and vision support."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List, Optional

import requests

from core.jarvis_memory import JarvisMemoryManager
from core.jarvis_persona import PersonaSandbox
from core.jarvis_vision import capture_camera_frame, should_trigger_vision
from core.tools import get_active_backend_endpoint, get_system_telemetry, unified_web_search


def build_jarvis_system_prompt(
    *,
    memory: JarvisMemoryManager,
    permission_label: str,
    tier_label: str,
    persona: Optional[PersonaSandbox] = None,
    assistant_name: str = "Jarvis",
    mcp_tool_count: int = 0,
) -> str:
    """Build a compact Mini-ICM + live Persona system prompt suited for <20B to 100B+ models."""
    context_map = memory.read_context_map(max_chars=1600)
    persona_block = persona.render_for_prompt() if persona else ""
    name = (assistant_name or "Jarvis").strip()
    mcp_line = (
        f"4. 目前已透過 MCP 萬用插座掛載 {mcp_tool_count} 個外部工具（名稱以 mcp__ 開頭），可直接呼叫協助完成任務。\n"
        if mcp_tool_count > 0
        else ""
    )
    return (
        f"你是 {name}，兼顧陪伴、並肩作戰與高效率的本地私人 AI 助理。\n"
        f"當前算力檔位：{tier_label} ｜ 安全權限：{permission_label}\n"
        f"{persona_block}\n"
        "【核心紀律 (Mini-ICM & Persona Sandbox)】\n"
        "1. 回答口語自然、精準切中重點，程式碼或長清單放文字就好，語音感保持像戰友聊天。\n"
        "2. 當使用者表達對你語氣、稱呼或相處習慣的偏好時，主動呼叫 jarvis_update_persona 即時記錄進專屬沙盒（免審閱）。\n"
        "3. 涉及專案資料寫入或刪除時，一律走安全工具（僅限 D:\\ 與 E:\\），若被拒絕如實回報。\n"
        f"{mcp_line}"
        f"\n【Jarvis_Workspace/CONTEXT.md】\n{context_map}"
    )


def get_jarvis_tool_schemas(mcp_manager: Optional[Any] = None) -> List[Dict[str, Any]]:
    """OpenAI-compatible tool definitions exposed to Jarvis (7 core + mounted MCP tools)."""
    core_tools = [
        {
            "type": "function",
            "function": {
                "name": "jarvis_search_memory",
                "description": "搜尋 Local DataBase 語意向量庫與 Jarvis_Workspace 歷史筆記。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜尋關鍵字或問題"},
                        "limit": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "jarvis_read_file",
                "description": "讀取 D:\\ 或 E:\\ 白名單內的純文字檔案。",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "jarvis_write_note",
                "description": "在 Jarvis_Workspace 寫入筆記或報告，並自動更新 CONTEXT.md 與同步向量庫（受權限閘門保護）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "relative_path": {"type": "string", "description": "相對於 Jarvis_Workspace，例如 01_Memory/note.md"},
                        "content": {"type": "string"},
                        "title": {"type": "string"},
                        "project": {"type": "string", "default": "jarvis"},
                    },
                    "required": ["relative_path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "jarvis_delete_file",
                "description": "將 D:\\ 或 E:\\ 白名單檔案安全移至 Windows 資源回收桶（受權限閘門保護）。",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "jarvis_system_telemetry",
                "description": "查詢本機 CPU、記憶體與雙 GPU (5060 Ti / 3060) 即時狀態。",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "jarvis_update_persona",
                "description": "在 E:\\Local DataBase\\jarvis_persona 專屬沙盒內即時更新 Jarvis 的語氣風格、稱呼與相處習慣（僅限此單一沙盒，免審閱）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tone_style": {"type": "string", "description": "語氣風格描述"},
                        "user_callname": {"type": "string", "description": "對使用者的稱呼"},
                        "warmth_level": {"type": "integer", "description": "陪伴溫度 0~10"},
                        "humor_level": {"type": "integer", "description": "幽默度 0~10"},
                        "brevity": {"type": "string", "enum": ["short", "balanced", "detailed"]},
                        "add_habit": {"type": "string", "description": "新增一條學到的互動習慣"},
                        "active_mode": {"type": "string", "enum": ["companion", "tactical", "speed"]},
                        "reason": {"type": "string", "description": "此次微調原因"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "jarvis_web_search",
                "description": "搜尋即時網路資訊。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer", "default": 4},
                    },
                    "required": ["query"],
                },
            },
        },
    ]
    if mcp_manager is not None:
        core_tools.extend(mcp_manager.get_openai_tool_schemas())
    return core_tools


def execute_jarvis_tool(
    name: str,
    arguments: Dict[str, Any],
    *,
    memory: JarvisMemoryManager,
    persona: Optional[PersonaSandbox] = None,
    mcp_manager: Optional[Any] = None,
) -> str:
    """Execute one Jarvis tool safely and return JSON string output."""
    try:
        if name.startswith("mcp__"):
            if mcp_manager is None:
                return json.dumps({"ok": False, "error": "MCP Client 尚未啟用。"}, ensure_ascii=False)
            return mcp_manager.call_tool(name, arguments, guard=memory.guard)
        if name == "jarvis_update_persona":
            if persona is None:
                return json.dumps({"ok": False, "error": "人格沙盒未啟用。"}, ensure_ascii=False)
            res = persona.update_persona(
                tone_style=arguments.get("tone_style"),
                user_callname=arguments.get("user_callname"),
                warmth_level=arguments.get("warmth_level"),
                humor_level=arguments.get("humor_level"),
                brevity=arguments.get("brevity"),
                add_habit=arguments.get("add_habit"),
                active_mode=arguments.get("active_mode"),
                reason=str(arguments.get("reason") or "對話即時微調"),
            )
            return json.dumps(res, ensure_ascii=False)
        if name == "jarvis_search_memory":
            res = memory.search_memory(str(arguments.get("query", "")), limit=int(arguments.get("limit") or 5))
            return json.dumps(res, ensure_ascii=False)
        if name == "jarvis_read_file":
            res = memory.guard.read_text(str(arguments.get("path", "")))
            return json.dumps(
                {"ok": res.ok, "status": res.status, "message": res.message, "content": (res.content or "")[:6000]},
                ensure_ascii=False,
            )
        if name == "jarvis_write_note":
            res = memory.write_note(
                str(arguments.get("relative_path", "")),
                str(arguments.get("content", "")),
                title=str(arguments.get("title", "")),
                project=str(arguments.get("project", "jarvis")),
            )
            return json.dumps(res, ensure_ascii=False)
        if name == "jarvis_delete_file":
            res = memory.guard.delete_path(str(arguments.get("path", "")))
            return json.dumps({"ok": res.ok, "status": res.status, "message": res.message}, ensure_ascii=False)
        if name == "jarvis_system_telemetry":
            return json.dumps(get_system_telemetry(), ensure_ascii=False)
        if name == "jarvis_web_search":
            return json.dumps(
                unified_web_search(str(arguments.get("query", "")), max_results=int(arguments.get("max_results") or 4)),
                ensure_ascii=False,
            )
        return json.dumps({"ok": False, "error": f"未知工具：{name}"}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def run_jarvis_chat_turn(
    *,
    user_text: str,
    history: List[Dict[str, Any]],
    memory: JarvisMemoryManager,
    cfg: Dict[str, Any],
    permission_label: str,
    tier_info: Dict[str, Any],
    persona: Optional[PersonaSandbox] = None,
    assistant_name: str = "Jarvis",
    user_emotion: str = "",
    endpoint_url: Optional[str] = None,
    attached_image_b64: Optional[str] = None,
    auto_vision: bool = True,
    on_token: Optional[Callable[[str], None]] = None,
    on_thinking_slow: Optional[Callable[[], None]] = None,
    on_tool_event: Optional[Callable[[str, str], None]] = None,
    mcp_manager: Optional[Any] = None,
    max_tool_rounds: int = 4,
) -> Dict[str, Any]:
    """Execute a streaming Jarvis chat turn with optional vision and tool calling."""
    endpoint = endpoint_url
    model_name = "local-model"
    if not endpoint:
        info = get_active_backend_endpoint()
        if not info.get("active") or not info.get("url"):
            return {
                "ok": False,
                "error": "目前沒有偵測到執行中的本地模型！請先到「▶ 執行」頁面啟動 llama.cpp / Strata / Basalt。",
            }
        endpoint = str(info["url"])
        model_name = str(info.get("model_name") or "local-model")

    vision_capture = None
    vision_cfg = cfg.get("vision", {})
    if not attached_image_b64 and auto_vision and should_trigger_vision(
        user_text, vision_cfg.get("vision_trigger_keywords", [])
    ):
        cap = capture_camera_frame(
            camera_index=int(vision_cfg.get("fallback_index", 0) or 0),
            capture_size=tuple(vision_cfg.get("capture_size", [1280, 720])),
            save_dir=memory.workspace_root / "03_Captures",
        )
        if cap.get("ok"):
            attached_image_b64 = str(cap["base64_jpeg"])
            vision_capture = cap
            if on_tool_event:
                on_tool_event("vision", f"📸 已自動擷取鏡頭畫面 ({cap.get('saved_path')})")
        else:
            if on_tool_event:
                on_tool_event("vision_warn", f"⚠️ 視覺觸發未成功：{cap.get('error')}")

    tools = get_jarvis_tool_schemas(mcp_manager=mcp_manager)
    mcp_tool_count = max(0, len(tools) - 7)
    system_prompt = build_jarvis_system_prompt(
        memory=memory,
        permission_label=permission_label,
        tier_label=str(tier_info.get("label") or ""),
        persona=persona,
        assistant_name=assistant_name,
        mcp_tool_count=mcp_tool_count,
    )

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-10:])

    effective_user_text = f"[語音情緒感知：{user_emotion}] {user_text}" if user_emotion else user_text
    if attached_image_b64:
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": effective_user_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{attached_image_b64}"}},
            ],
        })
    else:
        messages.append({"role": "user", "content": effective_user_text})

    audio_cfg = cfg.get("audio", {})
    slow_delay = float(audio_cfg.get("thinking_filler_delay_sec", 2.5) or 2.5)
    filler_enabled = bool(tier_info.get("thinking_filler_audio", False))

    url = f"{endpoint.rstrip('/')}/v1/chat/completions"
    full_reply = ""

    for _round in range(max_tool_rounds):
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "temperature": 0.6,
            "tools": tools,
        }
        start_t = time.monotonic()
        first_token_seen = False
        filler_sent = False
        round_text = ""
        tool_calls_acc: Dict[int, Dict[str, str]] = {}

        try:
            with requests.post(url, json=payload, stream=True, timeout=(8.0, 180.0)) as resp:
                if resp.status_code == 400 and "tools" in payload:
                    # Retry without tools for models/servers that reject OpenAI tool schemas
                    payload.pop("tools", None)
                else:
                    resp.raise_for_status()

                if resp.status_code == 400:
                    with requests.post(url, json=payload, stream=True, timeout=(8.0, 180.0)) as retry_resp:
                        retry_resp.raise_for_status()
                        round_text, tool_calls_acc, first_token_seen = _consume_sse_stream(
                            retry_resp,
                            start_t=start_t,
                            slow_delay=slow_delay,
                            filler_enabled=filler_enabled,
                            on_token=on_token,
                            on_thinking_slow=on_thinking_slow,
                        )
                else:
                    round_text, tool_calls_acc, first_token_seen = _consume_sse_stream(
                        resp,
                        start_t=start_t,
                        slow_delay=slow_delay,
                        filler_enabled=filler_enabled,
                        on_token=on_token,
                        on_thinking_slow=on_thinking_slow,
                    )
        except Exception as exc:
            return {"ok": False, "error": f"連線本地推論引擎失敗 ({url})：{exc}"}

        if not tool_calls_acc:
            full_reply = round_text
            break

        # Execute tool calls and continue loop
        tc_list = []
        for idx in sorted(tool_calls_acc):
            tc = tool_calls_acc[idx]
            tc_list.append({
                "id": tc["id"] or f"call_{idx}",
                "type": "function",
                "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"},
            })

        messages.append({"role": "assistant", "content": round_text or None, "tool_calls": tc_list})
        for tc in tc_list:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]
            try:
                parsed_args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                parsed_args = {}
            if on_tool_event:
                on_tool_event("tool_call", f"🛠️ 呼叫 `{fn_name}` ({raw_args[:120]})")
            result_str = execute_jarvis_tool(fn_name, parsed_args, memory=memory, persona=persona, mcp_manager=mcp_manager)
            if on_tool_event:
                on_tool_event("tool_result", f"📦 `{fn_name}` 回傳：{result_str[:180]}")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result_str})

    return {
        "ok": True,
        "reply": full_reply.strip(),
        "endpoint": endpoint,
        "model_name": model_name,
        "vision_capture": vision_capture,
    }


def _consume_sse_stream(
    resp: requests.Response,
    *,
    start_t: float,
    slow_delay: float,
    filler_enabled: bool,
    on_token: Optional[Callable[[str], None]],
    on_thinking_slow: Optional[Callable[[], None]],
) -> tuple[str, Dict[int, Dict[str, str]], bool]:
    first_token_seen = False
    filler_fired = False
    text_parts: List[str] = []
    tool_calls_acc: Dict[int, Dict[str, str]] = {}

    for raw_bytes in resp.iter_lines(decode_unicode=False):
        if filler_enabled and not first_token_seen and not filler_fired:
            if (time.monotonic() - start_t) >= slow_delay:
                filler_fired = True
                if on_thinking_slow:
                    on_thinking_slow()

        if not raw_bytes:
            continue
        raw_line = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, bytes) else str(raw_bytes)
        if not raw_line.startswith("data:"):
            continue
        data_str = raw_line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}

        content = delta.get("content")
        if content:
            first_token_seen = True
            text_parts.append(content)
            if on_token:
                on_token(content)

        for tc in delta.get("tool_calls") or []:
            first_token_seen = True
            idx = int(tc.get("index", 0))
            slot = tool_calls_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if tc.get("id"):
                slot["id"] = str(tc["id"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["arguments"] += str(fn["arguments"])

    return "".join(text_parts), tool_calls_acc, first_token_seen
