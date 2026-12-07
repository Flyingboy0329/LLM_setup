from __future__ import annotations

from datetime import datetime, timedelta
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

import requests

from core.push_channels import send_push_message
from core.tools import read_webpage_content, unified_web_search

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEDULE_STORE = PROJECT_ROOT / "config" / "scheduled_tasks.json"

TASK_PRESETS: List[Dict[str, Any]] = [
    {
        "label": "每日 AI 新聞",
        "name": "每日 AI 技術與開源新聞摘要",
        "prompt": "搜尋過去 24 小時最重要的 5 則 AI 模型、開源工具或推論引擎新聞，每則用 2 句話總結重點並附上來源連結。",
        "schedule_type": "daily",
        "time_str": "08:30",
        "allow_web": True,
        "allow_mcp": False,
    },
    {
        "label": "天氣和穿衣",
        "name": "台灣今日天氣與穿衣提醒",
        "prompt": "查詢台灣台北今日氣溫、降雨機率與空氣品質，給出簡潔的出門穿衣與攜帶雨具建議。",
        "schedule_type": "daily",
        "time_str": "07:30",
        "allow_web": True,
        "allow_mcp": False,
    },
    {
        "label": "匯率 / 金價",
        "name": "每日美元台幣匯率與金價速報",
        "prompt": "查詢今日最新 USD/TWD 匯率、日圓匯率與國際黃金現貨報價，用條列方式整理重點變化。",
        "schedule_type": "daily",
        "time_str": "09:15",
        "allow_web": True,
        "allow_mcp": False,
    },
    {
        "label": "每週總結提醒",
        "name": "每週 GitHub 趨勢與研發週報",
        "prompt": "搜尋本週 GitHub 最值得關注的 AI / Agent / LLM 推論開源專案，整理成精簡週報與可整合建議。",
        "schedule_type": "weekly",
        "weekday": 0,
        "time_str": "09:00",
        "allow_web": True,
        "allow_mcp": True,
    },
]


def is_nanobot_installed() -> bool:
    return bool(importlib.util.find_spec("nanobot"))


def load_schedule_store(store_path: Path = DEFAULT_SCHEDULE_STORE) -> Dict[str, Any]:
    if store_path.is_file():
        try:
            data = json.loads(store_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("tasks", [])
                data.setdefault("channels", [])
                return data
        except Exception:
            pass
    return {"tasks": [], "channels": []}


def save_schedule_store(data: Dict[str, Any], store_path: Path = DEFAULT_SCHEDULE_STORE) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def new_task_dict(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "id": uuid.uuid4().hex[:10],
        "name": "",
        "prompt": "",
        "schedule_type": "daily",  # daily | weekly | interval | once
        "time_str": "08:30",
        "weekday": 0,  # 0=Mon .. 6=Sun
        "interval_minutes": 60,
        "enabled": True,
        "model_mode": "local_current",  # local_current | custom_openai
        "custom_base_url": "",
        "custom_api_key": "",
        "custom_model": "",
        "allow_web": True,
        "allow_mcp": False,
        "auto_start_model": True,
        "auto_stop_model": False,
        "save_to_chat": True,
        "notify_on_failure": True,
        "channel_ids": [],
        "last_run_at": "",
        "last_status": "",
        "results": [],
    }
    base.update(overrides)
    return base


def _parse_hhmm(time_str: str) -> Tuple[int, int]:
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", time_str or "08:30")
    if not m:
        return 8, 30
    return max(0, min(23, int(m.group(1)))), max(0, min(59, int(m.group(2))))


def _parse_iso(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except Exception:
        return None


def compute_next_run(task: Dict[str, Any], now: Optional[datetime] = None) -> Optional[datetime]:
    if not task.get("enabled", True):
        return None
    now = now or datetime.now()
    stype = str(task.get("schedule_type") or "daily")
    hh, mm = _parse_hhmm(str(task.get("time_str") or "08:30"))

    if stype == "interval":
        mins = max(1, int(task.get("interval_minutes") or 60))
        last_dt = _parse_iso(str(task.get("last_run_at") or ""))
        if last_dt is None:
            return now
        return last_dt + timedelta(minutes=mins)

    if stype == "weekly":
        target_wd = int(task.get("weekday") or 0) % 7
        days_ahead = (target_wd - now.weekday()) % 7
        cand = now.replace(hour=hh, minute=mm, second=0, microsecond=0) + timedelta(days=days_ahead)
        if cand <= now:
            cand += timedelta(days=7)
        return cand

    # daily / once
    cand = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if cand <= now:
        cand += timedelta(days=1)
    return cand


def is_task_due(task: Dict[str, Any], now: Optional[datetime] = None, catchup_hours: int = 12) -> bool:
    if not task.get("enabled", True):
        return False
    now = now or datetime.now()
    last_dt = _parse_iso(str(task.get("last_run_at") or ""))
    stype = str(task.get("schedule_type") or "daily")

    if stype == "interval":
        mins = max(1, int(task.get("interval_minutes") or 60))
        if last_dt is None:
            return True
        return (now - last_dt) >= timedelta(minutes=mins)

    hh, mm = _parse_hhmm(str(task.get("time_str") or "08:30"))
    if stype == "weekly":
        target_wd = int(task.get("weekday") or 0) % 7
        days_since = (now.weekday() - target_wd) % 7
        sched_dt = (now - timedelta(days=days_since)).replace(hour=hh, minute=mm, second=0, microsecond=0)
        if sched_dt > now:
            sched_dt -= timedelta(days=7)
    else:
        sched_dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if sched_dt > now:
            sched_dt -= timedelta(days=1)

    if now < sched_dt:
        return False
    if (now - sched_dt) > timedelta(hours=catchup_hours):
        return False
    if last_dt is not None and last_dt >= sched_dt:
        return False
    return True


def format_schedule_badge(task: Dict[str, Any]) -> str:
    stype = str(task.get("schedule_type") or "daily")
    tstr = str(task.get("time_str") or "08:30")
    if stype == "daily":
        return f"每天 {tstr}"
    if stype == "weekly":
        names = ("週一", "週二", "週三", "週四", "週五", "週六", "週日")
        wd = names[int(task.get("weekday") or 0) % 7]
        return f"每{wd} {tstr}"
    if stype == "interval":
        mins = int(task.get("interval_minutes") or 60)
        return f"每 {mins} 分鐘"
    return f"單次 {tstr}"


def format_next_run_label(task: Dict[str, Any], now: Optional[datetime] = None) -> str:
    if not task.get("enabled", True):
        return "已暫停"
    now = now or datetime.now()
    nxt = compute_next_run(task, now)
    if nxt is None:
        return "已暫停"
    if nxt.date() == now.date():
        return f"今天 {nxt.strftime('%H:%M')}"
    if nxt.date() == (now.date() + timedelta(days=1)):
        return f"明天 {nxt.strftime('%H:%M')}"
    return nxt.strftime("%m/%d %H:%M")


def _quick_web_search(query: str, max_results: int = 5) -> str:
    """Lightweight web search context helper for scheduled tasks."""
    snippets: List[str] = []
    try:
        resp = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        if resp.ok:
            titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', resp.text, flags=re.S)
            bodies = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', resp.text, flags=re.S)
            for idx, raw_t in enumerate(titles[:max_results]):
                t = re.sub(r"<[^>]+>", "", raw_t).strip()
                b = re.sub(r"<[^>]+>", "", bodies[idx]).strip() if idx < len(bodies) else ""
                if t:
                    snippets.append(f"- {t}\n  {b}")
    except Exception:
        pass
    return "\n".join(snippets)


def _github_search_repos(query: str, sort: str = "updated", per_page: int = 3) -> Dict[str, Any]:
    """Search GitHub repositories with compact fields to avoid context bloat."""
    q = str(query or "").strip()
    if not q:
        return {"error": "query 不可空白", "items": []}
    limit = max(1, min(int(per_page or 3), 5))
    allowed_sort = sort if sort in ("stars", "forks", "updated", "help-wanted-issues") else "updated"
    try:
        resp = requests.get(
            "https://api.github.com/search/repositories",
            params={"q": q, "sort": allowed_sort, "order": "desc", "per_page": limit},
            headers={"Accept": "application/vnd.github+json", "User-Agent": "LLM_setup/1.0"},
            timeout=12,
        )
        if not resp.ok:
            return {"error": f"GitHub API HTTP {resp.status_code}: {resp.text[:200]}", "items": []}
        data = resp.json()
        items = []
        for repo in (data.get("items") or [])[:limit]:
            lic = repo.get("license") or {}
            items.append(
                {
                    "full_name": repo.get("full_name"),
                    "html_url": repo.get("html_url"),
                    "description": (repo.get("description") or "")[:240],
                    "stargazers_count": repo.get("stargazers_count"),
                    "language": repo.get("language"),
                    "license": lic.get("spdx_id") or lic.get("name"),
                    "created_at": repo.get("created_at"),
                    "updated_at": repo.get("updated_at"),
                    "pushed_at": repo.get("pushed_at"),
                }
            )
        return {"total_count": data.get("total_count", len(items)), "items": items}
    except Exception as exc:
        return {"error": str(exc), "items": []}


def _parse_mcp_json_or_sse(resp: requests.Response) -> Optional[Dict[str, Any]]:
    text = (resp.text or "").strip()
    if not text:
        return None
    try:
        return resp.json()
    except Exception:
        for line in text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    try:
                        return json.loads(payload)
                    except Exception:
                        continue
    return None


def _fetch_mcp_tools(mcp_url: str = "http://127.0.0.1:8765/mcp") -> List[Dict[str, Any]]:
    try:
        resp = requests.post(
            mcp_url,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            headers={"Accept": "application/json, text/event-stream", "Content-Type": "application/json"},
            timeout=4,
        )
        if not resp.ok:
            return []
        data = _parse_mcp_json_or_sse(resp) or {}
        tools = ((data.get("result") or {}).get("tools")) or []
        return tools if isinstance(tools, list) else []
    except Exception:
        return []


def _call_mcp_tool(name: str, arguments: Dict[str, Any], mcp_url: str = "http://127.0.0.1:8765/mcp") -> str:
    try:
        resp = requests.post(
            mcp_url,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
            headers={"Accept": "application/json, text/event-stream", "Content-Type": "application/json"},
            timeout=25,
        )
        if not resp.ok:
            return json.dumps({"error": f"MCP HTTP {resp.status_code}"}, ensure_ascii=False)
        data = _parse_mcp_json_or_sse(resp)
        if data is None:
            return resp.text[:4000]
        return json.dumps(data.get("result", data), ensure_ascii=False)[:12000]
    except Exception as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


def _build_scheduled_tools(allow_web: bool, allow_mcp: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Callable[[Dict[str, Any]], str]]]:
    """Build OpenAI function-calling tool schemas and local executors."""
    schemas: List[Dict[str, Any]] = []
    executors: Dict[str, Callable[[Dict[str, Any]], str]] = {}

    if allow_web:
        schemas.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "搜尋公開網頁、技術文章、開源專案與近期新聞，回傳標題、網址與摘要。",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "搜尋關鍵字（建議精簡英文或技術名詞）"},
                                "max_results": {"type": "integer", "description": "最多回傳筆數（1-8，預設 5）"},
                            },
                            "required": ["query"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "github_search_repos",
                        "description": "搜尋 GitHub 公開 Repository，回傳精簡的專案名稱、URL、Stars、授權與更新日期。",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "GitHub 搜尋查詢條件，例如 'text-to-cad language:python'"},
                                "sort": {"type": "string", "enum": ["updated", "stars", "forks"], "description": "排序方式，預設 updated"},
                                "per_page": {"type": "integer", "description": "每頁筆數（1-5，預設 3）"},
                            },
                            "required": ["query"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "read_webpage",
                        "description": "讀取公開 HTTP/HTTPS 網頁或 GitHub repository 頁面的純文字內容。",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string", "description": "要讀取的完整 http/https 網址"},
                                "max_chars": {"type": "integer", "description": "最大回傳字數（預設 10000）"},
                            },
                            "required": ["url"],
                        },
                    },
                },
            ]
        )
        executors["web_search"] = lambda args: json.dumps(
            unified_web_search(str(args.get("query") or ""), max_results=int(args.get("max_results") or 5)),
            ensure_ascii=False,
        )[:12000]
        executors["github_search_repos"] = lambda args: json.dumps(
            _github_search_repos(
                str(args.get("query") or ""),
                sort=str(args.get("sort") or "updated"),
                per_page=int(args.get("per_page") or 3),
            ),
            ensure_ascii=False,
        )[:12000]
        executors["read_webpage"] = lambda args: json.dumps(
            read_webpage_content(str(args.get("url") or ""), max_chars=int(args.get("max_chars") or 10000)),
            ensure_ascii=False,
        )[:12000]

    if allow_mcp:
        for tool in _fetch_mcp_tools():
            t_name = str(tool.get("name") or "").strip()
            if not t_name or t_name in executors:
                continue
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": t_name,
                        "description": str(tool.get("description") or f"MCP 工具 {t_name}"),
                        "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
                    },
                }
            )
            executors[t_name] = (lambda name_captured: lambda args: _call_mcp_tool(name_captured, args))(t_name)

    return schemas, executors


def _extract_past_github_urls(task: Dict[str, Any], limit: int = 50) -> List[str]:
    """Extract normalized https://github.com/owner/repo URLs from past successful runs."""
    results = task.get("results") or []
    seen = set()
    urls: List[str] = []
    for item in reversed(results):
        if not isinstance(item, dict) or not item.get("ok"):
            continue
        text = str(item.get("output") or "")
        for match in re.findall(r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", text):
            owner, repo = match[0], match[1].rstrip(".,;:!?)\"'`]")
            if repo.endswith(".git"):
                repo = repo[:-4]
            if not owner or not repo or owner.lower() in ("topics", "trending", "explore", "search", "features", "orgs"):
                continue
            norm = f"https://github.com/{owner}/{repo}"
            key = norm.lower()
            if key not in seen:
                seen.add(key)
                urls.append(norm)
                if len(urls) >= limit:
                    return urls
    return urls


def execute_task_with_nanobot_or_local(
    task: Dict[str, Any],
    *,
    local_api_base: str,
    local_model_name: str = "local-model",
) -> Tuple[bool, str]:
    """Run a scheduled task using nanobot (when configured) or an OpenAI-compatible tool-calling loop."""
    prompt = str(task.get("prompt") or "").strip()
    if not prompt:
        return False, "任務提示詞為空"

    if task.get("model_mode") == "custom_openai" and str(task.get("custom_base_url") or "").strip():
        base_url = str(task.get("custom_base_url") or "").strip().rstrip("/")
        api_key = str(task.get("custom_api_key") or "").strip() or "sk-local"
        model_id = str(task.get("custom_model") or "").strip() or "gpt-4o-mini"
    else:
        base_url = local_api_base.rstrip("/")
        api_key = "sk-local"
        model_id = local_model_name or "local-model"

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    allow_web = bool(task.get("allow_web", True))
    allow_mcp = bool(task.get("allow_mcp", False))

    # Try nanobot agent CLI in isolated single-shot mode when explicitly enabled
    if is_nanobot_installed() and task.get("use_nanobot_cli", False):
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "nanobot", "agent", "-m", f"現在時間：{now_str}\n\n{prompt}"],
                capture_output=True,
                text=True,
                timeout=180,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return True, proc.stdout.strip()
        except Exception:
            pass

    if not base_url.endswith("/v1"):
        chat_url = f"{base_url}/v1/chat/completions"
    else:
        chat_url = f"{base_url}/chat/completions"

    tool_schemas, tool_executors = _build_scheduled_tools(allow_web=allow_web, allow_mcp=allow_mcp)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    system_prompt = (
        "你是排程研究助理，請用繁體中文直接產出結構化、精準可讀的最終報告，不要反問或等待確認。\n"
        f"現在系統本機時間：{now_str}。\n"
        + (
            "你已獲得外部查詢工具，請主動呼叫工具取得可核對的事實與連結，再整理最終報告。"
            if tool_schemas
            else "本次任務未啟用外部工具，請僅依現有指示作答並誠實標註限制。"
        )
    )
    past_urls = _extract_past_github_urls(task)
    history_block = (
        "【歷史已報導 GitHub 專案（本次請直接排除，勿重複推薦）】\n"
        + "\n".join(f"- {u}" for u in past_urls)
        if past_urls
        else "【歷史已報導 GitHub 專案】目前尚無歷史已報導紀錄。"
    )
    user_content = f"{history_block}\n\n【任務指令】\n{prompt}"

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    max_rounds = 8 if tool_schemas else 1
    try:
        for round_idx in range(max_rounds):
            payload: Dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": 0.3,
            }
            is_last_round = round_idx == max_rounds - 1
            if is_last_round and tool_schemas:
                messages.append(
                    {
                        "role": "user",
                        "content": "工具查詢輪次已達上限，請勿再呼叫或輸出任何工具標籤，立即根據目前已取得的搜尋結果直接輸出最終繁體中文報告。",
                    }
                )
            if tool_schemas and not is_last_round:
                payload["tools"] = tool_schemas
                payload["tool_choice"] = "auto"

            resp = requests.post(chat_url, headers=headers, json=payload, timeout=180)
            # If the backend rejects tool schemas (e.g. HTTP 400/422), retry once without tools
            if not resp.ok and "tools" in payload and resp.status_code in (400, 422):
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
                resp = requests.post(chat_url, headers=headers, json=payload, timeout=180)
                tool_schemas = []

            if not resp.ok:
                return False, f"模型推論失敗 HTTP {resp.status_code}: {resp.text[:240]}"
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return False, f"模型未回傳有效內容: {str(data)[:200]}"

            msg = choices[0].get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if tool_calls and tool_executors and not is_last_round:
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )
                for tc in tool_calls:
                    fn_info = tc.get("function") or {}
                    fn_name = str(fn_info.get("name") or "")
                    raw_args = fn_info.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        parsed_args = {}
                    executor = tool_executors.get(fn_name)
                    if executor:
                        try:
                            tool_output = executor(parsed_args)
                        except Exception as exc:
                            tool_output = json.dumps({"error": f"工具執行失敗: {exc}"}, ensure_ascii=False)
                    else:
                        tool_output = json.dumps({"error": f"未知工具: {fn_name}"}, ensure_ascii=False)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or fn_name,
                            "content": tool_output,
                        }
                    )
                continue

            content = str(msg.get("content") or "").strip()
            if not content:
                return False, "模型回傳空白內容"
            return True, content

        return False, "模型超過最大工具呼叫輪次仍未產出最終報告"
    except Exception as exc:
        return False, f"無法連線模型端點 ({chat_url}): {exc}"


def dispatch_task_notifications(
    task: Dict[str, Any],
    channels: List[Dict[str, Any]],
    *,
    ok: bool,
    output: str,
) -> List[str]:
    if not ok and not task.get("notify_on_failure", True):
        return []
    selected_ids = set(task.get("channel_ids") or [])
    if not selected_ids:
        return []
    title = f"{'✅' if ok else '❌'} {task.get('name') or '定時任務'}"
    logs: List[str] = []
    for ch in channels:
        if ch.get("id") not in selected_ids:
            continue
        sent_ok, msg = send_push_message(ch, title, output)
        logs.append(f"[{ch.get('name', ch.get('type'))}] {'成功' if sent_ok else '失敗'}: {msg}")
    return logs
