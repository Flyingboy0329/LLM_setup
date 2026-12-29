"""Persistent MCP Client manager bridging external stdio/HTTP MCP servers into Jarvis."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

from core.jarvis_guard import JarvisGuard, OperationType

_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"'`,;<>|*?]+")
_SAFE_IDENT_RE = re.compile(r"[^a-zA-Z0-9_-]+")

MCP_PRESETS: Dict[str, Dict[str, Any]] = {
    "filesystem_de": {
        "enabled": True,
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "D:\\", "E:\\"],
        "env": {},
        "description": "D/E 槽標準檔案系統讀寫與搜尋 (Node npx)",
    },
    "fetch": {
        "enabled": True,
        "command": "uvx",
        "args": ["mcp-server-fetch"],
        "env": {},
        "description": "網頁全文抓取轉 Markdown (uvx)",
    },
    "playwright": {
        "enabled": True,
        "command": "npx",
        "args": ["-y", "@playwright/mcp@latest"],
        "env": {},
        "description": "Playwright 無頭/有頭瀏覽器自動化 (npx)",
    },
    "localdb_http": {
        "enabled": True,
        "url": "http://127.0.0.1:8765/mcp",
        "transport": "streamable_http",
        "description": "連線本機 Local DataBase MCP Server (:8765)",
    },
}


def _safe_ident(raw: str) -> str:
    cleaned = _SAFE_IDENT_RE.sub("_", (raw or "").strip()).strip("_")
    return cleaned or "tool"


def _classify_mcp_op(tool_name: str) -> OperationType:
    low = (tool_name or "").lower()
    if any(k in low for k in ("delete", "remove", "unlink", "rmdir", "trash", "drop")):
        return OperationType.DELETE
    if any(k in low for k in ("write", "edit", "replace", "patch", "update", "move", "rename", "exec", "run", "shell", "cmd", "eval", "click", "type", "navigate")):
        return OperationType.MODIFY
    if any(k in low for k in ("create", "mkdir", "append", "save", "post", "add")):
        return OperationType.CREATE
    return OperationType.READ


def _extract_paths_from_args(obj: Any) -> List[str]:
    found: List[str] = []
    if isinstance(obj, str):
        for m in _WIN_PATH_RE.findall(obj):
            found.append(m)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and k.lower() in ("path", "file", "file_path", "filepath", "dir", "directory", "target", "source", "dest", "destination"):
                if re.match(r"^[A-Za-z]:[\\/]", v.strip()):
                    found.append(v.strip())
                    continue
            found.extend(_extract_paths_from_args(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.extend(_extract_paths_from_args(item))
    return list(dict.fromkeys(found))


@dataclass
class _ConnectedServer:
    server_id: str
    config: Dict[str, Any]
    stack: AsyncExitStack
    session: Any
    tools: List[Dict[str, Any]] = field(default_factory=list)


class JarvisMCPManager:
    """Thread-safe MCP Client hub running an asyncio loop in a background daemon thread."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._servers: Dict[str, _ConnectedServer] = {}
        self._errors: Dict[str, str] = {}
        self._tool_map: Dict[str, Tuple[str, str]] = {}  # namespaced -> (server_id, orig_tool_name)
        self._last_cfg: Dict[str, Any] = {}

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                return self._loop
            ready = threading.Event()
            loop_box: List[asyncio.AbstractEventLoop] = []

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop_box.append(loop)
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    loop.close()

            self._thread = threading.Thread(target=_runner, daemon=True, name="JarvisMCPLoop")
            self._thread.start()
            ready.wait(timeout=5.0)
            self._loop = loop_box[0]
            return self._loop

    def _run_coro(self, coro: Any, timeout: float = 45.0) -> Any:
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result(timeout=timeout)

    def sync_servers(self, mcp_cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Connect enabled MCP servers, disconnect disabled ones, and refresh tool schemas."""
        cfg = dict(mcp_cfg or {})
        self._last_cfg = cfg
        if not cfg.get("enabled", True):
            self.disconnect_all()
            return {"ok": True, "connected": 0, "tool_count": 0, "errors": {}}

        servers_cfg = cfg.get("servers") or {}
        if not isinstance(servers_cfg, dict):
            return {"ok": False, "connected": 0, "tool_count": 0, "errors": {"config": "servers 必須為字典"}}

        return self._run_coro(self._async_sync_servers(servers_cfg), timeout=60.0)

    async def _async_sync_servers(self, servers_cfg: Dict[str, Any]) -> Dict[str, Any]:
        # Disconnect removed or disabled servers
        wanted_ids = {
            sid for sid, scfg in servers_cfg.items()
            if isinstance(scfg, dict) and scfg.get("enabled", True)
        }
        for old_id in list(self._servers.keys()):
            if old_id not in wanted_ids:
                await self._async_disconnect_one(old_id)
        for err_id in list(self._errors.keys()):
            if err_id not in wanted_ids:
                self._errors.pop(err_id, None)

        # Connect or refresh wanted servers
        for sid in sorted(wanted_ids):
            scfg = dict(servers_cfg[sid])
            existing = self._servers.get(sid)
            if existing is not None and existing.config == scfg:
                continue
            if existing is not None:
                await self._async_disconnect_one(sid)
            try:
                conn = await self._async_connect_one(sid, scfg)
                self._servers[sid] = conn
                self._errors.pop(sid, None)
            except Exception as exc:
                self._errors[sid] = str(exc)

        self._rebuild_tool_map()
        return {
            "ok": len(self._errors) == 0,
            "connected": len(self._servers),
            "tool_count": len(self._tool_map),
            "errors": dict(self._errors),
        }

    async def _async_connect_one(self, server_id: str, scfg: Dict[str, Any]) -> _ConnectedServer:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.sse import sse_client
        from mcp.client.stdio import stdio_client
        from mcp.client.streamable_http import streamable_http_client

        stack = AsyncExitStack()
        try:
            url = str(scfg.get("url") or "").strip()
            if url:
                transport = str(scfg.get("transport") or "streamable_http").lower()
                if transport == "sse":
                    read, write = await stack.enter_async_context(sse_client(url))
                else:
                    read, write, _get_sid = await stack.enter_async_context(streamable_http_client(url))
            else:
                command = str(scfg.get("command") or "").strip()
                if not command:
                    raise ValueError("未設定 command 或 url")
                args = [str(a) for a in (scfg.get("args") or [])]
                env = dict(os.environ)
                for k, v in (scfg.get("env") or {}).items():
                    env[str(k)] = str(v)
                params = StdioServerParameters(command=command, args=args, env=env)
                read, write = await stack.enter_async_context(stdio_client(params))

            session = await stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(session.initialize(), timeout=20.0)
            tools_resp = await asyncio.wait_for(session.list_tools(), timeout=15.0)
            tools_list: List[Dict[str, Any]] = []
            for t in getattr(tools_resp, "tools", []) or []:
                tools_list.append({
                    "name": str(getattr(t, "name", "")),
                    "description": str(getattr(t, "description", "") or ""),
                    "inputSchema": getattr(t, "inputSchema", None) or {"type": "object", "properties": {}},
                })
            return _ConnectedServer(server_id=server_id, config=scfg, stack=stack, session=session, tools=tools_list)
        except Exception:
            await stack.aclose()
            raise

    async def _async_disconnect_one(self, server_id: str) -> None:
        conn = self._servers.pop(server_id, None)
        if conn is not None:
            try:
                await conn.stack.aclose()
            except Exception:
                pass

    def _rebuild_tool_map(self) -> None:
        new_map: Dict[str, Tuple[str, str]] = {}
        for sid, conn in self._servers.items():
            safe_sid = _safe_ident(sid)[:20]
            for t in conn.tools:
                orig = t["name"]
                base = f"mcp__{safe_sid}__{_safe_ident(orig)}"[:60]
                candidate = base
                n = 2
                while candidate in new_map:
                    candidate = f"{base[:55]}_{n}"
                    n += 1
                new_map[candidate] = (sid, orig)
        self._tool_map = new_map

    def get_openai_tool_schemas(self) -> List[Dict[str, Any]]:
        schemas: List[Dict[str, Any]] = []
        with self._lock:
            for ns_name, (sid, orig) in self._tool_map.items():
                conn = self._servers.get(sid)
                if conn is None:
                    continue
                t_info = next((t for t in conn.tools if t["name"] == orig), None)
                if t_info is None:
                    continue
                params = dict(t_info.get("inputSchema") or {"type": "object", "properties": {}})
                params.setdefault("type", "object")
                params.setdefault("properties", {})
                schemas.append({
                    "type": "function",
                    "function": {
                        "name": ns_name,
                        "description": f"[MCP:{sid}] {t_info.get('description') or orig}",
                        "parameters": params,
                    },
                })
        return schemas

    def call_tool(
        self,
        namespaced_name: str,
        arguments: Dict[str, Any],
        *,
        guard: Optional[JarvisGuard] = None,
        timeout: float = 45.0,
    ) -> str:
        mapping = self._tool_map.get(namespaced_name)
        if not mapping:
            return json.dumps({"ok": False, "error": f"找不到已掛載的 MCP 工具：{namespaced_name}"}, ensure_ascii=False)

        sid, orig_name = mapping
        conn = self._servers.get(sid)
        if conn is None:
            return json.dumps({"ok": False, "error": f"MCP Server [{sid}] 尚未連線。"}, ensure_ascii=False)

        if guard is not None:
            op = _classify_mcp_op(orig_name)
            paths = _extract_paths_from_args(arguments)
            denied = guard.authorize_external_action(
                op=op,
                target_label=f"MCP:{sid}/{orig_name}",
                summary=f"呼叫外部 MCP 工具 {sid}.{orig_name} ({json.dumps(arguments, ensure_ascii=False)[:140]})",
                paths=paths,
            )
            if denied is not None:
                return json.dumps(
                    {"ok": False, "status": denied.status, "error": denied.message},
                    ensure_ascii=False,
                )

        try:
            res = self._run_coro(
                asyncio.wait_for(conn.session.call_tool(orig_name, arguments or {}), timeout=timeout),
                timeout=timeout + 5.0,
            )
            blocks: List[str] = []
            for item in getattr(res, "content", []) or []:
                txt = getattr(item, "text", None)
                if txt is not None:
                    blocks.append(str(txt))
                else:
                    blocks.append(str(item))
            is_err = bool(getattr(res, "isError", False))
            return json.dumps(
                {
                    "ok": not is_err,
                    "server": sid,
                    "tool": orig_name,
                    "output": "\n".join(blocks) if blocks else "(無文字輸出)",
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "server": sid, "tool": orig_name, "error": str(exc)}, ensure_ascii=False)

    def get_status_snapshot(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        servers_cfg = (self._last_cfg.get("servers") or {}) if isinstance(self._last_cfg, dict) else {}
        all_ids = sorted(set(servers_cfg.keys()) | set(self._servers.keys()) | set(self._errors.keys()))
        for sid in all_ids:
            scfg = servers_cfg.get(sid) or {}
            enabled = bool(scfg.get("enabled", True)) if scfg else (sid in self._servers)
            if sid in self._servers:
                conn = self._servers[sid]
                rows.append({
                    "id": sid,
                    "enabled": enabled,
                    "connected": True,
                    "tool_count": len(conn.tools),
                    "tools": [t["name"] for t in conn.tools],
                    "error": "",
                })
            else:
                rows.append({
                    "id": sid,
                    "enabled": enabled,
                    "connected": False,
                    "tool_count": 0,
                    "tools": [],
                    "error": self._errors.get(sid, "" if enabled else "已停用"),
                })
        return rows

    def disconnect_all(self) -> None:
        if self._loop is None or self._loop.is_closed():
            self._servers.clear()
            self._tool_map.clear()
            return
        try:
            self._run_coro(self._async_disconnect_all(), timeout=15.0)
        except Exception:
            self._servers.clear()
            self._tool_map.clear()

    async def _async_disconnect_all(self) -> None:
        for sid in list(self._servers.keys()):
            await self._async_disconnect_one(sid)
        self._tool_map.clear()

    def shutdown(self) -> None:
        self.disconnect_all()
        with self._lock:
            loop = self._loop
            self._loop = None
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass
