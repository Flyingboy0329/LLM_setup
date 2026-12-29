"""
Bridge to E:\\Local DataBase (local-asset-db HTTP Daemon at 127.0.0.1:8775).
Provides pre-run memory context lookup, semantic search, and note write-back
for nanobot scheduled tasks without altering mcp_server.py's 10-tool contract.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import requests

LOCAL_DB_ROOT = Path(r"E:\Local DataBase")
LOCAL_DB_URL = os.environ.get("LOCAL_ASSET_DB_URL", "http://127.0.0.1:8775").rstrip("/")
LOCAL_DB_PYTHON = LOCAL_DB_ROOT / ".venv" / "Scripts" / "python.exe"
HABITS_FILE = LOCAL_DB_ROOT / "jarvis_persona" / "habits.md"

_START_FAIL_COOLDOWN_S = 60.0
_last_start_fail_ts: float = 0.0
_start_lock = threading.Lock()


def reset_local_db_cooldown() -> None:
    """Clear any recorded daemon start-failure cooldown (primarily for manual retry/tests)."""
    global _last_start_fail_ts
    with _start_lock:
        _last_start_fail_ts = 0.0


def is_local_db_available(timeout: float = 0.6) -> bool:
    """Check whether the local-asset-db HTTP daemon is alive on 127.0.0.1:8775."""
    try:
        resp = requests.get(f"{LOCAL_DB_URL}/health", timeout=timeout)
        if resp.status_code != 200:
            return False
        return resp.json().get("service") == "local-asset-db"
    except Exception:
        return False


def ensure_local_db_daemon(auto_start: bool = True) -> bool:
    """Ensure the E:\\Local DataBase HTTP daemon is running, waking it if needed."""
    global _last_start_fail_ts
    if is_local_db_available():
        _last_start_fail_ts = 0.0
        return True
    if not auto_start or not LOCAL_DB_PYTHON.is_file():
        return False

    with _start_lock:
        if is_local_db_available():
            _last_start_fail_ts = 0.0
            return True
        now_m = time.monotonic()
        if _last_start_fail_ts > 0.0 and (now_m - _last_start_fail_ts) < _START_FAIL_COOLDOWN_S:
            return False

        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            subprocess.Popen(
                [str(LOCAL_DB_PYTHON), "-m", "localdb.cli", "serve", "--host", "127.0.0.1", "--port", "8775"],
                cwd=str(LOCAL_DB_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
                close_fds=True,
            )
        except OSError:
            _last_start_fail_ts = time.monotonic()
            return False

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if is_local_db_available(timeout=0.35):
                _last_start_fail_ts = 0.0
                return True
            time.sleep(0.2)
        _last_start_fail_ts = time.monotonic()
        return False


def search_local_db(
    query: str,
    *,
    limit: int = 5,
    project: str = "",
    asset_type: str = "",
    auto_start: bool = True,
) -> List[Dict[str, Any]]:
    """Semantic search over E:\\Local DataBase notes, docs, CAD, and images."""
    q = str(query or "").strip()
    if not q or not ensure_local_db_daemon(auto_start=auto_start):
        return []
    payload: Dict[str, Any] = {"query": q, "limit": max(1, min(int(limit), 20))}
    if project.strip():
        payload["project"] = project.strip()
    if asset_type.strip():
        payload["asset_type"] = asset_type.strip()
    try:
        resp = requests.post(f"{LOCAL_DB_URL}/search", json=payload, timeout=15.0)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        return results if isinstance(results, list) else []
    except Exception:
        return []


def add_local_db_note(
    title: str,
    content: str,
    *,
    project: str = "nanobot-schedule",
    tags: Optional[List[str]] = None,
    auto_start: bool = True,
) -> Dict[str, Any]:
    """Persist a summary note or finding back into E:\\Local DataBase."""
    if not ensure_local_db_daemon(auto_start=auto_start):
        return {"ok": False, "error": "E:\\Local DataBase daemon unavailable"}
    payload = {
        "title": str(title or "Scheduled Note").strip()[:160],
        "content": str(content or "").strip()[:12000],
        "project": str(project or "nanobot-schedule").strip(),
        "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
    }
    try:
        resp = requests.post(f"{LOCAL_DB_URL}/notes", json=payload, timeout=20.0)
        resp.raise_for_status()
        data = resp.json()
        return {"ok": True, "note": data}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def get_local_db_stats(*, auto_start: bool = False) -> Dict[str, Any]:
    """Fetch live asset statistics from E:\\Local DataBase."""
    if not ensure_local_db_daemon(auto_start=auto_start):
        return {}
    try:
        resp = requests.get(f"{LOCAL_DB_URL}/stats", timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


def build_preround_memory_context(
    task_name: str,
    prompt: str,
    *,
    limit: int = 4,
    auto_start: bool = True,
) -> str:
    """
    Build a concise pre-run memory block from E:\\Local DataBase (habits.md + semantic search)
    to inject into scheduled nanobot tasks before round 1.
    """
    sections: List[str] = []
    if HABITS_FILE.is_file():
        try:
            habits_txt = HABITS_FILE.read_text(encoding="utf-8", errors="ignore").strip()
            if habits_txt:
                sections.append(f"[使用者偏好 / habits.md]\n{habits_txt[:600]}")
        except OSError:
            pass

    query_text = f"{task_name} {prompt}".strip()[:240]
    hits = search_local_db(query_text, limit=limit, auto_start=auto_start)
    if hits:
        lines: List[str] = []
        for item in hits:
            title = str(item.get("title") or item.get("file_name") or item.get("source_path") or "未命名")
            proj = str(item.get("project") or "default")
            snippet = str(item.get("summary") or item.get("content") or item.get("text") or "").strip().replace("\n", " ")
            if len(snippet) > 180:
                snippet = snippet[:180] + "..."
            lines.append(f"- [{proj}] {title}: {snippet}")
        sections.append("[語意檢索相關記憶]\n" + "\n".join(lines))

    if not sections:
        return ""
    return "【E 槽 Local DataBase 長期記憶（行動前自動載入）】\n" + "\n\n".join(sections)
