"""Mini-ICM workspace manager and E:\\Local DataBase dual-memory gateway."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from core.jarvis_guard import GuardResult, JarvisGuard

WORKSPACE_SUBDIRS = (
    "01_Memory",
    "02_Projects",
    "03_Captures",
    "04_Outputs",
)

DEFAULT_CONTEXT_MD = """# Jarvis Workspace 總導航地圖 (Mini-ICM)

> **核心守則**：任何記憶、筆記、專案研究或輸出，請優先歸檔至對應編號資料夾，並保持本索引精簡清晰。

## 目錄結構
- `01_Memory/`：長期記憶、個人偏好、對話摘要與踩坑紀錄
- `02_Projects/`：各獨立專案資料夾（每個子專案建議內建專屬 `CONTEXT.md`）
- `03_Captures/`：DJI Pocket 4 實拍圖、臨時截圖與視覺比對來源
- `04_Outputs/`：Jarvis 產出的分析報告、整理清單與草稿

## 近期異動索引
"""


class LocalDBClient:
    """HTTP client for E:\\Local DataBase single-daemon gateway (default 127.0.0.1:8765)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout_sec: float = 4.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def is_alive(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=min(self.timeout_sec, 1.5))
            if resp.status_code != 200:
                return False
            data = resp.json()
            return isinstance(data, dict) and data.get("status") == "ok"
        except Exception:
            return False

    def search_text(self, query: str, *, project: Optional[str] = None, limit: int = 8) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"query": query, "limit": int(limit)}
        if project:
            payload["project"] = project
        try:
            resp = requests.post(f"{self.base_url}/search", json=payload, timeout=self.timeout_sec)
            resp.raise_for_status()
            return {"ok": True, "source": "localdb", **resp.json()}
        except Exception as exc:
            return {"ok": False, "source": "localdb", "results": [], "error": str(exc)}

    def search_visual(
        self,
        *,
        query: str = "",
        image_path: Optional[str] = None,
        project: Optional[str] = None,
        limit: int = 6,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"query": query, "limit": int(limit)}
        if image_path:
            payload["image_path"] = image_path
        if project:
            payload["project"] = project
        try:
            resp = requests.post(f"{self.base_url}/search-visual", json=payload, timeout=max(self.timeout_sec, 8.0))
            resp.raise_for_status()
            return {"ok": True, "source": "localdb_clip", **resp.json()}
        except Exception as exc:
            return {"ok": False, "source": "localdb_clip", "results": [], "error": str(exc)}

    def add_note(self, title: str, content: str, *, project: str = "jarvis", tags: Optional[List[str]] = None) -> Dict[str, Any]:
        payload = {
            "title": title,
            "content": content,
            "project": project,
            "tags": tags or ["jarvis"],
        }
        try:
            resp = requests.post(f"{self.base_url}/notes", json=payload, timeout=max(self.timeout_sec, 8.0))
            resp.raise_for_status()
            return {"ok": True, "data": resp.json()}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def ingest_path(self, path: str | Path, *, project: str = "jarvis", tags: Optional[List[str]] = None) -> Dict[str, Any]:
        payload = {
            "path": str(path),
            "project": project,
            "tags": tags or ["jarvis"],
            "recursive": False,
        }
        try:
            resp = requests.post(f"{self.base_url}/ingest", json=payload, timeout=max(self.timeout_sec, 12.0))
            resp.raise_for_status()
            return {"ok": True, "data": resp.json()}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


class JarvisMemoryManager:
    """Coordinates Mini-ICM workspace files and Local DataBase semantic/CLIP queries."""

    def __init__(
        self,
        *,
        workspace_root: str | Path,
        guard: JarvisGuard,
        local_db_url: str = "http://127.0.0.1:8765",
        auto_update_context: bool = True,
    ) -> None:
        self.workspace_root = Path(workspace_root)
        self.guard = guard
        self.local_db = LocalDBClient(local_db_url)
        self.auto_update_context = bool(auto_update_context)

    def ensure_workspace(self) -> Dict[str, Any]:
        """Initialize E:\\Jarvis_Workspace skeleton if inside allowed roots."""
        try:
            root = self.guard.validate_path(self.workspace_root)
        except PermissionError as exc:
            return {"ok": False, "error": str(exc)}

        root.mkdir(parents=True, exist_ok=True)
        for sub in WORKSPACE_SUBDIRS:
            (root / sub).mkdir(parents=True, exist_ok=True)

        context_file = root / "CONTEXT.md"
        if not context_file.exists():
            context_file.write_text(DEFAULT_CONTEXT_MD, encoding="utf-8")

        return {
            "ok": True,
            "root": str(root),
            "context_file": str(context_file),
            "subdirs": list(WORKSPACE_SUBDIRS),
        }

    def read_context_map(self, max_chars: int = 3500) -> str:
        """Read CONTEXT.md concisely for LLM navigation."""
        ctx_path = self.workspace_root / "CONTEXT.md"
        if not ctx_path.exists():
            return "（尚未建立 CONTEXT.md 導航地圖）"
        res = self.guard.read_text(ctx_path)
        if not res.ok or res.content is None:
            return f"（無法讀取 CONTEXT.md：{res.message}）"
        return res.content[:max_chars]

    def write_note(
        self,
        relative_path: str,
        content: str,
        *,
        title: str = "",
        project: str = "jarvis",
        sync_local_db: bool = True,
    ) -> Dict[str, Any]:
        """Write a note inside Jarvis_Workspace via Guard, update CONTEXT.md, and sync LocalDB."""
        rel = Path(relative_path)
        if rel.is_absolute():
            return {"ok": False, "status": "blocked", "message": "請提供相對於 Jarvis_Workspace 的路徑。"}
        target = self.workspace_root / rel
        res: GuardResult = self.guard.write_text(
            target,
            content,
            summary=f"寫入工作區筆記：{rel.as_posix()}",
        )
        if not res.ok:
            return {"ok": False, "status": res.status, "message": res.message, "path": res.path}

        if self.auto_update_context:
            self._append_context_index(rel.as_posix(), title or rel.stem)

        db_sync = None
        if sync_local_db and self.local_db.is_alive():
            db_sync = self.local_db.ingest_path(target, project=project, tags=["jarvis", rel.parts[0] if rel.parts else "note"])

        return {"ok": True, "status": "ok", "path": res.path, "message": res.message, "local_db_sync": db_sync}

    def _append_context_index(self, rel_posix: str, label: str) -> None:
        ctx_path = self.workspace_root / "CONTEXT.md"
        if not ctx_path.exists():
            ctx_path.parent.mkdir(parents=True, exist_ok=True)
            ctx_path.write_text(DEFAULT_CONTEXT_MD, encoding="utf-8")
        try:
            existing = ctx_path.read_text(encoding="utf-8")
        except OSError:
            return
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"- [{stamp}] `{rel_posix}` — {label}"
        if rel_posix in existing:
            return
        updated = existing.rstrip() + "\n" + entry + "\n"
        ctx_path.write_text(updated, encoding="utf-8")

    def search_memory(self, query: str, *, project: Optional[str] = None, limit: int = 6) -> Dict[str, Any]:
        """Search E:\\Local DataBase when online, with local workspace Markdown fallback."""
        if self.local_db.is_alive():
            db_res = self.local_db.search_text(query, project=project, limit=limit)
            if db_res.get("ok"):
                return db_res

        # Fallback: lightweight keyword scan inside Jarvis_Workspace
        matches: List[Dict[str, Any]] = []
        terms = [t.lower() for t in query.split() if t.strip()]
        if self.workspace_root.exists() and terms:
            for md in self.workspace_root.rglob("*.md"):
                try:
                    text = md.read_text(encoding="utf-8")
                except OSError:
                    continue
                low = text.lower()
                score = sum(1 for t in terms if t in low)
                if score > 0:
                    matches.append({
                        "file_path": str(md),
                        "file_name": md.name,
                        "score": score,
                        "snippet": text[:280].replace("\n", " "),
                    })
            matches.sort(key=lambda x: x["score"], reverse=True)
        return {"ok": True, "source": "workspace_fallback", "results": matches[:limit]}
