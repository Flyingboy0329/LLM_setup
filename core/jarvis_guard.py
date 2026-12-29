"""Four-tier permission sandbox and D/E drive path guard for Ahpan Jarvis."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
from typing import Callable, Iterable, Optional


class PermissionLevel(str, Enum):
    REVIEW = "review"
    DEFAULT = "default"
    AUTO = "auto"
    TURBO = "turbo"


class OperationType(str, Enum):
    READ = "read"
    CREATE = "create"
    MODIFY = "modify"
    DELETE = "delete"


PERMISSION_LABELS = {
    PermissionLevel.REVIEW.value: "👁️ 請求審閱",
    PermissionLevel.DEFAULT.value: "🔒 預設 (讀放行/寫刪審閱)",
    PermissionLevel.AUTO.value: "🛡️ 自動 (讀寫放行/改刪審閱)",
    PermissionLevel.TURBO.value: "🚀 Turbo (白名單全放行)",
}

# Matrix: True means auto-allowed without prompt, False means user approval required.
_AUTO_ALLOW_MATRIX = {
    PermissionLevel.REVIEW: {
        OperationType.READ: False,
        OperationType.CREATE: False,
        OperationType.MODIFY: False,
        OperationType.DELETE: False,
    },
    PermissionLevel.DEFAULT: {
        OperationType.READ: True,
        OperationType.CREATE: False,
        OperationType.MODIFY: False,
        OperationType.DELETE: False,
    },
    PermissionLevel.AUTO: {
        OperationType.READ: True,
        OperationType.CREATE: True,
        OperationType.MODIFY: False,
        OperationType.DELETE: False,
    },
    PermissionLevel.TURBO: {
        OperationType.READ: True,
        OperationType.CREATE: True,
        OperationType.MODIFY: True,
        OperationType.DELETE: True,
    },
}


@dataclass
class GuardResult:
    ok: bool
    status: str  # "ok" | "blocked" | "denied" | "error"
    path: str
    message: str
    content: Optional[str] = None


ApprovalCallback = Callable[[OperationType, Path, str], bool]


def _normalize_root(raw: str | Path) -> Path:
    return Path(raw).resolve()


def _is_within(target: Path, root: Path) -> bool:
    if os.name == "nt":
        t_norm = os.path.normcase(str(target))
        r_norm = os.path.normcase(str(root))
        if t_norm == r_norm:
            return True
        if not r_norm.endswith(("\\", "/")):
            r_norm += "\\"
        return t_norm.startswith(r_norm)
    return target == root or root in target.parents


def _recycle_bin_windows(path: Path) -> None:
    """Move a file/folder to the Windows Recycle Bin using Shell32."""
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", ctypes.c_uint16),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    FO_DELETE = 0x0003
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    op = SHFILEOPSTRUCTW()
    op.hwnd = None
    op.wFunc = FO_DELETE
    op.pFrom = str(path) + "\0\0"
    op.pTo = None
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if rc != 0 or op.fAnyOperationsAborted:
        raise OSError(f"Shell32 Recycle Bin 刪除失敗 (code={rc})")


def move_to_recycle_bin(path: Path) -> str:
    """Soft-delete via send2trash when installed, or Windows Shell32 fallback."""
    try:
        from send2trash import send2trash  # type: ignore

        send2trash(str(path))
        return "send2trash"
    except ImportError:
        if os.name == "nt":
            _recycle_bin_windows(path)
            return "shell32_recycle_bin"
        raise RuntimeError("非 Windows 環境需安裝 send2trash 才能執行軟刪除。")


class JarvisGuard:
    """Enforces drive/root allowlists, C: hard blocks, 4-tier approvals, and soft delete."""

    def __init__(
        self,
        *,
        permission_level: str = PermissionLevel.DEFAULT.value,
        allowed_roots: Iterable[str | Path] = ("D:\\", "E:\\"),
        blocked_roots: Iterable[str | Path] = ("C:\\",),
        force_recycle_bin: bool = True,
        approval_callback: Optional[ApprovalCallback] = None,
    ) -> None:
        self.set_permission_level(permission_level)
        self.allowed_roots = [_normalize_root(r) for r in allowed_roots]
        self.blocked_roots = [_normalize_root(r) for r in blocked_roots]
        self.force_recycle_bin = bool(force_recycle_bin)
        self.approval_callback = approval_callback

    def set_permission_level(self, level: str) -> None:
        try:
            self.permission_level = PermissionLevel(str(level).lower())
        except ValueError:
            self.permission_level = PermissionLevel.DEFAULT

    def validate_path(self, raw_path: str | Path) -> Path:
        """Resolve path and verify it falls inside allowed_roots and outside blocked_roots."""
        candidate = Path(raw_path).expanduser().resolve()
        for blocked in self.blocked_roots:
            if _is_within(candidate, blocked):
                raise PermissionError(f"硬封鎖區域（禁止存取 {blocked}）：{candidate}")
        for allowed in self.allowed_roots:
            if _is_within(candidate, allowed):
                return candidate
        allowed_str = ", ".join(str(r) for r in self.allowed_roots)
        raise PermissionError(f"路徑不在白名單（僅限 {allowed_str}）：{candidate}")

    def requires_approval(self, op: OperationType) -> bool:
        return not _AUTO_ALLOW_MATRIX[self.permission_level][op]

    def _check_permission(self, op: OperationType, target: Path, summary: str) -> Optional[GuardResult]:
        if not self.requires_approval(op):
            return None
        if self.approval_callback is None:
            return GuardResult(
                ok=False,
                status="denied",
                path=str(target),
                message=f"權限檔位 [{self.permission_level.value}] 需要使用者核准，但目前無審閱處理器。",
            )
        if not self.approval_callback(op, target, summary):
            return GuardResult(
                ok=False,
                status="denied",
                path=str(target),
                message=f"使用者已拒絕 {op.value} 操作：{target}",
            )
        return None

    def authorize_external_action(
        self,
        *,
        op: OperationType,
        target_label: str,
        summary: str,
        paths: Iterable[str] = (),
    ) -> Optional[GuardResult]:
        """Validate any path arguments against D/E allowlist & C:\\ block, then apply 4-tier approval."""
        for raw_p in paths:
            try:
                self.validate_path(raw_p)
            except PermissionError as exc:
                return GuardResult(ok=False, status="blocked", path=str(raw_p), message=str(exc))
        return self._check_permission(op, Path(target_label), summary)

    def read_text(self, raw_path: str | Path, max_bytes: int = 2_000_000) -> GuardResult:
        try:
            target = self.validate_path(raw_path)
        except PermissionError as exc:
            return GuardResult(ok=False, status="blocked", path=str(raw_path), message=str(exc))

        denied = self._check_permission(OperationType.READ, target, f"讀取檔案 {target.name}")
        if denied:
            return denied

        if not target.is_file():
            return GuardResult(ok=False, status="error", path=str(target), message="檔案不存在或不是一般檔案。")
        if target.stat().st_size > max_bytes:
            return GuardResult(ok=False, status="error", path=str(target), message="檔案大小超過讀取上限。")
        try:
            text = target.read_text(encoding="utf-8")
            return GuardResult(ok=True, status="ok", path=str(target), message="讀取成功", content=text)
        except Exception as exc:
            return GuardResult(ok=False, status="error", path=str(target), message=f"讀取失敗：{exc}")

    def write_text(self, raw_path: str | Path, content: str, *, summary: str = "") -> GuardResult:
        try:
            target = self.validate_path(raw_path)
        except PermissionError as exc:
            return GuardResult(ok=False, status="blocked", path=str(raw_path), message=str(exc))

        op = OperationType.MODIFY if target.exists() else OperationType.CREATE
        preview = summary or f"{'修改覆寫' if op == OperationType.MODIFY else '新增檔案'} ({len(content)} 字元)"
        denied = self._check_permission(op, target, preview)
        if denied:
            return denied

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return GuardResult(ok=True, status="ok", path=str(target), message=f"已寫入：{target}")
        except Exception as exc:
            return GuardResult(ok=False, status="error", path=str(target), message=f"寫入失敗：{exc}")

    def delete_path(self, raw_path: str | Path) -> GuardResult:
        try:
            target = self.validate_path(raw_path)
        except PermissionError as exc:
            return GuardResult(ok=False, status="blocked", path=str(raw_path), message=str(exc))

        if not target.exists():
            return GuardResult(ok=False, status="error", path=str(target), message="目標不存在，無法刪除。")

        denied = self._check_permission(OperationType.DELETE, target, "移至資源回收桶（軟刪除）")
        if denied:
            return denied

        try:
            if self.force_recycle_bin:
                backend = move_to_recycle_bin(target)
                return GuardResult(
                    ok=True,
                    status="ok",
                    path=str(target),
                    message=f"已安全移至資源回收桶 ({backend})：{target}",
                )
            if target.is_dir():
                return GuardResult(ok=False, status="error", path=str(target), message="禁止直接永久刪除資料夾。")
            target.unlink()
            return GuardResult(ok=True, status="ok", path=str(target), message=f"已刪除：{target}")
        except Exception as exc:
            return GuardResult(ok=False, status="error", path=str(target), message=f"刪除失敗：{exc}")
