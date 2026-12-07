from __future__ import annotations

import json
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.process_manager import (
    ManagedProcess,
    spawn_managed_process,
    terminate_process_tree,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def poll_ngrok_public_url(timeout_secs: int = 15) -> Optional[str]:
    """輪詢本機 ngrok API (127.0.0.1:4040) 獲取公開穿透網址"""
    api_url = "http://127.0.0.1:4040/api/tunnels"
    deadline = time.time() + max(0.0, float(timeout_secs))

    while True:
        try:
            req = urllib.request.Request(api_url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                tunnels = data.get("tunnels", [])
                for t in tunnels:
                    pub = t.get("public_url", "")
                    if pub.startswith("https://"):
                        return pub
                if tunnels:
                    return tunnels[0].get("public_url", "")
        except Exception:
            pass
        if time.time() >= deadline:
            break
        time.sleep(1.0)
    return None


def send_discord_webhook(
    webhook_url: str,
    model_name: str,
    public_url: str,
    backend: str = "llama.cpp",
    n_slot: int = 1,
    port: int = 8080,
) -> bool:
    """發送 Discord 上線 Embed 卡片通知"""
    if not webhook_url or not webhook_url.startswith("https://discord.com/api/webhooks/"):
        return False

    backend_label = str(backend or "llama.cpp")
    try:
        slot_count = max(1, int(n_slot))
    except (TypeError, ValueError):
        slot_count = 1
    try:
        port_num = int(port)
    except (TypeError, ValueError):
        port_num = 8080

    payload = {
        "embeds": [
            {
                "title": "🤖 Ahpan AI Director Studio 已就緒",
                "color": 3066993,  # 賽博青綠
                "fields": [
                    {
                        "name": "🧠 當前啟動模型",
                        "value": f"`{model_name}` ({backend_label})",
                        "inline": False,
                    },
                    {
                        "name": "🌐 外網穿透通道",
                        "value": f"[點此進入工作站]({public_url})\n`{public_url}`",
                        "inline": False,
                    },
                    {
                        "name": "⚡ 調度架構",
                        "value": (
                            f"後端: `{backend_label}` | "
                            f"本機埠號: `:{port_num}` | "
                            f"並發槽位 (n-slot): `{slot_count}`"
                        ),
                        "inline": False,
                    },
                ],
                "footer": {"text": "Local LLM Autonomous Agent v1.1.0"},
            }
        ]
    }

    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "LLMSetup-Bot/1.0"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status in [200, 204]
    except Exception as e:
        print(f"❌ Discord Webhook 推送失敗: {e}")
        return False


def find_ngrok_executable(preferred: Optional[str] = None) -> Optional[str]:
    """Locate ngrok.exe / ngrok binary on the host."""
    candidates: List[Path] = []
    if isinstance(preferred, str) and preferred.strip():
        candidates.append(Path(preferred.strip()).expanduser())
    candidates.extend([PROJECT_ROOT / "ngrok.exe", PROJECT_ROOT / "ngrok"])

    for cand in candidates:
        try:
            if cand.is_file():
                return str(cand.resolve())
        except OSError:
            continue

    for binary in ("ngrok.exe", "ngrok"):
        found = shutil.which(binary)
        if found:
            return str(Path(found).resolve())
    return None


def _normalize_domain(domain: Optional[str]) -> Optional[str]:
    if not isinstance(domain, str):
        return None
    cleaned = domain.strip()
    return cleaned or None


def build_ngrok_command(
    port: int,
    domain: Optional[str] = None,
    *,
    ngrok_exe: Optional[str] = None,
) -> List[str]:
    """Build ngrok CLI command targeting active_port with --host-header=rewrite.

    --host-header=rewrite is mandatory so Strata's host_allowed check never
    returns HTTP 403 for proxied external ngrok Host headers.
    """
    if isinstance(port, bool):
        raise ValueError(f"Invalid ngrok target port: {port!r}")
    port_num = int(port)
    if not (1 <= port_num <= 65535):
        raise ValueError(f"ngrok target port must be in 1..65535, got {port!r}")

    exe = ngrok_exe or find_ngrok_executable() or "ngrok"
    cmd: List[str] = [str(exe), "http", str(port_num), "--host-header=rewrite"]
    clean_domain = _normalize_domain(domain)
    if clean_domain:
        cmd.extend(["--url", clean_domain])
    return cmd


class NgrokTunnelManager:
    """Process-tree-managed ngrok tunnel bound to whichever backend port is active."""

    def __init__(self, ngrok_exe: Optional[str] = None) -> None:
        self._ngrok_exe = ngrok_exe
        self._managed: Optional[ManagedProcess] = None
        self._target_port: Optional[int] = None
        self._domain: Optional[str] = None
        self._public_url: Optional[str] = None
        self._last_command: List[str] = []

    @property
    def target_port(self) -> Optional[int]:
        return self._target_port if self.is_running else None

    @property
    def domain(self) -> Optional[str]:
        return self._domain if self.is_running else None

    @property
    def public_url(self) -> Optional[str]:
        return self._public_url if self.is_running else None

    @property
    def pid(self) -> Optional[int]:
        if self._managed is not None and self.is_running:
            return self._managed.pid
        return None

    @property
    def is_running(self) -> bool:
        return self._managed is not None and self._managed.poll() is None

    @property
    def last_command(self) -> List[str]:
        return list(self._last_command)

    @property
    def managed_process(self) -> Optional[ManagedProcess]:
        return self._managed

    def build_command(self, port: int, domain: Optional[str] = None) -> List[str]:
        exe = self._ngrok_exe or find_ngrok_executable() or "ngrok"
        return build_ngrok_command(port, domain, ngrok_exe=exe)

    def start(
        self,
        port: int,
        domain: Optional[str] = None,
        *,
        poll_url: bool = True,
        timeout_secs: int = 15,
    ) -> Dict[str, Any]:
        clean_domain = _normalize_domain(domain)
        exe = self._ngrok_exe or find_ngrok_executable()
        cmd = build_ngrok_command(port, clean_domain, ngrok_exe=exe or "ngrok")
        port_num = int(port)

        self.stop()
        self._last_command = list(cmd)

        if not exe:
            return {
                "ok": False,
                "port": port_num,
                "domain": clean_domain,
                "public_url": None,
                "pid": None,
                "command": list(cmd),
                "error": "找不到 ngrok.exe，請先安裝 ngrok 或將其加入 PATH。",
            }

        try:
            managed = spawn_managed_process(
                cmd,
                cwd=PROJECT_ROOT,
                below_normal_priority=True,
                backend="ngrok",
                port=port_num,
                model_name=clean_domain or "",
            )
        except Exception as exc:
            return {
                "ok": False,
                "port": port_num,
                "domain": clean_domain,
                "public_url": None,
                "pid": None,
                "command": list(cmd),
                "error": f"啟動 ngrok 失敗: {exc}",
            }

        self._managed = managed
        self._target_port = port_num
        self._domain = clean_domain
        self._public_url = None

        if poll_url:
            deadline = time.time() + max(0.0, float(timeout_secs))
            while True:
                if managed.poll() is not None:
                    exit_code = managed.returncode
                    self.stop()
                    return {
                        "ok": False,
                        "port": port_num,
                        "domain": clean_domain,
                        "public_url": None,
                        "pid": None,
                        "command": list(cmd),
                        "error": f"ngrok 啟動後提前結束 (exit={exit_code})。",
                    }
                pub = poll_ngrok_public_url(timeout_secs=0)
                if pub:
                    self._public_url = pub
                    break
                if time.time() >= deadline:
                    break
                time.sleep(0.5)

        return {
            "ok": True,
            "port": self._target_port,
            "domain": self._domain,
            "public_url": self._public_url,
            "pid": managed.pid,
            "command": list(cmd),
            "error": None,
        }

    def stop(self) -> Dict[str, Any]:
        managed = self._managed
        self._managed = None
        self._target_port = None
        self._domain = None
        self._public_url = None
        if managed is None:
            return {"ok": True, "terminated_pids": [], "remaining_pids": []}
        return terminate_process_tree(managed)

    def retarget(
        self,
        port: int,
        domain: Optional[str] = None,
        *,
        poll_url: bool = True,
        timeout_secs: int = 15,
    ) -> Dict[str, Any]:
        if isinstance(port, bool):
            raise ValueError(f"Invalid ngrok target port: {port!r}")
        port_num = int(port)
        if not (1 <= port_num <= 65535):
            raise ValueError(f"ngrok target port must be in 1..65535, got {port!r}")

        clean_domain = _normalize_domain(domain)
        if (
            self.is_running
            and self._target_port == port_num
            and self._domain == clean_domain
        ):
            if poll_url and not self._public_url:
                self._public_url = poll_ngrok_public_url(timeout_secs=min(int(timeout_secs), 5))
            return {
                "ok": True,
                "retargeted": False,
                "port": self._target_port,
                "domain": self._domain,
                "public_url": self._public_url,
                "pid": self.pid,
                "command": list(self._last_command),
                "error": None,
            }

        res = self.start(
            port_num,
            domain=clean_domain,
            poll_url=poll_url,
            timeout_secs=timeout_secs,
        )
        res["retargeted"] = True
        return res

    def status(self) -> Dict[str, Any]:
        running = self.is_running
        return {
            "running": running,
            "port": self._target_port if running else None,
            "domain": self._domain if running else None,
            "public_url": self._public_url if running else None,
            "pid": self.pid,
            "command": list(self._last_command),
        }
