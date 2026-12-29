from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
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

_NGROK_DOMAIN_RE = re.compile(
    r"^(?:https?://)?[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+(?::\d{1,5})?$"
)


def _tunnel_matches_port(tunnel: Dict[str, Any], target_port: Optional[int]) -> bool:
    if target_port is None:
        return True
    cfg = tunnel.get("config")
    if not isinstance(cfg, dict):
        return False
    addr = str(cfg.get("addr") or "").strip().rstrip("/")
    if not addr:
        return False
    port_s = str(int(target_port))
    return addr == port_s or addr.endswith(f":{port_s}")


def poll_ngrok_public_url(timeout_secs: int = 15, target_port: Optional[int] = None) -> Optional[str]:
    """輪詢本機 ngrok API (127.0.0.1:4040) 獲取公開穿透網址"""
    api_url = "http://127.0.0.1:4040/api/tunnels"
    deadline = time.time() + max(0.0, float(timeout_secs))

    while True:
        try:
            req = urllib.request.Request(api_url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                tunnels = data.get("tunnels", [])
                matching = [t for t in tunnels if isinstance(t, dict) and _tunnel_matches_port(t, target_port)]
                for t in matching:
                    pub = t.get("public_url", "")
                    if pub.startswith("https://"):
                        return pub
                if matching:
                    return matching[0].get("public_url", "")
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
    if domain is None:
        return None
    if not isinstance(domain, str):
        raise ValueError(f"Invalid ngrok domain type: {type(domain).__name__}")
    if any(ch in domain for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Invalid ngrok domain (control characters): {domain!r}")
    cleaned = domain.strip()
    if not cleaned:
        return None
    if cleaned.startswith("-") or not _NGROK_DOMAIN_RE.match(cleaned):
        raise ValueError(f"Invalid ngrok domain: {domain!r}")
    return cleaned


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
        self._lock = threading.RLock()
        self._ngrok_exe = ngrok_exe
        self._managed: Optional[ManagedProcess] = None
        self._target_port: Optional[int] = None
        self._domain: Optional[str] = None
        self._public_url: Optional[str] = None
        self._last_command: List[str] = []

    @property
    def target_port(self) -> Optional[int]:
        with self._lock:
            return self._target_port if self.is_running else None

    @property
    def domain(self) -> Optional[str]:
        with self._lock:
            return self._domain if self.is_running else None

    @property
    def public_url(self) -> Optional[str]:
        with self._lock:
            return self._public_url if self.is_running else None

    @property
    def pid(self) -> Optional[int]:
        with self._lock:
            if self._managed is not None and self.is_running:
                return self._managed.pid
            return None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._managed is not None and self._managed.poll() is None

    @property
    def last_command(self) -> List[str]:
        with self._lock:
            return list(self._last_command)

    @property
    def managed_process(self) -> Optional[ManagedProcess]:
        with self._lock:
            return self._managed

    def build_command(self, port: int, domain: Optional[str] = None) -> List[str]:
        exe = self._ngrok_exe or find_ngrok_executable() or "ngrok"
        return build_ngrok_command(port, domain, ngrok_exe=exe)

    def _stop_if_current(self, expected: ManagedProcess) -> None:
        with self._lock:
            if self._managed is not expected:
                return
            self._managed = None
            self._target_port = None
            self._domain = None
            self._public_url = None
        terminate_process_tree(expected)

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

        with self._lock:
            old_managed = self._managed
            self._managed = None
            self._target_port = None
            self._domain = None
            self._public_url = None
            self._last_command = list(cmd)
            if old_managed is not None:
                terminate_process_tree(old_managed)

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

        found_pub: Optional[str] = None
        if poll_url:
            deadline = time.time() + max(0.0, float(timeout_secs))
            while True:
                with self._lock:
                    if self._managed is not managed:
                        return {
                            "ok": False,
                            "port": port_num,
                            "domain": clean_domain,
                            "public_url": None,
                            "pid": None,
                            "command": list(cmd),
                            "error": "ngrok 已被新的連線請求取代。",
                        }
                if managed.poll() is not None:
                    exit_code = managed.returncode
                    self._stop_if_current(managed)
                    return {
                        "ok": False,
                        "port": port_num,
                        "domain": clean_domain,
                        "public_url": None,
                        "pid": None,
                        "command": list(cmd),
                        "error": f"ngrok 啟動後提前結束 (exit={exit_code})。",
                    }
                pub = poll_ngrok_public_url(timeout_secs=0, target_port=port_num)
                if pub:
                    with self._lock:
                        if self._managed is managed:
                            self._public_url = pub
                            found_pub = pub
                    break
                if time.time() >= deadline:
                    break
                time.sleep(0.5)

        with self._lock:
            if self._managed is not managed:
                return {
                    "ok": False,
                    "port": port_num,
                    "domain": clean_domain,
                    "public_url": None,
                    "pid": None,
                    "command": list(cmd),
                    "error": "ngrok 已被新的連線請求取代。",
                }
            return {
                "ok": True,
                "port": self._target_port,
                "domain": self._domain,
                "public_url": found_pub or self._public_url,
                "pid": managed.pid,
                "command": list(cmd),
                "error": None,
            }

    def stop(self) -> Dict[str, Any]:
        with self._lock:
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
        with self._lock:
            same_target = (
                self.is_running
                and self._target_port == port_num
                and self._domain == clean_domain
            )
            current_managed = self._managed
            need_poll = same_target and poll_url and not self._public_url
            if same_target and not need_poll:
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

        if same_target and need_poll:
            pub = poll_ngrok_public_url(timeout_secs=min(int(timeout_secs), 5), target_port=port_num)
            with self._lock:
                if self._managed is current_managed and pub:
                    self._public_url = pub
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
        with self._lock:
            running = self.is_running
            return {
                "running": running,
                "port": self._target_port if running else None,
                "domain": self._domain if running else None,
                "public_url": self._public_url if running else None,
                "pid": self.pid,
                "command": list(self._last_command),
            }


def find_cloudflared_executable(preferred: Optional[str] = None) -> Optional[str]:
    """Locate cloudflared.exe / cloudflared binary on the host."""
    candidates: List[Path] = []
    if isinstance(preferred, str) and preferred.strip():
        candidates.append(Path(preferred.strip()).expanduser())
    candidates.extend([PROJECT_ROOT / "cloudflared.exe", PROJECT_ROOT / "cloudflared"])
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0:
                return str(cand.resolve())
        except OSError:
            continue
    for binary in ("cloudflared.exe", "cloudflared"):
        found = shutil.which(binary)
        if found:
            p = Path(found)
            try:
                if p.is_file() and p.stat().st_size > 0:
                    return str(p.resolve())
            except OSError:
                continue
    return None


def ensure_cloudflared_executable(preferred: Optional[str] = None) -> str:
    """Return path to cloudflared.exe, atomically downloading official Windows binary if absent."""
    existing = find_cloudflared_executable(preferred)
    if existing:
        return existing
    target = PROJECT_ROOT / "cloudflared.exe"
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    req = urllib.request.Request(url, headers={"User-Agent": "LLM_Setup_Tool"})
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=".cloudflared.",
            suffix=".tmp",
            delete=False,
        ) as out:
            tmp_path = out.name
            with urllib.request.urlopen(req, timeout=60) as resp:
                shutil.copyfileobj(resp, out)
            out.flush()
            try:
                os.fsync(out.fileno())
            except OSError:
                pass
        if not tmp_path or Path(tmp_path).stat().st_size <= 0:
            raise RuntimeError("Downloaded cloudflared binary is empty")
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return str(target.resolve())


def build_cloudflared_command(port: int, *, cloudflared_exe: Optional[str] = None) -> List[str]:
    if isinstance(port, bool):
        raise ValueError(f"Invalid cloudflared target port: {port!r}")
    port_num = int(port)
    if not (1 <= port_num <= 65535):
        raise ValueError(f"cloudflared target port must be in 1..65535, got {port!r}")
    exe = cloudflared_exe or find_cloudflared_executable() or "cloudflared"
    return [str(exe), "tunnel", "--url", f"http://127.0.0.1:{port_num}", "--no-autoupdate"]


class CloudflareTunnelManager:
    """Process-tree-managed Cloudflare Quick Tunnel (zero browser warning / zero custom headers)."""

    _URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.I)

    def __init__(self, cloudflared_exe: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        self._exe = cloudflared_exe
        self._managed: Optional[ManagedProcess] = None
        self._target_port: Optional[int] = None
        self._public_url: Optional[str] = None
        self._last_command: List[str] = []

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._managed is not None and self._managed.poll() is None

    @property
    def public_url(self) -> Optional[str]:
        with self._lock:
            return self._public_url if self.is_running else None

    @property
    def pid(self) -> Optional[int]:
        with self._lock:
            return self._managed.pid if (self._managed is not None and self.is_running) else None

    def _stop_if_current(self, expected: ManagedProcess) -> None:
        with self._lock:
            if self._managed is not expected:
                return
            self._managed = None
            self._target_port = None
            self._public_url = None
        terminate_process_tree(expected)

    def start(self, port: int, *, timeout_secs: int = 20) -> Dict[str, Any]:
        if isinstance(port, bool):
            raise ValueError(f"Invalid cloudflared target port: {port!r}")
        port_num = int(port)
        if not (1 <= port_num <= 65535):
            raise ValueError(f"cloudflared target port must be in 1..65535, got {port!r}")

        try:
            exe = self._exe or ensure_cloudflared_executable()
        except Exception as exc:
            return {"ok": False, "port": port_num, "public_url": None, "pid": None, "error": f"無法取得 cloudflared.exe: {exc}"}

        cmd = build_cloudflared_command(port_num, cloudflared_exe=exe)

        with self._lock:
            old_managed = self._managed
            self._managed = None
            self._target_port = None
            self._public_url = None
            self._last_command = list(cmd)
            if old_managed is not None:
                terminate_process_tree(old_managed)
            try:
                managed = spawn_managed_process(cmd, cwd=PROJECT_ROOT, backend="cloudflared", port=port_num)
            except Exception as exc:
                return {"ok": False, "port": port_num, "public_url": None, "pid": None, "error": f"啟動 cloudflared 失敗: {exc}"}
            self._managed = managed
            self._target_port = port_num
            self._public_url = None

        found_url: List[str] = []
        done_ev = threading.Event()

        def _reader() -> None:
            try:
                if managed.popen.stdout is not None:
                    for line in managed.popen.stdout:
                        m = self._URL_RE.search(line)
                        if m and not found_url:
                            found_url.append(m.group(0))
                            done_ev.set()
            except Exception:
                pass
            finally:
                done_ev.set()

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        wait_timeout = max(0.5, float(timeout_secs))
        done_ev.wait(timeout=wait_timeout)

        with self._lock:
            if self._managed is not managed:
                return {
                    "ok": False,
                    "port": port_num,
                    "public_url": None,
                    "pid": None,
                    "command": list(cmd),
                    "error": "cloudflared 已被新的連線請求取代。",
                }

        if not found_url:
            still_alive = managed.poll() is None
            self._stop_if_current(managed)
            err_msg = (
                "等待 trycloudflare.com 網址逾時，請檢查網路連線。"
                if still_alive
                else "cloudflared 啟動後提前結束。"
            )
            return {
                "ok": False,
                "port": port_num,
                "public_url": None,
                "pid": None,
                "command": list(cmd),
                "error": err_msg,
            }

        with self._lock:
            if self._managed is not managed:
                return {
                    "ok": False,
                    "port": port_num,
                    "public_url": None,
                    "pid": None,
                    "command": list(cmd),
                    "error": "cloudflared 已被新的連線請求取代。",
                }
            self._public_url = found_url[0]
            return {
                "ok": True,
                "port": port_num,
                "public_url": self._public_url,
                "pid": managed.pid,
                "command": list(cmd),
                "error": None,
            }

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            managed = self._managed
            self._managed = None
            self._target_port = None
            self._public_url = None
        if managed is None:
            return {"ok": True, "terminated_pids": [], "remaining_pids": []}
        return terminate_process_tree(managed)
