"""Unified engine status detection and one-click installer/updater for llama.cpp, Strata, Basalt, and nanobot."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple
import zipfile

import requests

from core.basalt_runner import (
    find_basalt_cli,
    find_basalt_cli_for_settings,
    normalize_basalt_variant,
    partition_basalt_gpus,
)
from core.hardware import get_nvidia_gpus, partition_blackwell_gpus
from core.llama_updater import (
    download_and_extract_llama_release,
    fetch_latest_llama_cuda_release,
    get_local_llama_version,
)
from core.magnitude_backend import find_magnitude_cli
from core.scheduled_agent import is_nanobot_installed
from core.server_runner import find_llama_server
from core.strata_runner import build_strata_update_command, find_strata_cli

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRATA_INSTALL_PS1_URL = "https://github.com/Niko1221/Strata/releases/latest/download/install.ps1"
BASALT_LATEST_RELEASE_URL = "https://api.github.com/repos/jesdga95/basalt/releases/latest"
BASALT_ADA_LATEST_RELEASE_URL = "https://api.github.com/repos/KurrynDev13/Basalt-Ada/releases/latest"
BASALT_AMPERE_LATEST_RELEASE_URL = "https://api.github.com/repos/dunkman/Basalt-Ampere/releases/latest"
BASALT_RELEASE_URLS = {
    "blackwell": BASALT_LATEST_RELEASE_URL,
    "ada": BASALT_ADA_LATEST_RELEASE_URL,
    "ampere": BASALT_AMPERE_LATEST_RELEASE_URL,
}
_ENGINE_PROBE_TIMEOUT_S = 6.0

ProgressCallback = Optional[Callable[[int, str], None]]
LogCallback = Optional[Callable[[str], None]]


def _emit_progress(pct_cb: ProgressCallback, pct: int, msg: str) -> None:
    if pct_cb is not None:
        pct_cb(max(0, min(100, int(pct))), msg)


def _emit_log(log_cb: LogCallback, msg: str) -> None:
    if log_cb is not None:
        log_cb(msg)


def _download_file(
    url: str,
    dest_path: Path,
    *,
    pct_cb: ProgressCallback = None,
    pct_start: int = 5,
    pct_span: int = 75,
    label: str = "下載中",
) -> None:
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "LLM_Setup_Tool"}) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with dest_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=512 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    ratio = done / total
                    pct = pct_start + int(ratio * pct_span)
                    _emit_progress(
                        pct_cb,
                        pct,
                        f"{label} {int(ratio * 100)}% ({done / (1024**2):.1f}/{total / (1024**2):.1f} MB)",
                    )


def _run_streamed_cmd(
    cmd: List[str],
    *,
    cwd: Optional[Path | str] = None,
    log_cb: LogCallback = None,
    pct_cb: ProgressCallback = None,
    label: str = "執行中",
    return_full_output: bool = False,
) -> Tuple[bool, str]:
    kwargs: Dict[str, Any] = {}
    if cwd is not None:
        kwargs["cwd"] = str(cwd)
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        **kwargs,
    )
    pct = 15
    last_line = ""
    all_lines: List[str] = []
    if proc.stdout is not None:
        for raw in iter(proc.stdout.readline, ""):
            cleaned = raw.rstrip("\r\n").strip()
            if cleaned:
                last_line = cleaned
                all_lines.append(cleaned)
                _emit_log(log_cb, f"[{label}] {cleaned}")
                pct = min(92, pct + 4)
                _emit_progress(pct_cb, pct, cleaned[:64])
    rc = proc.wait()
    summary = "\n".join(all_lines) if return_full_output else last_line
    if rc == 0:
        _emit_progress(pct_cb, 100, "完成")
        return True, summary or "安裝／更新完成"
    _emit_progress(pct_cb, 0, f"失敗 (exit={rc})")
    return False, f"指令結束 (exit={rc})：{summary}"


def _get_nanobot_version() -> str:
    if not is_nanobot_installed():
        return "未安裝"
    for pkg in ("nanobot-ai", "nanobot"):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "已安裝"


def _is_windows_store_stub(exe_path: str) -> bool:
    """Detect Microsoft Store App Execution Alias stubs under WindowsApps that may hang or open Store."""
    if sys.platform != "win32" or not exe_path:
        return False
    low = exe_path.replace("/", "\\").lower()
    if "\\microsoft\\windowsapps\\" not in low:
        return False
    try:
        st = Path(exe_path).lstat()
        return getattr(st, "st_size", 0) == 0
    except OSError:
        return False


def _get_cli_version(exe_path: str, timeout_s: float = 3.5) -> str:
    if _is_windows_store_stub(exe_path):
        return "已安裝 (WindowsApps)"
    if sys.platform == "win32":
        try:
            import ctypes
            # SEM_FAILCRITICALERRORS (0x1) | SEM_NOGPFAULTERRORBOX (0x2): suppress Windows missing-DLL modal popups
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
        except Exception:
            pass
    try:
        exe_dir = str(Path(exe_path).resolve().parent)
        env = dict(os.environ)
        env["PATH"] = exe_dir + os.pathsep + env.get("PATH", "")
        proc = subprocess.run(
            [exe_path, "--version"],
            cwd=exe_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        lines = (proc.stdout or proc.stderr or "").strip().splitlines()
        return lines[0].strip()[:64] if lines else ("已安裝 (缺執行期 DLL)" if proc.returncode != 0 else "已安裝")
    except Exception:
        return "已安裝"


def _llama_version_dir_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(?:^|[^a-z0-9])b(\d+)(?:$|[^0-9])", p.name.lower())
    return (int(m.group(1)) if m else -1, p.name.lower())


def list_installed_llama_versions(
    workspace_dir: Optional[Path | str] = None,
    *,
    fast: bool = False,
) -> List[Dict[str, str]]:
    """List all installed llama-server.exe variants under engines/llama/* and workspace root."""
    root = Path(workspace_dir).resolve() if workspace_dir else PROJECT_ROOT
    items: List[Dict[str, str]] = []
    seen: set[Path] = set()
    engines_dir = root / "engines" / "llama"
    if engines_dir.is_dir():
        for sub in sorted(engines_dir.iterdir(), key=_llama_version_dir_sort_key, reverse=True):
            exe = sub / "llama-server.exe"
            if sub.is_dir() and exe.is_file():
                seen.add(exe.resolve())
                items.append({
                    "id": str(sub.resolve()),
                    "label": f"{sub.name} (engines/llama)",
                    "dir": str(sub.resolve()),
                    "exe": str(exe.resolve()),
                })
    root_exe = root / "llama-server.exe"
    if root_exe.is_file() and root_exe.resolve() not in seen:
        label = "內建根目錄 (llama-server.exe)" if fast else f"內建根目錄 ({get_local_llama_version(root_exe)[:24]})"
        items.append({
            "id": str(root.resolve()),
            "label": label,
            "dir": str(root.resolve()),
            "exe": str(root_exe.resolve()),
        })
    return items


def _extract_build_num(ver_str: str) -> str:
    text = str(ver_str or "")
    m = re.search(r"\bbuild\s*(\d{4,6})\b", text, re.IGNORECASE)
    if m:
        return m.group(1)
    m = re.search(r"\bb(\d{4,6})\b", text, re.IGNORECASE)
    return m.group(1) if m else ""


def _normalize_ver_tag(ver_str: str) -> str:
    text = str(ver_str or "").strip()
    m = re.search(r"\bv(\d+\.\d+(?:\.\d+)*)\b", text, re.IGNORECASE)
    if m:
        return m.group(1)
    m = re.search(r"\b(\d+\.\d+(?:\.\d+)*)\b", text)
    return m.group(1) if m else text.lstrip("vV")


def _parse_ver_tuple(ver_str: str) -> Optional[Tuple[int, ...]]:
    norm = _normalize_ver_tag(ver_str)
    if norm and re.fullmatch(r"\d+(?:\.\d+)*", norm):
        return tuple(int(part) for part in norm.split("."))
    return None


def _versions_match(local_ver: str, remote_ver: str) -> bool:
    t_loc = _parse_ver_tuple(local_ver)
    t_rem = _parse_ver_tuple(remote_ver)
    if t_loc is not None and t_rem is not None:
        return t_loc == t_rem
    n_loc = _normalize_ver_tag(local_ver)
    n_rem = _normalize_ver_tag(remote_ver)
    return bool(n_loc and n_rem and n_loc == n_rem)


def _basalt_variant_note(var: str, gpus: List[Dict[str, Any]]) -> str:
    label_map = {
        "blackwell": ("Blackwell", "jesdga95/basalt"),
        "ada": ("Ada", "KurrynDev13/Basalt-Ada"),
        "ampere": ("Ampere", "dunkman/Basalt-Ampere"),
    }
    arch_name, repo = label_map[var]
    matched = partition_basalt_gpus(gpus, variant=var).get("supported") or []
    if matched:
        return f"偵測到 {arch_name} GPU ({matched[0]['name']}) · {repo}"
    return f"未偵測到 {arch_name} GPU（仍可預先下載）· {repo}"


def detect_engine_statuses(
    cfg: Optional[Dict[str, Any]] = None,
    workspace_dir: Optional[Path | str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Detect installation status, version, and path for all engines with hard per-probe timeouts."""
    settings = cfg if isinstance(cfg, dict) else {}
    root = Path(workspace_dir) if workspace_dir else PROJECT_ROOT

    active_llama_dir = str(settings.get("active_llama_dir") or "").strip() or None
    llama_path = find_llama_server(active_llama_dir)
    if not llama_path and (root / "llama-server.exe").is_file():
        llama_path = str(root / "llama-server.exe")

    strata_path = find_strata_cli(settings.get("strata_cli_path"))
    basalt_path = find_basalt_cli_for_settings(settings, variant="blackwell", workspace_dir=root)
    basalt_ada_path = find_basalt_cli_for_settings(settings, variant="ada", workspace_dir=root)
    basalt_ampere_path = find_basalt_cli_for_settings(settings, variant="ampere", workspace_dir=root)
    magnitude_path = find_magnitude_cli()
    try:
        gpu_list = get_nvidia_gpus()
    except Exception:
        gpu_list = []

    def _probe_strata_ver() -> str:
        if not strata_path:
            return "未安裝"
        # Fast static read (<1ms): Strata control bundle ships VERSION + strata_cli/__init__.py
        try:
            sp = Path(strata_path)
            ctrl_dir = sp.parent.parent if sp.parent.name.lower() == "bin" else sp.parent
            ver_file = ctrl_dir / "VERSION"
            init_file = ctrl_dir / "strata_cli" / "__init__.py"
            build_v = ver_file.read_text(encoding="utf-8", errors="ignore").strip() if ver_file.is_file() else ""
            prod_v = ""
            if init_file.is_file():
                m_pv = re.search(r'PRODUCT_VERSION\s*=\s*["\']([^"\']+)["\']', init_file.read_text(encoding="utf-8", errors="ignore"))
                if m_pv:
                    prod_v = m_pv.group(1).strip()
            if prod_v and build_v:
                return f"strata {prod_v} (build {build_v})"
            if prod_v or build_v:
                return f"strata {prod_v or build_v}"
        except Exception:
            pass
        try:
            ver_proc = subprocess.run(
                ["cmd.exe", "/c", strata_path, "--version"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=3.5,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            lines = (ver_proc.stdout or ver_proc.stderr or "").strip().splitlines()
            return lines[0].strip()[:64] if lines else "已安裝"
        except Exception:
            return "已安裝"

    def _safe_call(fn, *args, default=None):
        try:
            return fn(*args)
        except Exception:
            return default

    def _probe_nanobot() -> Tuple[bool, str]:
        try:
            return is_nanobot_installed(), _get_nanobot_version()
        except Exception:
            return False, "未安裝"

    def _probe_sd() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        try:
            from core import sd_cpp_backend as _sd_mod
            return _sd_mod.find_sd_cli(), _sd_mod.check_cuda12_runtime_dlls()
        except Exception:
            return (
                {"installed": False, "tag": "", "path": ""},
                {"installed": False, "version": "未安裝", "target_dir": "", "missing": []},
            )

    def _collect(fut, default):
        if fut is None:
            return default
        if not fut.done():
            return default
        try:
            return fut.result(timeout=0.05)
        except Exception:
            return default

    default_hermes = {
        "id": "hermes",
        "name": "Hermes-Agent（大腦與靈魂）",
        "installed": False,
        "version": "偵測逾時",
        "path": "",
        "note": "背景探測逾時，請稍後重整",
    }
    default_opensky = {
        "id": "opensky",
        "name": "OpenSky（手腳＋語音耳）",
        "installed": False,
        "version": "偵測逾時",
        "path": str(root / "engines" / "opensky"),
        "note": "背景探測逾時，請稍後重整",
    }

    # Avoid `with ThreadPoolExecutor` so a hung subprocess (e.g. wsl / WindowsApps stub) never blocks shutdown.
    pool = ThreadPoolExecutor(max_workers=10)
    try:
        f_llama = pool.submit(_safe_call, get_local_llama_version, llama_path, default="已安裝") if llama_path else None
        f_strata = pool.submit(_probe_strata_ver)
        f_basalt = pool.submit(_safe_call, _get_cli_version, basalt_path, default="已安裝") if basalt_path else None
        f_basalt_ada = pool.submit(_safe_call, _get_cli_version, basalt_ada_path, default="已安裝") if basalt_ada_path else None
        f_basalt_amp = pool.submit(_safe_call, _get_cli_version, basalt_ampere_path, default="已安裝") if basalt_ampere_path else None
        f_mag = pool.submit(_safe_call, _get_cli_version, magnitude_path, default="已安裝") if magnitude_path else None
        f_hermes = pool.submit(_safe_call, _probe_hermes_status, default=default_hermes)
        f_opensky = pool.submit(_safe_call, _probe_opensky_status, root, default=default_opensky)
        f_nanobot = pool.submit(_probe_nanobot)
        f_sd = pool.submit(_probe_sd)

        all_futs = [f for f in (f_llama, f_strata, f_basalt, f_basalt_ada, f_basalt_amp, f_mag, f_hermes, f_opensky, f_nanobot, f_sd) if f is not None]
        wait(all_futs, timeout=_ENGINE_PROBE_TIMEOUT_S)

        llama_ver = _collect(f_llama, "已安裝" if llama_path else "未安裝")
        strata_ver = _collect(f_strata, "已安裝" if strata_path else "未安裝")
        basalt_ver = _collect(f_basalt, "已安裝" if basalt_path else "未安裝")
        basalt_ada_ver = _collect(f_basalt_ada, "已安裝" if basalt_ada_path else "未安裝")
        basalt_amp_ver = _collect(f_basalt_amp, "已安裝" if basalt_ampere_path else "未安裝")
        mag_ver = _collect(f_mag, "已安裝" if magnitude_path else "未安裝")
        hermes_status = _collect(f_hermes, default_hermes)
        opensky_status = _collect(f_opensky, default_opensky)
        nanobot_installed, nanobot_ver = _collect(f_nanobot, (False, "未安裝"))
        sd_cli, sd_cuda = _collect(
            f_sd,
            ({"installed": False, "tag": "", "path": ""}, {"installed": False, "version": "未安裝", "target_dir": "", "missing": []}),
        )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    return {
        "llama": {
            "id": "llama",
            "name": "llama.cpp (GGUF)",
            "installed": bool(llama_path),
            "version": llama_ver,
            "path": llama_path or str(root / "llama-server.exe"),
            "note": "GitHub ggml-org/llama.cpp Windows CUDA",
        },
        "strata": {
            "id": "strata",
            "name": "Strata (Headless)",
            "installed": bool(strata_path),
            "version": strata_ver,
            "path": strata_path or "未偵測到 strata.cmd",
            "note": "Niko1221/Strata 官方源（strata.cmd update）",
        },
        "basalt": {
            "id": "basalt",
            "name": "Basalt (Blackwell)",
            "installed": bool(basalt_path),
            "version": basalt_ver,
            "path": basalt_path or str(root / "basalt" / "bin" / "basalt.exe"),
            "note": _basalt_variant_note("blackwell", gpu_list),
        },
        "basalt_ada": {
            "id": "basalt_ada",
            "name": "Basalt-Ada (RTX 40 系)",
            "installed": bool(basalt_ada_path),
            "version": basalt_ada_ver,
            "path": basalt_ada_path or str(root / "engines" / "basalt_ada" / "bin" / "basalt.exe"),
            "note": _basalt_variant_note("ada", gpu_list),
        },
        "basalt_ampere": {
            "id": "basalt_ampere",
            "name": "Basalt-Ampere (RTX 30 系)",
            "installed": bool(basalt_ampere_path),
            "version": basalt_amp_ver,
            "path": basalt_ampere_path or str(root / "engines" / "basalt_ampere" / "bin" / "basalt.exe"),
            "note": _basalt_variant_note("ampere", gpu_list),
        },
        "magnitude": {
            "id": "magnitude",
            "name": "Magnitude (NVFP4 / SSD)",
            "installed": bool(magnitude_path),
            "version": mag_ver,
            "path": magnitude_path or "未偵測到 magnitude.exe",
            "note": "magnitudedev/magnitude 官方源（NVFP4 + RAM/SSD 混合串流）",
        },
        "sd_cpp": {
            "id": "sd_cpp",
            "name": "stable-diffusion.cpp (畫圖 / 影片)",
            "installed": bool(sd_cli.get("installed")),
            "version": str(sd_cli.get("tag") or "未安裝"),
            "path": str(sd_cli.get("path") or (root / "engines" / "sd")),
            "note": "GitHub leejet/stable-diffusion.cpp CUDA 12（8線競速更新）",
        },
        "sd_cuda12": {
            "id": "sd_cuda12",
            "name": "CUDA 12 Runtime DLLs (SD.cpp 必備)",
            "installed": bool(sd_cuda.get("installed")),
            "version": str(sd_cuda.get("version") or "未安裝"),
            "path": str(sd_cuda.get("target_dir") or (root / "engines" / "sd")),
            "note": (
                "cublas64_12 / cublasLt64_12 / cudart64_12 已就緒"
                if sd_cuda.get("installed")
                else f"缺少：{', '.join(sd_cuda.get('missing') or ['CUDA 12 DLLs'])}（點一鍵補齊）"
            ),
        },
        "nanobot": {
            "id": "nanobot",
            "name": "nanobot Agent",
            "installed": nanobot_installed,
            "version": nanobot_ver,
            "path": sys.executable,
            "note": "目前 Python 環境套件 (nanobot-ai)",
        },
        "hermes": hermes_status,
        "opensky": opensky_status,
    }


def _detect_wsl_ubuntu() -> bool:
    if sys.platform != "win32":
        return False
    try:
        proc = subprocess.run(
            ["wsl", "-l", "-q"],
            capture_output=True,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        raw = proc.stdout.decode("utf-16-le", errors="ignore") if b"\x00" in proc.stdout else proc.stdout.decode("utf-8", errors="ignore")
        return "ubuntu" in raw.lower()
    except Exception:
        return False


def detect_engine_statuses_fast(
    cfg: Optional[Dict[str, Any]] = None,
    workspace_dir: Optional[Path | str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Zero-subprocess (<25ms) filesystem probe used as instant fallback before full background scan finishes."""
    settings = cfg if isinstance(cfg, dict) else {}
    root = Path(workspace_dir) if workspace_dir else PROJECT_ROOT

    active_llama_dir = str(settings.get("active_llama_dir") or "").strip() or None
    llama_path = find_llama_server(active_llama_dir)
    if not llama_path and (root / "llama-server.exe").is_file():
        llama_path = str(root / "llama-server.exe")
    strata_path = find_strata_cli(settings.get("strata_cli_path"))
    basalt_path = find_basalt_cli_for_settings(settings, variant="blackwell", workspace_dir=root)
    basalt_ada_path = find_basalt_cli_for_settings(settings, variant="ada", workspace_dir=root)
    basalt_ampere_path = find_basalt_cli_for_settings(settings, variant="ampere", workspace_dir=root)
    magnitude_path = find_magnitude_cli()
    os_dir = root / "engines" / "opensky"
    os_installed = (os_dir / ".git").exists()

    try:
        from core import sd_cpp_backend as _sd_mod
        sd_cli = _sd_mod.find_sd_cli()
        sd_cuda = _sd_mod.check_cuda12_runtime_dlls()
    except Exception:
        sd_cli = {"installed": False, "tag": "", "path": ""}
        sd_cuda = {"installed": False, "version": "未安裝", "target_dir": "", "missing": []}

    return {
        "llama": {
            "id": "llama",
            "name": "llama.cpp (GGUF)",
            "installed": bool(llama_path),
            "version": Path(llama_path).parent.name if llama_path else "未安裝",
            "path": llama_path or str(root / "llama-server.exe"),
            "note": "GitHub ggml-org/llama.cpp Windows CUDA（背景精確核對版本中…）",
        },
        "strata": {
            "id": "strata",
            "name": "Strata (Headless)",
            "installed": bool(strata_path),
            "version": "已安裝（讀取版本中…）" if strata_path else "未安裝",
            "path": strata_path or "未偵測到 strata.cmd",
            "note": "Niko1221/Strata 官方源（strata.cmd update）",
        },
        "basalt": {
            "id": "basalt",
            "name": "Basalt (Blackwell)",
            "installed": bool(basalt_path),
            "version": "已安裝（讀取版本中…）" if basalt_path else "未安裝",
            "path": basalt_path or str(root / "basalt" / "bin" / "basalt.exe"),
            "note": "Blackwell 原生引擎（背景核對版本中…）· jesdga95/basalt",
        },
        "basalt_ada": {
            "id": "basalt_ada",
            "name": "Basalt-Ada (RTX 40 系)",
            "installed": bool(basalt_ada_path),
            "version": "已安裝（讀取版本中…）" if basalt_ada_path else "未安裝",
            "path": basalt_ada_path or str(root / "engines" / "basalt_ada" / "bin" / "basalt.exe"),
            "note": "RTX 40 系 (sm_89) 分支 · KurrynDev13/Basalt-Ada",
        },
        "basalt_ampere": {
            "id": "basalt_ampere",
            "name": "Basalt-Ampere (RTX 30 系)",
            "installed": bool(basalt_ampere_path),
            "version": "已安裝（讀取版本中…）" if basalt_ampere_path else "未安裝",
            "path": basalt_ampere_path or str(root / "engines" / "basalt_ampere" / "bin" / "basalt.exe"),
            "note": "RTX 30 系 (sm_80/86) 分支 · dunkman/Basalt-Ampere",
        },
        "magnitude": {
            "id": "magnitude",
            "name": "Magnitude (NVFP4 / SSD)",
            "installed": bool(magnitude_path),
            "version": "已安裝（讀取版本中…）" if magnitude_path else "未安裝",
            "path": magnitude_path or "未偵測到 magnitude.exe",
            "note": "magnitudedev/magnitude 官方源（NVFP4 + RAM/SSD 混合串流）",
        },
        "sd_cpp": {
            "id": "sd_cpp",
            "name": "stable-diffusion.cpp (畫圖 / 影片)",
            "installed": bool(sd_cli.get("installed")),
            "version": str(sd_cli.get("tag") or "未安裝"),
            "path": str(sd_cli.get("path") or (root / "engines" / "sd")),
            "note": "GitHub leejet/stable-diffusion.cpp CUDA 12（8線競速更新）",
        },
        "sd_cuda12": {
            "id": "sd_cuda12",
            "name": "CUDA 12 Runtime DLLs (SD.cpp 必備)",
            "installed": bool(sd_cuda.get("installed")),
            "version": str(sd_cuda.get("version") or "未安裝"),
            "path": str(sd_cuda.get("target_dir") or (root / "engines" / "sd")),
            "note": (
                "cublas64_12 / cublasLt64_12 / cudart64_12 已就緒"
                if sd_cuda.get("installed")
                else f"缺少：{', '.join(sd_cuda.get('missing') or ['CUDA 12 DLLs'])}（點一鍵補齊）"
            ),
        },
        "nanobot": {
            "id": "nanobot",
            "name": "nanobot Agent",
            "installed": is_nanobot_installed(),
            "version": _get_nanobot_version(),
            "path": sys.executable,
            "note": "目前 Python 環境套件 (nanobot-ai)",
        },
        "hermes": {
            "id": "hermes",
            "name": "Hermes-Agent（大腦與靈魂）",
            "installed": False,
            "version": "背景偵測 WSL2 中…",
            "path": "WSL2 Ubuntu (~/.local/bin/hermes)",
            "note": "背景非阻塞探測中，稍候即自動更新",
        },
        "opensky": {
            "id": "opensky",
            "name": "OpenSky（手腳＋語音耳）",
            "installed": os_installed,
            "version": "已安裝" if os_installed else "未安裝",
            "path": str(os_dir),
            "note": "saadkamal/opensky 官方源（桌面語音助理＋鍵鼠操作）",
        },
    }


def _probe_hermes_status() -> Dict[str, Any]:
    # 1. Hermes-Agent (single-shot non-login WSL2 sh -c avoids double WSL spawn + slow .bashrc)
    has_wsl = False
    hermes_installed = False
    hermes_ver = "未安裝"
    hermes_path = "Windows 原生 (hermes)"
    if sys.platform == "win32":
        try:
            p = subprocess.run(
                [
                    "wsl", "-d", "Ubuntu", "--", "sh", "-c",
                    'export PATH="$HOME/.local/bin:$PATH"; H=$(command -v hermes 2>/dev/null || true); if [ -n "$H" ]; then echo "$H"; "$H" --version 2>/dev/null || true; else echo "__WSL_OK__"; fi',
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=3.0,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            lines = [ln.strip() for ln in (p.stdout or "").splitlines() if ln.strip()]
            if p.returncode == 0 and lines:
                has_wsl = True
                if lines[0] != "__WSL_OK__":
                    hermes_installed = True
                    hermes_path = f"WSL2:{lines[0]}"
                    hermes_ver = lines[-1][:60]
                else:
                    hermes_path = "WSL2 Ubuntu (~/.local/bin/hermes)"
        except Exception:
            pass
    if not hermes_installed:
        native_h = shutil.which("hermes")
        if native_h:
            hermes_installed = True
            hermes_path = native_h
            hermes_ver = "已安裝 (WindowsApps)" if _is_windows_store_stub(native_h) else _get_cli_version(native_h, timeout_s=2.5)

    return {
        "id": "hermes",
        "name": "Hermes-Agent（大腦與靈魂）",
        "installed": hermes_installed,
        "version": hermes_ver,
        "path": hermes_path,
        "note": (
            "NousResearch/hermes-agent 官方源（偵測到 WSL2 Ubuntu，零魔改一鍵安裝/更新）"
            if has_wsl
            else "NousResearch/hermes-agent 官方源（Windows 原生 install.ps1）"
        ),
    }


def _probe_opensky_status(root: Path) -> Dict[str, Any]:
    # 2. OpenSky (Zero-fork git checkout under engines/opensky — fast .git/HEAD read <1ms)
    os_dir = root / "engines" / "opensky"
    git_dir = os_dir / ".git"
    os_installed = git_dir.exists()
    os_ver = "未安裝"
    if os_installed:
        try:
            head_file = git_dir / "HEAD"
            if head_file.is_file():
                head_txt = head_file.read_text(encoding="utf-8", errors="ignore").strip()
                if head_txt.startswith("ref: "):
                    ref_rel = head_txt[5:].strip()
                    ref_path = git_dir / ref_rel
                    if ref_path.is_file():
                        os_ver = ref_path.read_text(encoding="utf-8", errors="ignore").strip()[:8] or "已安裝"
                    else:
                        packed = git_dir / "packed-refs"
                        if packed.is_file():
                            for ln in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                                if ln.endswith(" " + ref_rel):
                                    os_ver = ln.split()[0][:8]
                                    break
                elif head_txt:
                    os_ver = head_txt[:8]
        except Exception:
            pass
        if not os_ver or os_ver == "未安裝":
            try:
                p = subprocess.run(
                    ["git", "-C", str(os_dir), "describe", "--tags", "--always"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                os_ver = (p.stdout or "").strip() or "已安裝"
            except Exception:
                os_ver = "已安裝"

    return {
        "id": "opensky",
        "name": "OpenSky（手腳＋語音耳）",
        "installed": os_installed,
        "version": os_ver,
        "path": str(os_dir),
        "note": "saadkamal/opensky 官方源（語音指令＋螢幕數字標記＋鍵鼠控制，零魔改 Git 比對更新）",
    }


def _detect_agent_ecosystem_statuses(root: Path) -> Dict[str, Dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_hermes = pool.submit(_probe_hermes_status)
        f_opensky = pool.submit(_probe_opensky_status, root)
        return {
            "hermes": f_hermes.result(),
            "opensky": f_opensky.result(),
        }


def fetch_latest_basalt_windows_release(variant: str = "blackwell") -> Dict[str, Any]:
    """Fetch the latest Windows x64 release asset metadata for a Basalt branch."""
    norm = normalize_basalt_variant(variant)
    url = BASALT_RELEASE_URLS[norm]
    label = {"blackwell": "Basalt", "ada": "Basalt-Ada", "ampere": "Basalt-Ampere"}[norm]
    resp = requests.get(
        url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "LLM_Setup_Tool"},
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    tag = str(data.get("tag_name") or "")
    assets = list(data.get("assets") or [])
    # Prefer canonical basalt-*-windows-x64.zip asset name first
    for strict in (True, False):
        for asset in assets:
            name = str(asset.get("name") or "")
            low = name.lower()
            if not low.endswith(".zip"):
                continue
            if strict:
                if low.startswith("basalt-") and "windows-x64" in low:
                    return {
                        "tag": tag,
                        "asset_name": name,
                        "url": str(asset.get("browser_download_url") or ""),
                        "size_bytes": int(asset.get("size") or 0),
                    }
            else:
                if "windows" in low and ("x64" in low or "amd64" in low or "x86_64" in low):
                    return {
                        "tag": tag,
                        "asset_name": name,
                        "url": str(asset.get("browser_download_url") or ""),
                        "size_bytes": int(asset.get("size") or 0),
                    }
    raise RuntimeError(f"在 GitHub Releases 找不到 {label} Windows x64 壓縮包")


def _install_basalt_addon_variant(
    variant: str,
    *,
    root: Path,
    settings: Dict[str, Any],
    pct_cb: ProgressCallback = None,
    log_cb: LogCallback = None,
) -> Tuple[bool, str]:
    """Install or update Basalt-Ada / Basalt-Ampere under engines/basalt_{variant} preserving safe layout."""
    norm = normalize_basalt_variant(variant)
    label = "Basalt-Ada" if norm == "ada" else "Basalt-Ampere"
    dest_dir = root / "engines" / f"basalt_{norm}"
    _emit_progress(pct_cb, 5, f"比對 {label} 本機與 GitHub 最新版...")
    rel = fetch_latest_basalt_windows_release(variant=norm)
    remote_ver = _normalize_ver_tag(rel["tag"])
    cur_exe = find_basalt_cli_for_settings(settings, variant=norm, workspace_dir=root)
    if cur_exe:
        local_ver = _get_cli_version(cur_exe)
        if remote_ver and local_ver and _versions_match(local_ver, rel["tag"]):
            _emit_progress(pct_cb, 100, f"已是最新版 ({rel['tag']})")
            return True, f"✅ [{label}] 目前已是最新版本 ({rel['tag']})，無須重複下載。"

    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / rel["asset_name"]
        stage_dir = Path(tmp) / "extracted"
        stage_dir.mkdir(parents=True, exist_ok=True)
        _emit_log(log_cb, f"⬇ [{label}] 下載新版 {rel['tag']} ({rel['asset_name']})...")
        _download_file(rel["url"], zip_path, pct_cb=pct_cb, pct_start=10, pct_span=72, label=f"{label} 下載")
        _emit_progress(pct_cb, 84, "解壓至暫存目錄並驗證執行檔...")

        extracted_paths: List[Path] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.infolist() if not m.is_dir()]
            # Strip a single common top-level wrapper folder when present
            split_parts = [Path(m.filename.replace("\\", "/")).parts for m in members if m.filename.strip()]
            strip_prefix = ""
            if split_parts and all(len(parts) > 1 for parts in split_parts):
                firsts = {parts[0] for parts in split_parts}
                if len(firsts) == 1:
                    strip_prefix = next(iter(firsts))

            stage_resolved = stage_dir.resolve()
            for member in members:
                rel_parts = Path(member.filename.replace("\\", "/")).parts
                if not rel_parts:
                    continue
                if strip_prefix and rel_parts[0] == strip_prefix:
                    rel_parts = rel_parts[1:]
                if not rel_parts or any(part in ("..", "") for part in rel_parts):
                    continue
                # Preserve bin/ serve/ data/ layout for modern Basalt archives; skip hidden junk
                target = (stage_dir / Path(*rel_parts)).resolve()
                if stage_resolved not in target.parents:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_paths.append(target)

        has_basalt_exe = any(p.name.lower() == "basalt.exe" for p in extracted_paths) or any(
            p.suffix.lower() == ".exe" for p in extracted_paths
        )
        if not extracted_paths or not has_basalt_exe:
            _emit_progress(pct_cb, 0, "驗證失敗：壓縮包不含目標 .exe")
            return False, f"❌ [{label}] 下載的壓縮包未包含有效的執行檔 (.exe)，已保留既有安裝。"

        _emit_progress(pct_cb, 92, f"驗證通過，部署新版 {label}...")
        # If archive placed binaries flat (no bin/), deploy into dest_dir/bin for tidy layout
        has_subdirs = any(p.relative_to(stage_dir).parent != Path(".") for p in extracted_paths)
        deploy_root = dest_dir if has_subdirs else (dest_dir / "bin")
        deploy_root.mkdir(parents=True, exist_ok=True)
        for staged in extracted_paths:
            rel_path = staged.relative_to(stage_dir)
            out_path = deploy_root / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged, out_path)

    _emit_progress(pct_cb, 100, f"完成 ({rel['tag']})")
    return True, f"✅ [{label}] 已部署 {len(extracted_paths)} 個檔案至 {dest_dir} ({rel['tag']})"


def install_or_update_engine(
    engine_id: str,
    *,
    cfg: Optional[Dict[str, Any]] = None,
    workspace_dir: Optional[Path | str] = None,
    pct_cb: ProgressCallback = None,
    log_cb: LogCallback = None,
) -> Tuple[bool, str]:
    """Install or update one of: llama, strata, basalt, nanobot."""
    root = Path(workspace_dir).resolve() if workspace_dir else PROJECT_ROOT
    settings = cfg if isinstance(cfg, dict) else {}

    if engine_id == "llama":
        _emit_progress(pct_cb, 3, "比對本機與 GitHub 最新版本...")
        try:
            rel = fetch_latest_llama_cuda_release("cuda-13.5-x64")
        except Exception:
            rel = fetch_latest_llama_cuda_release("cuda-12.4-x64")
        tag = rel["tag"]
        remote_build = _extract_build_num(tag)

        active_llama_dir = str(settings.get("active_llama_dir") or "").strip() or None
        cur_llama_path = find_llama_server(active_llama_dir)
        if not cur_llama_path and (root / "llama-server.exe").is_file():
            cur_llama_path = str(root / "llama-server.exe")
        if cur_llama_path:
            local_ver_str = get_local_llama_version(cur_llama_path)
            local_build = _extract_build_num(local_ver_str)
            if remote_build and local_build and local_build == remote_build:
                _emit_progress(pct_cb, 100, f"已是最新版 ({tag})")
                return True, f"✅ [llama.cpp] 目前已是最新版本 ({tag})，無須重複下載。"

        target_engine_dir = root / "engines" / "llama" / tag
        target_exe = target_engine_dir / "llama-server.exe"
        cudart_url = str(rel.get("cudart_url") or "")
        if target_exe.is_file():
            if cudart_url and not list(target_engine_dir.glob("cudart64_*.dll")):
                _emit_progress(pct_cb, 85, "補齊缺失的 CUDA Runtime DLL...")
                cudart_ok, cudart_msg = download_and_extract_llama_release(
                    cudart_url,
                    target_engine_dir,
                    progress_cb=lambda m: _emit_log(log_cb, f"[llama.cpp cudart] {m}"),
                )
                if not cudart_ok or not list(target_engine_dir.glob("cudart64_*.dll")):
                    return False, f"❌ [llama.cpp] 補齊 CUDA Runtime DLL 失敗：{cudart_msg}"
            if isinstance(cfg, dict):
                cfg["active_llama_dir"] = str(target_engine_dir.resolve())
            _emit_progress(pct_cb, 100, f"已是最新版 ({tag})")
            return True, f"✅ [llama.cpp] 已存在最新版本 ({tag})，無須重複下載。"

        _emit_log(log_cb, f"⬇ [llama.cpp] 偵測到新版 {tag} ({rel['asset_name']})，開始下載至 engines/llama/{tag}...")
        ok, msg = download_and_extract_llama_release(
            rel["url"],
            target_engine_dir,
            progress_cb=lambda m: _emit_log(log_cb, f"[llama.cpp] {m}"),
            pct_cb=pct_cb,
        )
        cudart_ok = True
        cudart_msg = ""
        if ok and cudart_url and not list(target_engine_dir.glob("cudart64_*.dll")):
            _emit_progress(pct_cb, 94, "補齊 CUDA Runtime DLL...")
            cudart_ok, cudart_msg = download_and_extract_llama_release(
                cudart_url,
                target_engine_dir,
                progress_cb=lambda m: _emit_log(log_cb, f"[llama.cpp cudart] {m}"),
            )
            if not cudart_ok or not list(target_engine_dir.glob("cudart64_*.dll")):
                return False, f"❌ [llama.cpp] 主程式已下載，但補齊 CUDA Runtime DLL 失敗：{cudart_msg}"
        if ok and cudart_ok and target_exe.is_file():
            if isinstance(cfg, dict):
                cfg["active_llama_dir"] = str(target_engine_dir.resolve())
            # 清理舊版本資料夾，只保留最新版，不留存多個舊版
            engines_parent = root / "engines" / "llama"
            if engines_parent.is_dir():
                for old_sub in engines_parent.iterdir():
                    if old_sub.is_dir() and old_sub.name != tag:
                        try:
                            shutil.rmtree(old_sub, ignore_errors=True)
                            _emit_log(log_cb, f"🧹 [llama.cpp] 已移除舊版資料夾：engines/llama/{old_sub.name}")
                        except Exception:
                            pass
        if ok:
            _emit_progress(pct_cb, 100, f"已完成 ({tag})")
        return ok, msg

    if engine_id == "strata":
        strata_cmd = find_strata_cli(settings.get("strata_cli_path"))
        if strata_cmd:
            _emit_progress(pct_cb, 8, "先檢查 Strata 遠端版本...")
            chk_ok, chk_msg = _run_streamed_cmd(
                build_strata_update_command(strata_cmd, check_only=True),
                log_cb=log_cb,
                pct_cb=None,
                label="Strata Check",
                return_full_output=True,
            )
            low_msg = chk_msg.lower()
            if chk_ok and any(tok in low_msg for tok in ("up to date", "up-to-date", "already latest", "no update", "最新")):
                _emit_progress(pct_cb, 100, "已是最新版")
                return True, "✅ [Strata] 目前已是最新版本，無須重複更新。"
            _emit_progress(pct_cb, 20, "發現新版，執行 strata.cmd update --yes...")
            return _run_streamed_cmd(
                build_strata_update_command(strata_cmd, check_only=False),
                log_cb=log_cb,
                pct_cb=pct_cb,
                label="Strata",
            )
        _emit_progress(pct_cb, 8, "下載官方 install.ps1...")
        with tempfile.TemporaryDirectory() as tmp:
            ps1_path = Path(tmp) / "strata_install.ps1"
            _download_file(STRATA_INSTALL_PS1_URL, ps1_path, pct_cb=pct_cb, pct_start=8, pct_span=25, label="下載安裝腳本")
            _emit_progress(pct_cb, 35, "執行 Strata 安裝...")
            return _run_streamed_cmd(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1_path)],
                log_cb=log_cb,
                pct_cb=pct_cb,
                label="Strata Install",
            )

    if engine_id == "basalt":
        _emit_progress(pct_cb, 5, "比對 Basalt 本機與 GitHub 最新版...")
        rel = fetch_latest_basalt_windows_release()
        remote_ver = _normalize_ver_tag(rel["tag"])
        cur_basalt = find_basalt_cli(settings.get("basalt_cli_path"))
        if cur_basalt:
            local_ver = _get_cli_version(cur_basalt)
            if remote_ver and local_ver and _versions_match(local_ver, rel["tag"]):
                _emit_progress(pct_cb, 100, f"已是最新版 ({rel['tag']})")
                return True, f"✅ [Basalt] 目前已是最新版本 ({rel['tag']})，無須重複下載。"

        dest_dir = root / "basalt"
        dest_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / rel["asset_name"]
            stage_dir = Path(tmp) / "extracted"
            stage_dir.mkdir(parents=True, exist_ok=True)
            _emit_log(log_cb, f"⬇ [Basalt] 下載新版 {rel['tag']} ({rel['asset_name']})...")
            _download_file(rel["url"], zip_path, pct_cb=pct_cb, pct_start=10, pct_span=72, label="Basalt 下載")
            _emit_progress(pct_cb, 84, "解壓至暫存目錄並驗證執行檔...")
            staged_files: List[Path] = []
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    base_name = os.path.basename(member.filename)
                    if base_name and base_name.lower().endswith((".exe", ".dll")):
                        staged_path = stage_dir / base_name
                        with zf.open(member, "r") as src, staged_path.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        staged_files.append(staged_path)
            has_target_exe = any(p.name.lower() == "basalt.exe" for p in staged_files) or any(
                p.suffix.lower() == ".exe" for p in staged_files
            )
            if not staged_files or not has_target_exe:
                _emit_progress(pct_cb, 0, "驗證失敗：壓縮包不含目標 .exe")
                return False, "❌ [Basalt] 下載的壓縮包未包含有效的執行檔 (.exe)，已保留既有安裝。"

            _emit_progress(pct_cb, 92, "驗證通過，覆蓋部署新版 Basalt...")
            new_names = {p.name.lower() for p in staged_files}
            for old_item in dest_dir.iterdir():
                if (
                    old_item.is_file()
                    and old_item.suffix.lower() in (".exe", ".dll", ".zip")
                    and old_item.name.lower() not in new_names
                ):
                    try:
                        old_item.unlink()
                    except OSError:
                        pass
            for staged_path in staged_files:
                shutil.copy2(staged_path, dest_dir / staged_path.name)
            extracted = len(staged_files)
        _emit_progress(pct_cb, 100, f"完成 ({rel['tag']})")
        return True, f"✅ [Basalt] 已覆蓋部署 {extracted} 個檔案至 {dest_dir} ({rel['tag']})"

    if engine_id in ("basalt_ada", "basalt_ampere"):
        return _install_basalt_addon_variant(
            "ada" if engine_id == "basalt_ada" else "ampere",
            root=root,
            settings=settings,
            pct_cb=pct_cb,
            log_cb=log_cb,
        )

    if engine_id == "magnitude":
        mag_cmd = find_magnitude_cli()
        if mag_cmd:
            local_ver = _get_cli_version(mag_cmd)
            _emit_progress(pct_cb, 15, f"檢查 Magnitude 更新 (目前 {local_ver})...")
            chk_ok, chk_out = _run_streamed_cmd(
                [mag_cmd, "update", "check"],
                log_cb=log_cb,
                pct_cb=None,
                label="Magnitude Check",
                return_full_output=True,
            )
            low_out = chk_out.lower()
            if chk_ok and any(
                tok in low_out
                for tok in (
                    "up to date",
                    "up-to-date",
                    "no update",
                    "no updates",
                    "already latest",
                    "already on the latest",
                    "已是最新",
                )
            ):
                _emit_progress(pct_cb, 100, f"已是最新版 ({local_ver})")
                return True, f"✅ [Magnitude] 目前已是最新版本 ({local_ver})，無須重複下載。"
            _emit_progress(pct_cb, 35, "發現新版，執行 magnitude update install...")
            return _run_streamed_cmd(
                [mag_cmd, "update", "install"],
                log_cb=log_cb,
                pct_cb=pct_cb,
                label="Magnitude Update",
            )
        _emit_progress(pct_cb, 15, "安裝 Magnitude 官方 CLI...")
        return _run_streamed_cmd(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "irm https://magnitude.dev/install.ps1 | iex"],
            log_cb=log_cb,
            pct_cb=pct_cb,
            label="Magnitude Install",
        )

    if engine_id == "nanobot":
        _emit_progress(pct_cb, 10, "執行 pip install -U nanobot-ai...")
        return _run_streamed_cmd(
            [sys.executable, "-m", "pip", "install", "-U", "nanobot-ai"],
            log_cb=log_cb,
            pct_cb=pct_cb,
            label="nanobot",
        )

    if engine_id == "hermes":
        has_wsl = _detect_wsl_ubuntu()
        _emit_progress(pct_cb, 10, "比對 NousResearch/hermes-agent 最新版本...")
        remote_tag = ""
        try:
            r = requests.get(
                "https://api.github.com/repos/NousResearch/hermes-agent/releases/latest",
                headers={"Accept": "application/vnd.github+json", "User-Agent": "LLM_Setup_Tool"},
                timeout=12,
            )
            if r.ok:
                remote_tag = str(r.json().get("tag_name") or "").strip()
        except Exception:
            pass

        cur_info = _probe_hermes_status()
        if cur_info["installed"] and remote_tag and _versions_match(cur_info["version"], remote_tag):
            _emit_progress(pct_cb, 100, f"已是最新版 ({cur_info['version']})")
            return True, f"✅ [Hermes-Agent] 已是最新版本 ({cur_info['version']})，無須重複更新。"

        if has_wsl:
            _emit_progress(pct_cb, 25, f"於 WSL2 Ubuntu 執行官方安裝/更新 ({remote_tag or 'latest'})...")
            return _run_streamed_cmd(
                ["wsl", "-d", "Ubuntu", "--", "bash", "-lc", "curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash -s -- --skip-setup"],
                log_cb=log_cb,
                pct_cb=pct_cb,
                label="Hermes WSL2",
            )
        _emit_progress(pct_cb, 25, f"於 Windows 執行官方 install.ps1 ({remote_tag or 'latest'})...")
        return _run_streamed_cmd(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "iex (irm https://hermes-agent.nousresearch.com/install.ps1)"],
            log_cb=log_cb,
            pct_cb=pct_cb,
            label="Hermes Win",
        )

    if engine_id == "opensky":
        os_dir = root / "engines" / "opensky"
        os_dir.parent.mkdir(parents=True, exist_ok=True)
        no_win_flag = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if (os_dir / ".git").exists():
            _emit_progress(pct_cb, 15, "比對 saadkamal/opensky 遠端版本...")
            fetch_ok, fetch_msg = _run_streamed_cmd(
                ["git", "-C", str(os_dir), "fetch", "--tags", "origin"],
                log_cb=log_cb,
                pct_cb=None,
                label="OpenSky Fetch",
            )
            if not fetch_ok:
                return False, f"❌ [OpenSky] 無法自遠端檢查更新：{fetch_msg}"
            try:
                loc_proc = subprocess.run(
                    ["git", "-C", str(os_dir), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=no_win_flag,
                )
                rem_proc = subprocess.run(
                    ["git", "-C", str(os_dir), "rev-parse", "@{u}"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=no_win_flag,
                )
                loc_sha = (loc_proc.stdout or "").strip() if loc_proc.returncode == 0 else ""
                rem_sha = (rem_proc.stdout or "").strip() if rem_proc.returncode == 0 else ""
            except Exception:
                loc_sha, rem_sha = "", ""
            if loc_sha and rem_sha and loc_sha == rem_sha:
                _emit_progress(pct_cb, 100, f"已是最新版 ({loc_sha[:7]})")
                return True, f"✅ [OpenSky] 已是最新提交 ({loc_sha[:7]})，無須重複更新。"
            _emit_progress(pct_cb, 45, "發現新版，執行 git pull --ff-only...")
            ok, msg = _run_streamed_cmd(
                ["git", "-C", str(os_dir), "pull", "--ff-only"],
                log_cb=log_cb,
                pct_cb=pct_cb,
                label="OpenSky Pull",
            )
            return ok, msg
        if os_dir.exists() and not any(os_dir.iterdir()):
            try:
                os_dir.rmdir()
            except OSError:
                pass
        _emit_progress(pct_cb, 20, "從 GitHub 官方倉下載 saadkamal/opensky...")
        ok, msg = _run_streamed_cmd(
            ["git", "clone", "--depth", "1", "https://github.com/saadkamal/opensky.git", str(os_dir)],
            log_cb=log_cb,
            pct_cb=None,
            label="OpenSky Clone",
        )
        if not ok:
            return ok, msg
        npm_exe = shutil.which("npm") or shutil.which("npm.cmd")
        if npm_exe and (os_dir / "package.json").is_file():
            _emit_progress(pct_cb, 65, "安裝 OpenSky Node 依賴 (npm install)...")
            return _run_streamed_cmd(
                [npm_exe, "install"],
                cwd=os_dir,
                log_cb=log_cb,
                pct_cb=pct_cb,
                label="OpenSky npm",
            )
        _emit_progress(pct_cb, 100, "OpenSky 下載完成")
        return True, f"✅ [OpenSky] 已下載至 {os_dir}"

    if engine_id == "sd_cpp":
        from core import sd_cpp_backend as _sd_mod
        res = _sd_mod.update_sd_cpp_engine(log_cb=log_cb, pct_cb=pct_cb)
        ok = bool(res.get("ok"))
        msg = str(res.get("message") or res.get("error") or ("更新完成" if ok else "更新失敗"))
        return ok, msg

    if engine_id == "sd_cuda12":
        from core import sd_cpp_backend as _sd_mod
        return _sd_mod.install_cuda12_runtime_dlls(pct_cb=pct_cb, log_cb=log_cb)

    raise ValueError(f"不支援的引擎 ID: {engine_id}")
