"""stable-diffusion.cpp (sd-cli.exe) image & video generation backend."""
from __future__ import annotations

import base64
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import uuid
import zipfile

from core.config_manager import PROJECT_ROOT, load_settings
from core.process_manager import ManagedProcess, spawn_managed_process, terminate_process_tree

LOCAL_ENGINE_DIR = PROJECT_ROOT / "engines" / "sd"
FALLBACK_ENGINE_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    / "LocModelData"
    / "engines"
    / "sd"
)
GALLERY_DIR = PROJECT_ROOT / "runtime" / "media_gallery"
REFS_DIR = GALLERY_DIR / "_refs"
GALLERY_INDEX = GALLERY_DIR / "gallery.json"

GITHUB_LATEST_RELEASE_URL = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
RELEASE_ASSET_TOKEN = "bin-win-cuda12-x64.zip"

MAX_REF_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
ALLOWED_REF_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_MEDIA_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".webm", ".mp4", ".avi"}
SKIP_SUFFIXES = (".part", ".meta", ".tmp", ".downloading", ".aria2", ".incomplete")
SKIP_DIR_NAMES = {"common", "loras", "lora", ".cache", "mtp", "readers", "__pycache__", "_refs"}
MODEL_EXTS = {".gguf", ".safetensors", ".ckpt", ".pt", ".pth"}

_IMAGE_MODEL_HINTS = (
    "z-image",
    "z_image",
    "flux",
    "minimax-h3-image",
    "minimax_h3_image",
    "qwen-image",
    "qwen_image",
    "sdxl",
    "sd3",
    "sd1",
    "sd-v1",
    "chroma",
    "hidream",
    "kontext",
    "pixart",
    "lumina",
    "ideogram",
)
_VIDEO_MODEL_HINTS = (
    "minimax_h3_fl2va",
    "minimax-h3-fl2va",
    "minimax_h3_video",
    "minimax-h3-video",
    "minimax-h3",
    "minimax_h3",
    "wan2",
    "wan_",
    "wan-",
    "ltxv",
    "ltx-",
    "ltx_",
    "hunyuan-video",
    "hunyuan_video",
    "cogvideo",
    "mochi",
    "skyreels",
)
_NON_DIFFUSION_HINTS = (
    "mmproj",
    "encoder",
    "umt5",
    "t5xxl",
    "clip_l",
    "clip_g",
    "ae.safetensors",
    "vae",
    "qwen3-4b",
    "qwen3vl",
    "qwen2.5-vl",
    "qwen4-",
    "gemma-",
    "llama-",
    "mistral-",
    "deepseek-",
)

_STATE_LOCK = threading.RLock()
_ACTIVE_PROC: Optional[ManagedProcess] = None
_ACTIVE_JOB_CANCELLED = False
_JOB_STATE: Dict[str, Any] = {
    "running": False,
    "id": "",
    "kind": "image",
    "progress_pct": 0,
    "status_text": "",
    "started_at": 0,
    "logs": deque(maxlen=150),
    "error": "",
}
_UPDATE_STATE: Dict[str, Any] = {
    "updating": False,
    "update_progress": 0,
    "update_msg": "",
}
_MODEL_CACHE: Dict[str, Any] = {
    "ts": 0.0,
    "models": [],
    "loras": [],
}
_MODEL_CACHE_TTL_S = 5.0


def _atomic_write_json(target: Path, payload: Any, *, indent: int = 2) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            tf.write(serialized)
            tf.flush()
            try:
                os.fsync(tf.fileno())
            except OSError:
                pass
        last_err: Optional[OSError] = None
        for attempt in range(8):
            try:
                os.replace(tmp_path, target)
                tmp_path = None
                return
            except OSError as exc:
                last_err = exc
                time.sleep(0.01 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


_EVENT_LOG_CB: Optional[Callable[[str], None]] = None

_SERVER_PROC: Optional[ManagedProcess] = None
_SERVER_STATE: Dict[str, Any] = {
    "running": False,
    "ready": False,
    "state": "offline",  # "offline" | "loading" | "ready" | "error"
    "port": 0,
    "model_id": "",
    "model_name": "",
    "gpu_target": "cuda1",
    "offload_to_cpu": False,
    "error": "",
}


def set_event_log_callback(cb: Optional[Callable[[str], None]]) -> None:
    """Register Sidecar's global push_log so Media Studio logs appear in RunPage Event Stream Log."""
    global _EVENT_LOG_CB
    _EVENT_LOG_CB = cb


def _append_log(line: str) -> None:
    clean = str(line or "").strip()
    if not clean:
        return
    with _STATE_LOCK:
        _JOB_STATE["logs"].append(clean)
    cb = _EVENT_LOG_CB
    if cb is not None:
        try:
            prefix = "" if clean.startswith(("🎨", "[SD.cpp]", "[SD ")) else "🎨 [SD.cpp] "
            cb(f"{prefix}{clean}")
        except Exception:
            pass


def _extract_engine_tag(cli_path: Path, base_dir: Path) -> str:
    parent_name = cli_path.parent.name
    if parent_name.lower().endswith("-cuda"):
        return parent_name[:-5]
    engine_json = base_dir / "engine.json"
    if engine_json.is_file():
        try:
            data = json.loads(engine_json.read_text(encoding="utf-8"))
            tag = str(data.get("tag") or "").strip()
            if tag:
                return tag
        except Exception:
            pass
    return parent_name


def _scan_dir_for_sd_cli(base_dir: Path) -> Optional[Tuple[Path, str]]:
    if not base_dir.is_dir():
        return None
    candidates: List[Path] = []
    for p in base_dir.rglob("sd-cli.exe"):
        try:
            rel_parts = {part.lower() for part in p.relative_to(base_dir).parts}
        except ValueError:
            rel_parts = {part.lower() for part in p.parts}
        if any(part.startswith(".staging-") or part == "_downloads" or part == "downloads" for part in rel_parts):
            continue
        if p.is_file():
            candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    chosen = candidates[0]
    return chosen, _extract_engine_tag(chosen, base_dir)


def find_sd_cli() -> Dict[str, Any]:
    """Detect sd-cli.exe preferring PROJECT_ROOT/engines/sd, falling back to LocModelData."""
    for base_dir, source in ((LOCAL_ENGINE_DIR, "local"), (FALLBACK_ENGINE_DIR, "fallback")):
        found = _scan_dir_for_sd_cli(base_dir)
        if found is not None:
            cli_path, tag = found
            return {
                "installed": True,
                "path": str(cli_path),
                "tag": tag,
                "source": source,
            }
    return {
        "installed": False,
        "path": "",
        "tag": "",
        "source": "",
    }


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_resolved / member.filename).resolve()
            if member_path != dest_resolved and dest_resolved not in member_path.parents:
                raise RuntimeError(f"Unsafe zip entry blocked: {member.filename}")
        zf.extractall(dest_resolved)


CUDA12_RUNTIME_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")


def _preserve_cuda12_dlls(target_dir: Path, extra_dirs: Optional[List[Path]] = None) -> None:
    """Ensure cublas/cudart CUDA 12 DLLs exist in target_dir by copying from prior local/fallback installs."""
    missing = [name for name in CUDA12_RUNTIME_DLLS if not (target_dir / name).is_file()]
    if not missing:
        return
    search_roots: List[Path] = []
    if extra_dirs:
        search_roots.extend([d for d in extra_dirs if d and d.is_dir()])
    for root in (LOCAL_ENGINE_DIR, FALLBACK_ENGINE_DIR):
        if root.is_dir():
            search_roots.append(root)
    for dll_name in missing:
        for root in search_roots:
            found = next(
                (p for p in root.rglob(dll_name) if p.is_file() and p.parent.resolve() != target_dir.resolve()),
                None,
            )
            if found is not None:
                try:
                    shutil.copy2(found, target_dir / dll_name)
                except Exception:
                    pass
                break


def check_cuda12_runtime_dlls() -> Dict[str, Any]:
    """Check whether the 3 required CUDA 12 runtime DLLs exist alongside active sd-cli.exe."""
    cli = find_sd_cli()
    target_dir = Path(cli["path"]).parent if cli.get("installed") and cli.get("path") else LOCAL_ENGINE_DIR
    present = [name for name in CUDA12_RUNTIME_DLLS if (target_dir / name).is_file()]
    missing = [name for name in CUDA12_RUNTIME_DLLS if name not in present]
    return {
        "installed": bool(cli.get("installed")) and len(missing) == 0,
        "present": present,
        "missing": missing,
        "target_dir": str(target_dir),
        "version": f"{len(present)}/{len(CUDA12_RUNTIME_DLLS)} DLL" if cli.get("installed") else "請先安裝 SD.cpp",
    }


def install_cuda12_runtime_dlls(
    pct_cb: Optional[Callable[[int, str], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[bool, str]:
    """Ensure CUDA 12 runtime DLLs exist in active SD.cpp dir (local copy first, then GitHub cudart zip)."""
    def _emit(pct: int, msg: str) -> None:
        if pct_cb:
            try:
                pct_cb(pct, msg)
            except Exception:
                pass
        if log_cb:
            try:
                log_cb(f"[SD CUDA12] {msg}")
            except Exception:
                pass

    cli = find_sd_cli()
    if not cli.get("installed") or not cli.get("path"):
        _emit(0, "尚未安裝 SD.cpp")
        return False, "請先安裝 stable-diffusion.cpp，再補齊 CUDA 12 Runtime DLLs。"

    target_dir = Path(cli["path"]).parent
    st = check_cuda12_runtime_dlls()
    if st["installed"]:
        _emit(100, "3/3 DLL 已齊全")
        return True, f"✅ [SD CUDA12] 3 顆 CUDA 12 Runtime DLL 已齊全（{target_dir}）。"

    _emit(15, "搜尋本機既有 CUDA 12 DLL...")
    _preserve_cuda12_dlls(target_dir)
    st = check_cuda12_runtime_dlls()
    if st["installed"]:
        _emit(100, "已從本機快速補齊 3/3 DLL")
        return True, f"✅ [SD CUDA12] 已從本機快速補齊缺失 DLL 至 {target_dir}。"

    # Download official cudart-sd-bin-win-cu12-x64.zip from stable-diffusion.cpp release
    _emit(20, "查詢 GitHub 官方 CUDA 12 Runtime 套件...")
    tmp_zip: Optional[Path] = None
    staging_dir: Optional[Path] = None
    try:
        req = urllib.request.Request(
            GITHUB_LATEST_RELEASE_URL,
            headers={"User-Agent": "AI-Director-Studio/2.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            release = json.loads(resp.read().decode("utf-8"))
        assets = release.get("assets") or []
        asset = next(
            (a for a in assets if "cudart" in str(a.get("name") or "").lower() and "cu12" in str(a.get("name") or "").lower() and "win" in str(a.get("name") or "").lower()),
            None,
        )
        if not asset:
            return False, "GitHub 最新 Release 找不到 cudart-cu12 Windows 套件"
        dl_url = str(asset.get("browser_download_url") or "")
        asset_name = str(asset.get("name") or "cudart-cu12.zip")
        total_size = int(asset.get("size") or 0)
        dl_dir = LOCAL_ENGINE_DIR / "_downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = dl_dir / f"{asset_name}.{uuid.uuid4().hex[:8]}.part"

        _download_file_fast(
            dl_url,
            tmp_zip,
            expected_size=total_size,
            tag_label="CUDA12",
            on_progress=lambda pct, msg: _emit(pct, msg),
        )
        _emit(85, "解壓縮並安裝 CUDA 12 DLL...")
        staging_dir = LOCAL_ENGINE_DIR / f".staging-cudart-{uuid.uuid4().hex[:6]}"
        staging_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(tmp_zip, staging_dir)
        copied = 0
        for p in staging_dir.rglob("*.dll"):
            if p.is_file():
                shutil.copy2(p, target_dir / p.name)
                copied += 1
        st_after = check_cuda12_runtime_dlls()
        if st_after["installed"]:
            _emit(100, f"安裝完成 ({copied} DLL)")
            return True, f"✅ [SD CUDA12] 已下載並安裝 {copied} 顆 CUDA 12 DLL 至 {target_dir}。"
        return False, f"解壓後仍缺少：{', '.join(st_after['missing'])}"
    except Exception as exc:
        _emit(0, f"失敗：{exc}")
        return False, f"❌ [SD CUDA12] 安裝失敗：{exc}"
    finally:
        if tmp_zip and tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except Exception:
                pass
        if staging_dir and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _set_update_state(*, updating: Optional[bool] = None, progress: Optional[int] = None, msg: Optional[str] = None) -> None:
    with _STATE_LOCK:
        if updating is not None:
            _UPDATE_STATE["updating"] = bool(updating)
        if progress is not None:
            _UPDATE_STATE["update_progress"] = max(0, min(100, int(progress)))
        if msg is not None:
            _UPDATE_STATE["update_msg"] = str(msg)


def _pick_fastest_github_url(url: str) -> tuple[str, str]:
    """Race direct GitHub vs mirror for ~2.5s and return (best_url, label)."""
    from concurrent.futures import ThreadPoolExecutor

    candidates = [
        ("直連", url),
        ("gh-proxy", f"https://gh-proxy.com/{url}"),
    ]
    headers = {"User-Agent": "AI-Director-Studio/2.0", "Range": "bytes=0-1048575"}

    def _bench(item: tuple[str, str]) -> tuple[float, str, str]:
        label, cand_url = item
        t0 = time.monotonic()
        got = 0
        try:
            req = urllib.request.Request(cand_url, headers=headers)
            with urllib.request.urlopen(req, timeout=4) as resp:
                if resp.status not in (200, 206):
                    return (0.0, label, cand_url)
                while time.monotonic() - t0 < 2.2 and got < 1048576:
                    buf = resp.read(65536)
                    if not buf:
                        break
                    got += len(buf)
            dt = max(0.05, time.monotonic() - t0)
            return (got / dt, label, cand_url)
        except Exception:
            return (0.0, label, cand_url)

    with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
        results = list(pool.map(_bench, candidates))
    results.sort(key=lambda x: x[0], reverse=True)
    best_speed, best_label, best_url = results[0]
    if best_speed <= 0:
        return (url, "直連")
    return (best_url, best_label)


def _download_file_fast(
    url: str,
    dest_path: Path,
    *,
    expected_size: int = 0,
    tag_label: str = "",
    on_progress: Optional[Callable[[int, str], None]] = None,
    workers: int = 8,
) -> None:
    """Download large GitHub release assets via fastest route + 8-thread HTTP Range."""
    from concurrent.futures import ThreadPoolExecutor

    if on_progress is not None:
        on_progress(6, f"正在測速挑選最快線路 ({tag_label})…")
    chosen_url, route_label = _pick_fastest_github_url(url)

    headers = {"User-Agent": "AI-Director-Studio/2.0"}
    final_url = chosen_url
    total_size = int(expected_size or 0)
    accept_ranges = False

    # Resolve 302 redirect once and probe Range support
    try:
        probe_req = urllib.request.Request(chosen_url, headers={**headers, "Range": "bytes=0-0"})
        with urllib.request.urlopen(probe_req, timeout=25) as probe_resp:
            final_url = probe_resp.geturl() or chosen_url
            cr = probe_resp.headers.get("Content-Range") or ""
            if "/" in cr:
                try:
                    total_size = int(cr.rsplit("/", 1)[1].strip())
                except ValueError:
                    pass
            if probe_resp.status == 206 or "bytes" in (probe_resp.headers.get("Accept-Ranges") or "").lower():
                accept_ranges = True
    except Exception:
        accept_ranges = False

    t_start = time.monotonic()

    def _report(done_bytes: int, total_bytes: int, suffix: str = "") -> None:
        if on_progress is None:
            return
        elapsed = max(0.05, time.monotonic() - t_start)
        speed_mbs = (done_bytes / (1024 * 1024)) / elapsed
        mb_done = done_bytes / (1024 * 1024)
        if total_bytes > 0:
            pct = 8 + int((done_bytes / total_bytes) * 72)
            mb_all = total_bytes / (1024 * 1024)
            on_progress(
                min(80, pct),
                f"下載中 {mb_done:.1f}/{mb_all:.1f} MB · {speed_mbs:.1f} MB/s · {route_label}{suffix} ({tag_label})",
            )
        else:
            on_progress(25, f"下載中 {mb_done:.1f} MB · {speed_mbs:.1f} MB/s · {route_label} ({tag_label})")

    if accept_ranges and total_size >= 8 * 1024 * 1024:
        # Pre-allocate destination file and download in 8 parallel Range segments
        with open(dest_path, "wb") as f:
            f.truncate(total_size)

        part_count = max(2, min(workers, total_size // (4 * 1024 * 1024)))
        part_size = (total_size + part_count - 1) // part_count
        ranges = [
            (i * part_size, min(total_size - 1, (i + 1) * part_size - 1))
            for i in range(part_count)
            if i * part_size < total_size
        ]

        lock = threading.Lock()
        downloaded = [0]
        last_report = [0.0]

        def _fetch_range(bounds: tuple[int, int]) -> None:
            start, end = bounds
            cur = start
            for attempt in range(4):
                try:
                    req = urllib.request.Request(
                        final_url,
                        headers={**headers, "Range": f"bytes={cur}-{end}"},
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp, open(dest_path, "r+b") as out:
                        out.seek(cur)
                        while cur <= end:
                            chunk = resp.read(256 * 1024)
                            if not chunk:
                                break
                            remaining = end - cur + 1
                            if len(chunk) > remaining:
                                chunk = chunk[:remaining]
                            out.write(chunk)
                            cur += len(chunk)
                            with lock:
                                downloaded[0] += len(chunk)
                                now = time.monotonic()
                                if now - last_report[0] >= 0.25 or downloaded[0] >= total_size:
                                    last_report[0] = now
                                    _report(downloaded[0], total_size, f" · {len(ranges)}線")
                    if cur > end:
                        return
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(0.8 * (attempt + 1))
            if cur <= end:
                raise RuntimeError(f"分段下載未完成 ({cur}/{end})")

        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futs = [pool.submit(_fetch_range, r) for r in ranges]
            for fut in futs:
                fut.result()
        _report(total_size, total_size, f" · {len(ranges)}線")
        return

    # Single-stream fallback
    dl_req = urllib.request.Request(final_url, headers=headers)
    done = 0
    last_ts = 0.0
    with urllib.request.urlopen(dl_req, timeout=180) as resp, open(dest_path, "wb") as out:
        if total_size <= 0:
            total_size = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(512 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if now - last_ts >= 0.25 or (total_size > 0 and done >= total_size):
                last_ts = now
                _report(done, total_size)


def update_sd_cpp_engine(
    log_cb: Optional[Callable[[str], None]] = None,
    pct_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Check GitHub latest release for stable-diffusion.cpp and atomically install/update CUDA12 build."""
    def _emit(text: str, progress: Optional[int] = None) -> None:
        _set_update_state(progress=progress, msg=text)
        _append_log(f"[SD Engine] {text}")
        if pct_cb is not None and progress is not None:
            try:
                pct_cb(int(progress), text)
            except Exception:
                pass
        if log_cb is not None:
            try:
                log_cb(f"[SD.cpp] {text}")
            except Exception:
                pass

    with _STATE_LOCK:
        if _UPDATE_STATE["updating"]:
            return {"ok": False, "error": "引擎更新已在進行中"}
        _UPDATE_STATE["updating"] = True
        _UPDATE_STATE["update_progress"] = 2
        _UPDATE_STATE["update_msg"] = "正在查詢最新版本…"

    tmp_zip: Optional[Path] = None
    staging_dir: Optional[Path] = None
    try:
        current = find_sd_cli()
        current_tag = str(current.get("tag") or "").strip()

        req = urllib.request.Request(
            GITHUB_LATEST_RELEASE_URL,
            headers={
                "User-Agent": "AI-Director-Studio/2.0",
                "Accept": "application/vnd.github+json",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            release = json.loads(resp.read().decode("utf-8"))

        latest_tag = str(release.get("tag_name") or "").strip()
        if not latest_tag:
            raise RuntimeError("無法取得 GitHub release tag_name")

        if current.get("installed") and current_tag and (
            current_tag == latest_tag
            or current_tag.lower() == latest_tag.lower()
            or latest_tag.lower() in current_tag.lower()
        ):
            _emit(f"已是最新版：{current_tag}", 100)
            return {
                "ok": True,
                "updated": False,
                "tag": current_tag,
                "path": current.get("path", ""),
                "message": f"已是最新版 ({current_tag})",
            }

        assets = release.get("assets") or []
        asset = next(
            (a for a in assets if RELEASE_ASSET_TOKEN in str(a.get("name") or "").lower()),
            None,
        )
        if not asset:
            raise RuntimeError(f"最新 release ({latest_tag}) 找不到 {RELEASE_ASSET_TOKEN}")

        dl_url = str(asset.get("browser_download_url") or "")
        asset_name = str(asset.get("name") or f"sd-{latest_tag}.zip")
        total_size = int(asset.get("size") or 0)
        if not dl_url:
            raise RuntimeError("Release asset 下載網址為空")

        LOCAL_ENGINE_DIR.mkdir(parents=True, exist_ok=True)
        dl_dir = LOCAL_ENGINE_DIR / "_downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        for stale in dl_dir.glob("*.part"):
            try:
                stale.unlink()
            except Exception:
                pass
        tmp_zip = dl_dir / f"{asset_name}.{uuid.uuid4().hex[:8]}.part"

        _emit(f"正在連線 GitHub 下載 {latest_tag} ({asset_name})…", 8)
        _download_file_fast(
            dl_url,
            tmp_zip,
            expected_size=total_size,
            tag_label=latest_tag,
            on_progress=lambda pct, msg: (
                _set_update_state(progress=pct, msg=msg),
                pct_cb(pct, msg) if pct_cb else None,
            ),
        )

        _emit(f"解壓縮 {latest_tag}…", 84)
        safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "-", latest_tag).strip("-") or "latest"
        staging_dir = LOCAL_ENGINE_DIR / f".staging-{safe_tag}-{uuid.uuid4().hex[:6]}"
        staging_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(tmp_zip, staging_dir)

        # Flatten single nested folder if zip wraps everything inside one root dir
        extracted_cli = _scan_dir_for_sd_cli(staging_dir)
        if extracted_cli is None:
            raise RuntimeError("解壓後的壓縮檔中找不到 sd-cli.exe")
        cli_root = extracted_cli[0].parent

        target_dir = LOCAL_ENGINE_DIR / f"{safe_tag}-cuda"
        backup_dir: Optional[Path] = None
        if target_dir.exists():
            backup_dir = LOCAL_ENGINE_DIR / f".old-{safe_tag}-{uuid.uuid4().hex[:6]}"
            os.replace(target_dir, backup_dir)

        try:
            _emit(f"原子套用新版 {safe_tag}-cuda…", 94)
            os.replace(cli_root, target_dir)
            # Carry over CUDA 12 runtime DLLs (cublas/cudart) if the new release zip omits them
            _preserve_cuda12_dlls(target_dir, extra_dirs=[backup_dir] if backup_dir else [])
        except Exception:
            if backup_dir and backup_dir.exists() and not target_dir.exists():
                os.replace(backup_dir, target_dir)
            raise

        # Save metadata & clean up older installs inside PROJECT_ROOT/engines/sd only
        _atomic_write_json(
            LOCAL_ENGINE_DIR / "engine.json",
            {
                "tag": latest_tag,
                "variant": "cuda",
                "cli_path": str(target_dir / "sd-cli.exe"),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            },
        )
        for child in LOCAL_ENGINE_DIR.iterdir():
            if child == target_dir or child.name in ("engine.json",):
                continue
            if child.name == "_downloads":
                continue
            if child.is_dir() and (child.name.endswith("-cuda") or child.name.startswith(".old-")):
                shutil.rmtree(child, ignore_errors=True)

        _emit(f"更新完成：{latest_tag}", 100)
        return {
            "ok": True,
            "updated": True,
            "tag": latest_tag,
            "path": str(target_dir / "sd-cli.exe"),
            "message": f"已更新至 {latest_tag}",
        }
    except Exception as exc:
        _emit(f"更新失敗：{exc}", 0)
        return {"ok": False, "error": str(exc)}
    finally:
        if tmp_zip and tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass
        if staging_dir and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        _set_update_state(updating=False)


def start_engine_update(log_cb: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Start engine update in a background thread."""
    with _STATE_LOCK:
        if _UPDATE_STATE["updating"]:
            return {"ok": False, "error": "引擎更新已在進行中"}
    t = threading.Thread(target=update_sd_cpp_engine, args=(log_cb,), name="SDCppUpdater", daemon=True)
    t.start()
    return {"ok": True, "started": True}


def _collect_search_roots() -> List[Path]:
    raw_dirs: List[str] = [r"D:\AI-Models\image", r"D:\AI-Models"]
    try:
        cfg = load_settings()
        for key in ("models_dirs", "model_dirs"):
            vals = cfg.get(key)
            if isinstance(vals, list):
                raw_dirs.extend(str(v) for v in vals if v)
    except Exception:
        pass
    seen: set[str] = set()
    roots: List[Path] = []
    for d in raw_dirs:
        p = Path(d)
        try:
            key = os.path.normcase(str(p.resolve()))
        except OSError:
            key = os.path.normcase(str(p))
        if key in seen:
            continue
        seen.add(key)
        if p.is_dir():
            roots.append(p)
    return roots


def _index_common_helpers(roots: List[Path]) -> Dict[str, List[Path]]:
    """Index helper files (encoders, VAEs) from common/ directories."""
    helpers: List[Path] = []
    seen: set[str] = set()
    candidate_dirs: List[Path] = [Path(r"D:\AI-Models\image\common")]
    for root in roots:
        candidate_dirs.append(root / "common")
        candidate_dirs.append(root / "image" / "common")
        qwen_dir = root / "Qwen"
        if qwen_dir.is_dir():
            try:
                for sub in qwen_dir.iterdir():
                    if sub.is_dir():
                        candidate_dirs.append(sub)
            except OSError:
                pass
    for cdir in candidate_dirs:
        if not cdir.is_dir():
            continue
        for f in cdir.iterdir():
            if not f.is_file():
                continue
            low = f.name.lower()
            if any(low.endswith(sfx) for sfx in SKIP_SUFFIXES):
                continue
            if f.suffix.lower() not in MODEL_EXTS:
                continue
            key = os.path.normcase(str(f.resolve()))
            if key not in seen:
                seen.add(key)
                helpers.append(f)
    helpers.sort(key=lambda p: p.name.lower())
    return {"all": helpers}


def _pick_helper(helpers: List[Path], *patterns: str) -> Optional[Path]:
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for p in helpers:
            if rx.search(p.name):
                return p
    return None


def _extract_quant_label(stem: str) -> str:
    m = re.search(r"((?:UD-)?(?:IQ\d_[A-Z0-9]+|Q\d+_[A-Z0-9_]+|FP8|FP16|BF16|F16|F32))", stem, re.IGNORECASE)
    return m.group(1).upper() if m else ""


def _classify_and_pair(path: Path, helpers: List[Path], in_image_root: bool) -> Optional[Dict[str, Any]]:
    name = path.name
    low = name.lower()
    stem = path.stem
    quant = _extract_quant_label(stem)
    q_suffix = f" ({quant})" if quant else ""

    # Skip known non-diffusion auxiliary / chat LLM weights
    if any(tok in low for tok in _NON_DIFFUSION_HINTS):
        return None

    is_video = any(h in low for h in _VIDEO_MODEL_HINTS) and "image" not in low
    is_image = any(h in low for h in _IMAGE_MODEL_HINTS)

    if not is_video and not is_image:
        if not in_image_root:
            return None
        is_image = True

    llm_path: Optional[Path] = None
    vae_path: Optional[Path] = None
    audio_vae_path: Optional[Path] = None
    t5xxl_path: Optional[Path] = None
    kind = "video" if is_video else "image"
    display_name = stem
    defaults: Dict[str, Any] = {
        "width": 1024,
        "height": 1024,
        "steps": 20,
        "cfg_scale": 1.0,
        "fps": 24,
        "duration_s": 2,
        "offload_to_cpu": False,
    }

    if "z-image-turbo" in low or "z_image_turbo" in low:
        kind = "image"
        variant = " alt" if "z_image_turbo" in low else ""
        display_name = f"Z-Image Turbo{variant}{q_suffix}"
        llm_path = _pick_helper(helpers, r"^Qwen3-4B-Q4.*\.gguf$", r"^Qwen3-4B.*\.gguf$")
        vae_path = _pick_helper(helpers, r"^ae\.safetensors$")
        defaults = {
            "width": 768,
            "height": 1344,
            "steps": 4,
            "cfg_scale": 1.0,
            "fps": 0,
            "duration_s": 0,
            "offload_to_cpu": False,
        }
    elif "flux-2-klein" in low or "flux2" in low:
        kind = "image"
        display_name = f"FLUX.2 klein 4B{q_suffix}"
        llm_path = _pick_helper(helpers, r"^Qwen3-4B-Instruct.*\.gguf$", r"^Qwen3-4B.*\.gguf$")
        vae_path = _pick_helper(helpers, r"^flux2-vae\.safetensors$", r"^ae\.safetensors$")
        defaults = {
            "width": 896,
            "height": 1152,
            "steps": 4,
            "cfg_scale": 1.0,
            "fps": 0,
            "duration_s": 0,
            "offload_to_cpu": False,
        }
    elif "minimax-h3-image" in low or "minimax_h3_image" in low:
        kind = "image"
        display_name = f"MiniMax-H3-Image{q_suffix}"
        llm_path = _pick_helper(helpers, r"^qwen3vl_32b_minimax_h3.*\.gguf$")
        vae_path = _pick_helper(helpers, r"^minimax_h3_image_vae.*\.safetensors$")
        defaults = {
            "width": 1024,
            "height": 1024,
            "steps": 6,
            "cfg_scale": 1.0,
            "fps": 0,
            "duration_s": 0,
            "offload_to_cpu": True,
        }
    elif "minimax_h3_fl2va" in low or "minimax-h3" in low or "minimax_h3" in low:
        kind = "video"
        display_name = f"MiniMax-H3-Video{q_suffix}"
        llm_path = _pick_helper(helpers, r"^qwen3vl_32b_minimax_h3.*\.gguf$")
        vae_path = _pick_helper(helpers, r"^minimax_h3_video_vae.*\.safetensors$")
        audio_vae_path = _pick_helper(helpers, r"^minimax_h3_audio_vae.*\.safetensors$")
        defaults = {
            "width": 832,
            "height": 480,
            "steps": 20,
            "cfg_scale": 1.0,
            "fps": 24,
            "duration_s": 2,
            "offload_to_cpu": True,
        }
    elif "qwen-image" in low or "qwen_image" in low:
        kind = "image"
        uc = " UC" if ("-uc-" in low or "_uc_" in low or "uncensored" in low) else ""
        ver = " 2.1" if "2.1" in low else ""
        display_name = f"Qwen-Image{ver}{uc}{q_suffix}"
        llm_path = (
            _pick_helper(helpers, r"^qwen3vl.*8b.*\.(gguf|safetensors)$")
            or _pick_helper(helpers, r"^qwen2\.?5.*vl.*\.(gguf|safetensors)$")
            or (None if "2.1" in low else _pick_helper(helpers, r"^Qwen3-4B.*\.gguf$"))
        )
        if "2.1" in low:
            vae_path = _pick_helper(helpers, r"qwen[_-]?image[_-]?2\.1.*vae.*\.safetensors$")
            defaults = {
                "width": 1024,
                "height": 1024,
                "steps": 20,
                "cfg_scale": 1.0,
                "fps": 0,
                "duration_s": 0,
                "offload_to_cpu": False,
            }
        else:
            vae_path = _pick_helper(helpers, r"(qwen.*vae|wan.*2\.?1.*vae|wan.*vae).*\.safetensors$")
            defaults = {
                "width": 1024,
                "height": 1024,
                "steps": 20,
                "cfg_scale": 1.0,
                "fps": 0,
                "duration_s": 0,
                "offload_to_cpu": True,
            }
    elif "wan2" in low or "wan_" in low or "wan-" in low:
        kind = "video"
        display_name = f"Wan Video ({stem})"
        t5xxl_path = _pick_helper(helpers, r"^umt5-xxl.*\.gguf$")
        defaults = {
            "width": 832,
            "height": 480,
            "steps": 20,
            "cfg_scale": 5.0,
            "fps": 16,
            "duration_s": 2,
            "offload_to_cpu": True,
        }
    elif "ltxv" in low or "ltx-" in low or "ltx_" in low:
        kind = "video"
        display_name = f"LTX Video{q_suffix}" if not ("2.3" in low or "v23" in low) else f"LTX-2.3{q_suffix}"
        defaults = {
            "width": 768,
            "height": 512,
            "steps": 20,
            "cfg_scale": 3.0,
            "fps": 24,
            "duration_s": 2,
            "offload_to_cpu": True,
        }

    paired_files: List[str] = []
    for hp in (llm_path, vae_path, audio_vae_path, t5xxl_path):
        if hp is not None:
            paired_files.append(str(hp))

    try:
        size_bytes = path.stat().st_size
    except OSError:
        return None
    if size_bytes <= 0:
        return None

    rel_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem).strip("-").lower()
    return {
        "id": rel_id,
        "name": display_name,
        "kind": kind,
        "size_gb": round(size_bytes / (1024 ** 3), 2),
        "defaults": defaults,
        "paired_files": paired_files,
        "_path": str(path),
        "_llm": str(llm_path) if llm_path else "",
        "_vae": str(vae_path) if vae_path else "",
        "_audio_vae": str(audio_vae_path) if audio_vae_path else "",
        "_t5xxl": str(t5xxl_path) if t5xxl_path else "",
    }


def _scan_loras(roots: List[Path]) -> List[Dict[str, Any]]:
    loras: List[Dict[str, Any]] = []
    seen: set[str] = set()
    lora_dirs: List[Path] = [Path(r"D:\AI-Models\image\loras")]
    for root in roots:
        lora_dirs.append(root / "loras")
        lora_dirs.append(root / "image" / "loras")
    for ldir in lora_dirs:
        if not ldir.is_dir():
            continue
        for f in ldir.rglob("*"):
            if not f.is_file():
                continue
            low = f.name.lower()
            if any(low.endswith(sfx) for sfx in SKIP_SUFFIXES):
                continue
            if f.suffix.lower() not in {".safetensors", ".gguf", ".ckpt", ".pt"}:
                continue
            key = os.path.normcase(str(f.resolve()))
            if key in seen:
                continue
            seen.add(key)
            loras.append({
                "id": re.sub(r"[^a-zA-Z0-9._-]+", "-", f.stem).strip("-").lower(),
                "name": f.stem,
                "path": str(f),
                "size_gb": round(f.stat().st_size / (1024 ** 3), 2),
            })
    loras.sort(key=lambda x: x["name"].lower())
    return loras


def _walk_model_candidates(root: Path, max_depth: int = 3) -> List[Tuple[Path, bool]]:
    """Bounded walk returning (file_path, is_inside_image_root)."""
    results: List[Tuple[Path, bool]] = []
    root_is_image = root.name.lower() == "image"
    stack: List[Tuple[Path, int, bool]] = [(root, 0, root_is_image)]
    while stack:
        cur, depth, in_img = stack.pop()
        try:
            entries = list(cur.iterdir())
        except OSError:
            continue
        for entry in entries:
            low_name = entry.name.lower()
            if entry.is_dir():
                if depth >= max_depth:
                    continue
                if low_name in SKIP_DIR_NAMES or low_name.startswith("."):
                    continue
                stack.append((entry, depth + 1, in_img or low_name == "image"))
            elif entry.is_file():
                if any(low_name.endswith(sfx) for sfx in SKIP_SUFFIXES):
                    continue
                if entry.suffix.lower() not in MODEL_EXTS:
                    continue
                results.append((entry, in_img))
    return results


def scan_media_models(force: bool = False) -> Dict[str, Any]:
    """Scan configured model directories for SD.cpp image/video diffusion models and LoRAs."""
    now = time.monotonic()
    with _STATE_LOCK:
        if not force and _MODEL_CACHE["ts"] > 0 and (now - _MODEL_CACHE["ts"]) < _MODEL_CACHE_TTL_S:
            return {
                "models": [dict(m) for m in _MODEL_CACHE["models"]],
                "loras": [dict(l) for l in _MODEL_CACHE["loras"]],
            }

    roots = _collect_search_roots()
    helpers = _index_common_helpers(roots)["all"]
    seen_files: set[str] = set()
    models: List[Dict[str, Any]] = []
    for root in roots:
        for fpath, in_img in _walk_model_candidates(root, max_depth=3):
            try:
                norm_key = os.path.normcase(str(fpath.resolve()))
            except OSError:
                continue
            if norm_key in seen_files:
                continue
            seen_files.add(norm_key)
            entry = _classify_and_pair(fpath, helpers, in_img)
            if entry is not None:
                models.append(entry)

    # Sort: image first then video, prioritizing known hero models
    def _sort_key(m: Dict[str, Any]) -> Tuple[int, str]:
        kind_ord = 0 if m["kind"] == "image" else 1
        return (kind_ord, m["name"].lower())

    models.sort(key=_sort_key)
    loras = _scan_loras(roots)

    with _STATE_LOCK:
        _MODEL_CACHE["ts"] = time.monotonic()
        _MODEL_CACHE["models"] = models
        _MODEL_CACHE["loras"] = loras

    return {
        "models": [dict(m) for m in models],
        "loras": [dict(l) for l in loras],
    }


def _public_model_entry(m: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": m["id"],
        "name": m["name"],
        "kind": m["kind"],
        "size_gb": m["size_gb"],
        "defaults": dict(m["defaults"]),
        "paired_files": list(m["paired_files"]),
    }


def _find_model_entry(model_id: str, kind: str = "image") -> Optional[Dict[str, Any]]:
    data = scan_media_models()
    models: List[Dict[str, Any]] = data["models"]
    if not models:
        return None
    if model_id:
        low_id = str(model_id).strip().lower()
        for m in models:
            if m["id"].lower() == low_id or m["name"].lower() == low_id:
                return m
        for m in models:
            if low_id in m["id"].lower() or low_id in m["name"].lower():
                return m
    # Default selection by kind
    target_kind = "video" if kind == "video" else "image"
    kind_matches = [m for m in models if m["kind"] == target_kind]
    if target_kind == "image":
        for pref in ("z-image-turbo", "flux-2-klein", "minimax-h3-image"):
            hit = next((m for m in kind_matches if pref in m["id"]), None)
            if hit:
                return hit
    else:
        for pref in ("minimax_h3_fl2va", "minimax-h3", "ltx"):
            hit = next((m for m in kind_matches if pref in m["id"]), None)
            if hit:
                return hit
    return kind_matches[0] if kind_matches else models[0]


def _default_lora_dir() -> Optional[Path]:
    p = Path(r"D:\AI-Models\image\loras")
    if p.is_dir():
        return p
    return None


def build_command(
    model_entry: Dict[str, Any],
    params: Dict[str, Any],
    output_path: Path | str,
    *,
    init_img_path: Optional[Path | str] = None,
    end_img_path: Optional[Path | str] = None,
    sd_cli_path: Optional[Path | str] = None,
) -> List[str]:
    """Build a verified sd-cli.exe command line for image or video generation."""
    cli = str(sd_cli_path or find_sd_cli().get("path") or "sd-cli.exe")
    defaults = model_entry.get("defaults") or {}
    kind = str(params.get("kind") or model_entry.get("kind") or "image").lower()
    if kind not in ("image", "video"):
        kind = "image"

    width = int(params.get("width") or defaults.get("width") or (832 if kind == "video" else 1024))
    height = int(params.get("height") or defaults.get("height") or (480 if kind == "video" else 1024))
    steps = int(params.get("steps") or defaults.get("steps") or (20 if kind == "video" else 4))
    raw_cfg = params.get("cfg_scale")
    cfg_scale = float(raw_cfg) if raw_cfg not in (None, "", 0, 0.0) else float(defaults.get("cfg_scale") or 1.0)
    seed = int(params.get("seed")) if params.get("seed") not in (None, "") else -1
    if seed < 0:
        seed = random.randint(1, 2_147_483_647)

    prompt = str(params.get("prompt") or "").strip()
    negative_prompt = str(params.get("negative_prompt") or "").strip()
    gpu_target = str(params.get("gpu_target") or "cuda1").strip().lower()
    raw_offload = params.get("offload_to_cpu")
    offload_to_cpu = bool(defaults.get("offload_to_cpu", False)) if raw_offload is None else bool(raw_offload)

    cmd: List[str] = [
        cli,
        "-M", "vid_gen" if kind == "video" else "img_gen",
        "--diffusion-model", str(model_entry.get("_path") or model_entry.get("path") or ""),
    ]
    if model_entry.get("_llm"):
        cmd += ["--llm", str(model_entry["_llm"])]
    if model_entry.get("_t5xxl"):
        cmd += ["--t5xxl", str(model_entry["_t5xxl"])]
    if model_entry.get("_vae"):
        cmd += ["--vae", str(model_entry["_vae"])]
    if model_entry.get("_audio_vae"):
        cmd += ["--audio-vae", str(model_entry["_audio_vae"])]

    lora_dir = params.get("lora_model_dir") or _default_lora_dir()
    if lora_dir and Path(lora_dir).is_dir():
        cmd += ["--lora-model-dir", str(lora_dir)]

    if gpu_target == "cuda1":
        cmd += ["--backend", "te=cpu,diffusion=cuda1,vae=cuda1"]
    elif gpu_target == "cuda0":
        cmd += ["--backend", "diffusion=cuda0,vae=cuda0"]
    elif gpu_target == "dual":
        cmd += [
            "--backend", "te=cpu,diffusion=cuda0&cuda1,vae=cuda0",
            "--split-mode", "layer",
            "--max-vram", "cuda0=14.5,cuda1=11",
        ]

    cmd += ["--attn-type", "off,diffusion=flash"]
    if offload_to_cpu:
        cmd += ["--offload-to-cpu"]

    cmd += [
        "-p", prompt,
        "-W", str(max(64, width)),
        "-H", str(max(64, height)),
        "--steps", str(max(1, steps)),
        "--cfg-scale", str(cfg_scale),
        "-s", str(seed),
    ]
    if negative_prompt:
        cmd += ["-n", negative_prompt]

    if kind == "video":
        fps = max(1, int(params.get("fps") or defaults.get("fps") or 24))
        duration_s = float(params.get("duration_s") or defaults.get("duration_s") or 2.0)
        video_frames = max(1, int(params.get("video_frames") or round(fps * duration_s)))
        cmd += ["--video-frames", str(video_frames), "--fps", str(fps)]

    if init_img_path:
        cmd += ["-i", str(init_img_path)]
    if end_img_path:
        cmd += ["--end-img", str(end_img_path)]

    cmd += ["-o", str(output_path)]
    return cmd


def _sniff_image_ext(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return None


def _save_ref_image_b64(b64_data: str, prefix: str) -> Path:
    raw = str(b64_data or "").strip()
    if "," in raw and raw.lower().startswith("data:"):
        header, raw = raw.split(",", 1)
        if "image/" not in header.lower():
            raise ValueError("僅允許 PNG/JPG/WEBP 圖片格式")
    try:
        decoded = base64.b64decode(raw, validate=False)
    except Exception as exc:
        raise ValueError(f"Base64 圖片解碼失敗：{exc}") from exc
    if not decoded:
        raise ValueError("參考圖片內容為空")
    if len(decoded) > MAX_REF_IMAGE_BYTES:
        raise ValueError(f"參考圖片超過大小上限（最大 20MB，目前 {len(decoded) / (1024 * 1024):.1f}MB）")
    ext = _sniff_image_ext(decoded)
    if ext not in ALLOWED_REF_EXTS:
        raise ValueError("僅允許 PNG / JPG / WEBP 圖片作為參考圖")
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    target = REFS_DIR / f"{prefix}_{uuid.uuid4().hex[:10]}{ext}"
    target.write_bytes(decoded)
    return target


def _load_gallery() -> List[Dict[str, Any]]:
    if not GALLERY_INDEX.is_file():
        return []
    try:
        data = json.loads(GALLERY_INDEX.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    except Exception:
        pass
    return []


def _save_gallery(items: List[Dict[str, Any]]) -> None:
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(GALLERY_INDEX, items)


def get_gallery_file_path(filename: str) -> Optional[Path]:
    """Safely resolve a single-segment gallery filename inside GALLERY_DIR (anti-traversal)."""
    name = str(filename or "").strip()
    if not name or "\x00" in name:
        return None
    if "/" in name or "\\" in name or ".." in name or ":" in name:
        return None
    if Path(name).name != name:
        return None
    if Path(name).suffix.lower() not in ALLOWED_MEDIA_EXTS:
        return None
    try:
        gallery_root = GALLERY_DIR.resolve()
        candidate = (gallery_root / name).resolve()
        if candidate.parent != gallery_root:
            return None
        if not candidate.is_file():
            return None
        return candidate
    except OSError:
        return None


def delete_gallery_item(item_id: str) -> Dict[str, Any]:
    target_id = str(item_id or "").strip()
    if not target_id:
        return {"ok": False, "error": "缺少 item id"}
    with _STATE_LOCK:
        items = _load_gallery()
        kept: List[Dict[str, Any]] = []
        removed: Optional[Dict[str, Any]] = None
        for it in items:
            if str(it.get("id") or "") == target_id:
                removed = it
            else:
                kept.append(it)
        if removed is None:
            return {"ok": False, "error": f"找不到作品：{target_id}"}
        _save_gallery(kept)
    fname = str(removed.get("filename") or "")
    fpath = get_gallery_file_path(fname)
    if fpath is not None:
        try:
            fpath.unlink()
        except OSError:
            pass
    return {"ok": True, "deleted_id": target_id}


def open_gallery_dir() -> Dict[str, Any]:
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(str(GALLERY_DIR))
    return {"ok": True, "path": str(GALLERY_DIR)}


_STEP_RATIO_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")
_PCT_RE = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\s*%")


def _parse_progress_line(line: str, current_pct: int) -> Tuple[int, Optional[str]]:
    low = line.lower()
    m_ratio = _STEP_RATIO_RE.search(line)
    if m_ratio and ("it" in low or "step" in low or "|" in line):
        done = int(m_ratio.group(1))
        total = int(m_ratio.group(2))
        if 0 < total <= 500 and 0 <= done <= total:
            pct = 15 + int((done / total) * 75)
            return max(current_pct, min(92, pct)), f"取樣中 {done}/{total}"
    m_pct = _PCT_RE.search(line)
    if m_pct:
        val = float(m_pct.group(1))
        if 0 <= val <= 100:
            return max(current_pct, min(95, int(val))), None
    if "loading model" in low or "loading diffusion" in low or "load " in low:
        return max(current_pct, 8), "正在載入模型權重…"
    if "decoding" in low or "vae decode" in low:
        return max(current_pct, 92), "VAE 解碼中…"
    if "saving" in low or "save result" in low or "wrote " in low:
        return max(current_pct, 97), "正在輸出檔案…"
    return current_pct, None


def cancel_job() -> Dict[str, Any]:
    """Cancel any currently running sd-cli.exe generation job."""
    global _ACTIVE_PROC, _ACTIVE_JOB_CANCELLED
    with _STATE_LOCK:
        proc = _ACTIVE_PROC
        _ACTIVE_JOB_CANCELLED = True
        if proc is None:
            _JOB_STATE["running"] = False
            return {"ok": True, "cancelled": False}
        _JOB_STATE["status_text"] = "正在取消任務…"
    res = terminate_process_tree(proc, graceful_timeout_s=0.5)
    with _STATE_LOCK:
        _ACTIVE_PROC = None
        _JOB_STATE["running"] = False
        _JOB_STATE["progress_pct"] = 0
        _JOB_STATE["status_text"] = "已取消"
        _append_log("🛑 使用者已取消生成任務")
    return {"ok": True, "cancelled": True, "result": res}


def _find_free_port(start_port: int = 8790, max_tries: int = 40) -> int:
    import socket
    for p in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("找不到可用的 sd-server 埠位")


def undeploy_model() -> Dict[str, Any]:
    """Stop resident sd-server.exe and free GPU VRAM."""
    global _SERVER_PROC
    with _STATE_LOCK:
        proc = _SERVER_PROC
        _SERVER_PROC = None
        was_name = str(_SERVER_STATE.get("model_name") or "")
        _SERVER_STATE.update({
            "running": False,
            "ready": False,
            "state": "offline",
            "port": 0,
            "model_id": "",
            "model_name": "",
            "error": "",
        })
    if proc is not None:
        try:
            terminate_process_tree(proc, graceful_timeout_s=2.0)
        except Exception:
            pass
        try:
            proc.close_job_handle()
        except Exception:
            pass
        _append_log(f"⏹ 已卸載常駐生圖模型：{was_name or 'sd-server'}，顯存已釋放。")
    return {"ok": True, "server": dict(_SERVER_STATE)}


def deploy_model(
    model_id: str,
    gpu_target: str = "cuda1",
    offload_to_cpu: Optional[bool] = None,
) -> Dict[str, Any]:
    """Deploy selected SD.cpp model as a resident sd-server.exe process for instant generation."""
    global _SERVER_PROC
    cli_info = find_sd_cli()
    if not cli_info.get("installed") or not cli_info.get("path"):
        return {"ok": False, "error": "尚未安裝 SD.cpp 引擎"}
    server_exe = Path(cli_info["path"]).parent / "sd-server.exe"
    if not server_exe.is_file():
        return {"ok": False, "error": f"找不到 sd-server.exe：{server_exe}"}

    model_entry = _find_model_entry(model_id, kind="")
    if model_entry is None:
        return {"ok": False, "error": "找不到指定的模型"}

    # Stop any previous resident server first
    undeploy_model()

    port = _find_free_port(8790)
    use_offload = bool(model_entry["defaults"].get("offload_to_cpu", False)) if offload_to_cpu is None else bool(offload_to_cpu)

    cmd: List[str] = [
        str(server_exe),
        "--listen-ip", "127.0.0.1",
        "--listen-port", str(port),
        "--diffusion-model", str(model_entry.get("_path") or model_entry.get("path") or ""),
        "--attn-type", "off,diffusion=flash",
    ]
    if model_entry.get("_llm"):
        cmd.extend(["--llm", str(model_entry["_llm"])])
    if model_entry.get("_t5xxl"):
        cmd.extend(["--t5xxl", str(model_entry["_t5xxl"])])
    if model_entry.get("_vae"):
        cmd.extend(["--vae", str(model_entry["_vae"])])
    if model_entry.get("_audio_vae"):
        cmd.extend(["--audio-vae", str(model_entry["_audio_vae"])])

    gt = str(gpu_target or "cuda1").strip().lower()
    if gt == "cuda1":
        if not use_offload and "qwen-image" in str(model_entry.get("id") or "").lower():
            cmd.extend(["--backend", "te=cuda1,diffusion=cuda1,vae=cuda1"])
        else:
            cmd.extend(["--backend", "te=cpu,diffusion=cuda1,vae=cuda1"])
    elif gt == "cuda0":
        cmd.extend(["--backend", "diffusion=cuda0,vae=cuda0"])
    elif gt == "dual":
        cmd.extend([
            "--backend", "te=cpu,diffusion=cuda0&cuda1,vae=cuda0",
            "--split-mode", "layer",
            "--max-vram", "cuda0=14.5,cuda1=11",
        ])

    if use_offload:
        cmd.append("--offload-to-cpu")

    try:
        proc = spawn_managed_process(
            cmd,
            cwd=server_exe.parent,
            below_normal_priority=True,
            backend="sd_server",
            port=port,
            model_name=str(model_entry["name"]),
        )
    except Exception as exc:
        err = f"啟動 sd-server 失敗：{exc}"
        _append_log(f"❌ {err}")
        return {"ok": False, "error": err}

    with _STATE_LOCK:
        _SERVER_PROC = proc
        _SERVER_STATE.update({
            "running": True,
            "ready": False,
            "state": "loading",
            "port": port,
            "model_id": str(model_entry["id"]),
            "model_name": str(model_entry["name"]),
            "gpu_target": gt,
            "offload_to_cpu": use_offload,
            "error": "",
        })

    _append_log(
        f"🚀 部署常駐模型：{model_entry['name']} (GPU={gt}, offload={use_offload}, port=:{port})"
    )

    def _drain_and_watch() -> None:
        global _SERVER_PROC
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    ln = raw.strip()
                    if ln:
                        _append_log(ln)
                        if "listening on:" in ln.lower():
                            with _STATE_LOCK:
                                if _SERVER_PROC is proc:
                                    _SERVER_STATE["ready"] = True
                                    _SERVER_STATE["state"] = "ready"
                            _append_log(f"✅ 常駐模型已就緒：{model_entry['name']} (http://127.0.0.1:{port})")
            rc = proc.wait()
        except Exception:
            rc = -1
        with _STATE_LOCK:
            if _SERVER_PROC is proc:
                _SERVER_PROC = None
                _SERVER_STATE.update({
                    "running": False,
                    "ready": False,
                    "state": "offline" if rc == 0 else "error",
                    "port": 0,
                    "error": "" if rc == 0 else f"sd-server 提前退出 (code={rc})",
                })
        if rc != 0:
            _append_log(f"⏹ 常駐 sd-server 已結束 (code={rc})")

    def _probe_ready() -> None:
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            with _STATE_LOCK:
                if _SERVER_PROC is not proc or _SERVER_STATE.get("ready"):
                    return
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/sdapi/v1/sd-models")
                with urllib.request.urlopen(req, timeout=2) as resp:
                    if resp.status == 200:
                        with _STATE_LOCK:
                            if _SERVER_PROC is proc and not _SERVER_STATE.get("ready"):
                                _SERVER_STATE["ready"] = True
                                _SERVER_STATE["state"] = "ready"
                                _append_log(f"✅ 常駐模型已就緒：{model_entry['name']} (http://127.0.0.1:{port})")
                        return
            except Exception:
                pass
            time.sleep(0.8)

    threading.Thread(target=_drain_and_watch, name="SDServerDrain", daemon=True).start()
    threading.Thread(target=_probe_ready, name="SDServerProbe", daemon=True).start()
    return {"ok": True, "server": dict(_SERVER_STATE)}


DEFAULT_RESIDENT_PORT = 8790


def _local_http_opener() -> urllib.request.OpenerDirector:
    """Bypass system HTTP proxies when talking to loopback sd-server."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_default_resident_port() -> int:
    raw = str(os.environ.get("SD_SERVER_PORT") or "").strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return DEFAULT_RESIDENT_PORT


def probe_resident_server(port: Optional[int] = None, timeout_s: float = 2.0) -> Dict[str, Any]:
    """Probe a live resident sd-server.exe on 127.0.0.1:<port> (works cross-process)."""
    target_port = int(port) if port else get_default_resident_port()
    base_url = f"http://127.0.0.1:{target_port}"
    opener = _local_http_opener()

    last_err = ""
    for endpoint in ("/sdapi/v1/sd-models", "/sdapi/v1/options", "/v1/models"):
        try:
            req = urllib.request.Request(f"{base_url}{endpoint}", method="GET")
            with opener.open(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw) if raw.strip() else None
            model_name = ""
            filename = ""
            if endpoint == "/sdapi/v1/sd-models" and isinstance(data, list) and data:
                first = data[0] if isinstance(data[0], dict) else {}
                model_name = str(first.get("model_name") or first.get("title") or "").strip()
                filename = str(first.get("filename") or "").strip()
            elif endpoint == "/sdapi/v1/options" and isinstance(data, dict):
                model_name = str(data.get("sd_model_checkpoint") or "").strip()
            elif endpoint == "/v1/models" and isinstance(data, dict):
                arr = data.get("data") or []
                if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                    model_name = str(arr[0].get("id") or "").strip()
            return {
                "online": True,
                "url": base_url,
                "port": target_port,
                "model_name": model_name,
                "filename": filename,
                "probe_endpoint": endpoint,
            }
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code} on {endpoint}"
            if exc.code == 404:
                continue
        except Exception as exc:
            last_err = str(exc)
            break

    return {
        "online": False,
        "url": base_url,
        "port": target_port,
        "model_name": "",
        "filename": "",
        "error": last_err or "connection refused",
    }


def _default_params_for_model_name(model_name: str) -> Dict[str, Any]:
    low = str(model_name or "").lower()
    if "z-image-turbo" in low or "z_image_turbo" in low:
        return {"width": 768, "height": 1344, "steps": 4, "cfg_scale": 1.0}
    if "flux-2-klein" in low or "flux2" in low:
        return {"width": 896, "height": 1152, "steps": 4, "cfg_scale": 1.0}
    if "qwen-image" in low or "qwen_image" in low:
        return {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 1.0}
    return {"width": 1024, "height": 1024, "steps": 12, "cfg_scale": 1.0}


def generate_via_resident_server(
    *,
    prompt: str,
    output_path: Path | str,
    negative_prompt: str = "",
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    seed: int = -1,
    init_image_b64: str = "",
    denoising_strength: float = 0.75,
    port: Optional[int] = None,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    """Generate an image directly via a live resident sd-server.exe HTTP API.

    Never spawns sd-cli.exe, avoiding GPU VRAM conflicts with a running server.
    """
    clean_prompt = str(prompt or "").strip()
    target_port = int(port) if port else get_default_resident_port()
    if not clean_prompt:
        return {
            "ok": False,
            "path": "",
            "filename": "",
            "size_kb": 0.0,
            "elapsed_s": 0.0,
            "server_port": target_port,
            "error": "prompt 不可為空",
        }

    probe = probe_resident_server(port=target_port, timeout_s=2.5)
    if not probe.get("online"):
        return {
            "ok": False,
            "path": "",
            "filename": "",
            "size_kb": 0.0,
            "elapsed_s": 0.0,
            "server_port": target_port,
            "error": (
                f"常駐生圖伺服器 http://127.0.0.1:{target_port} 目前離線（{probe.get('error', 'unreachable')}）。"
                f"請先在 AI Director Studio 2.0 媒體工作室部署常駐生圖模型（例如 Qwen-Image 2.1 UC on cuda1），再重試畫圖。"
            ),
        }

    model_name = str(probe.get("model_name") or "sd-server")
    defaults = _default_params_for_model_name(model_name)

    def _clamp_dim(raw: Optional[int], fallback: int) -> int:
        val = int(raw) if raw and int(raw) > 0 else fallback
        val = max(256, min(2048, val))
        return max(256, (val // 16) * 16)

    eff_width = _clamp_dim(width, int(defaults["width"]))
    eff_height = _clamp_dim(height, int(defaults["height"]))
    eff_steps = max(1, min(80, int(steps))) if steps and int(steps) > 0 else int(defaults["steps"])
    eff_cfg = float(cfg_scale) if cfg_scale is not None and float(cfg_scale) > 0 else float(defaults["cfg_scale"])
    eff_seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(1, 2_147_483_647)
    eff_neg = str(negative_prompt or "").strip()

    clean_init = str(init_image_b64 or "").strip()
    mode = "img2img" if clean_init else "txt2img"
    endpoint = "/sdapi/v1/img2img" if clean_init else "/sdapi/v1/txt2img"
    payload: Dict[str, Any] = {
        "prompt": clean_prompt,
        "negative_prompt": eff_neg,
        "width": eff_width,
        "height": eff_height,
        "steps": eff_steps,
        "cfg_scale": eff_cfg,
        "seed": eff_seed,
        "batch_size": 1,
    }
    if clean_init:
        if "," in clean_init and clean_init.lower().startswith("data:"):
            clean_init = clean_init.split(",", 1)[1]
        payload["init_images"] = [clean_init]
        payload["denoising_strength"] = max(0.05, min(1.0, float(denoising_strength)))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    opener = _local_http_opener()

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{target_port}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=max(10, int(timeout_s))) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        imgs = body.get("images") or []
        if not imgs:
            raise RuntimeError(f"sd-server {endpoint} 回傳空的 images 陣列")
        raw_b64 = str(imgs[0])
        if "," in raw_b64 and raw_b64.lower().startswith("data:"):
            raw_b64 = raw_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(raw_b64)
        sniffed_ext = _sniff_image_ext(img_bytes)
        if sniffed_ext is None:
            raise RuntimeError(f"sd-server 回傳的資料不是有效圖片格式（bytes={len(img_bytes)}）")

        if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            out = out.with_suffix(sniffed_ext)
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(out.parent),
                prefix=f".{out.name}.",
                suffix=".tmp",
                delete=False,
            ) as tf:
                tmp_path = tf.name
                tf.write(img_bytes)
                tf.flush()
                try:
                    os.fsync(tf.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, out)
            tmp_path = None
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        elapsed_s = round(time.monotonic() - started, 2)
        size_kb = round(len(img_bytes) / 1024.0, 1)
        return {
            "ok": True,
            "path": str(out),
            "filename": out.name,
            "size_kb": size_kb,
            "elapsed_s": elapsed_s,
            "server_port": target_port,
            "model_name": model_name,
            "width": eff_width,
            "height": eff_height,
            "steps": eff_steps,
            "cfg_scale": eff_cfg,
            "seed": eff_seed,
            "mode": mode,
        }
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        elapsed_s = round(time.monotonic() - started, 2)
        return {
            "ok": False,
            "path": "",
            "filename": "",
            "size_kb": 0.0,
            "elapsed_s": elapsed_s,
            "server_port": target_port,
            "model_name": model_name,
            "error": f"常駐生圖伺服器 :{target_port} ({endpoint}) 回傳 HTTP {exc.code}：{detail or exc.reason}",
        }
    except Exception as exc:
        elapsed_s = round(time.monotonic() - started, 2)
        return {
            "ok": False,
            "path": "",
            "filename": "",
            "size_kb": 0.0,
            "elapsed_s": elapsed_s,
            "server_port": target_port,
            "model_name": model_name,
            "error": f"呼叫常駐生圖伺服器 :{target_port} ({endpoint}) 失敗：{exc}",
        }


def _try_resident_image_generate(
    model_entry: Dict[str, Any],
    *,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    init_image_b64: str,
    output_path: Path,
    timeout_s: int = 300,
) -> Optional[bool]:
    """Use resident sd-server.exe HTTP API if deployed for the exact same image model."""
    with _STATE_LOCK:
        if not (_SERVER_STATE.get("running") and _SERVER_STATE.get("ready")):
            return None
        if str(_SERVER_STATE.get("model_id") or "") != str(model_entry["id"]):
            return None
        port = int(_SERVER_STATE.get("port") or 0)
    if port <= 0:
        return None

    endpoint = "/sdapi/v1/img2img" if init_image_b64 else "/sdapi/v1/txt2img"
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "seed": seed,
        "batch_size": 1,
    }
    if init_image_b64:
        clean_b64 = init_image_b64.split(",", 1)[1] if "," in init_image_b64 else init_image_b64
        payload["init_images"] = [clean_b64]
        payload["denoising_strength"] = 0.75

    _append_log(f"⚡ 命中常駐模型 (:{port})，免重載極速生成中…")
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        imgs = data.get("images") or []
        if not imgs:
            return False
        raw_b64 = str(imgs[0])
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        output_path.write_bytes(base64.b64decode(raw_b64))
        return True
    except Exception as exc:
        _append_log(f"⚠️ 常駐端點呼叫失敗，改由 sd-cli 接手：{exc}")
        return False


def _reset_running_on_early_error(msg: str) -> Dict[str, Any]:
    with _STATE_LOCK:
        _JOB_STATE.update({
            "running": False,
            "progress_pct": 0,
            "status_text": f"失敗：{msg[:80]}",
            "error": msg,
        })
        _JOB_STATE["logs"].append(f"❌ {msg}")
    return {"ok": False, "error": msg}


def _execute_job_internal(params: Dict[str, Any], *, timeout_s: int = 600) -> Dict[str, Any]:
    global _ACTIVE_PROC, _ACTIVE_JOB_CANCELLED

    prompt = str(params.get("prompt") or "").strip()
    if not prompt:
        return _reset_running_on_early_error("prompt 不可為空")

    cli_info = find_sd_cli()
    if not cli_info.get("installed"):
        return _reset_running_on_early_error("尚未安裝 sd-cli.exe，請先點擊更新引擎")

    req_kind = str(params.get("kind") or "").strip().lower()
    model_id = str(params.get("model_id") or "").strip()
    model_entry = _find_model_entry(model_id, kind=req_kind or "image")
    if model_entry is None:
        return _reset_running_on_early_error("找不到可用的影像/影片模型")

    kind = req_kind if req_kind in ("image", "video") else str(model_entry["kind"])
    defaults = model_entry["defaults"]
    width = int(params.get("width") or defaults.get("width") or (832 if kind == "video" else 1024))
    height = int(params.get("height") or defaults.get("height") or (480 if kind == "video" else 1024))
    steps = int(params.get("steps") or defaults.get("steps") or (20 if kind == "video" else 4))
    raw_cfg = params.get("cfg_scale")
    cfg_scale = float(raw_cfg) if raw_cfg not in (None, "", 0, 0.0) else float(defaults.get("cfg_scale") or 1.0)
    seed = int(params.get("seed")) if params.get("seed") not in (None, "") else -1
    if seed < 0:
        seed = random.randint(1, 2_147_483_647)
    fps = int(params.get("fps") or defaults.get("fps") or 24) if kind == "video" else 0
    duration_s = float(params.get("duration_s") or defaults.get("duration_s") or 2) if kind == "video" else 0
    negative_prompt = str(params.get("negative_prompt") or "").strip()

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    ext = ".webm" if kind == "video" else ".png"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{kind}_{timestamp}_{uuid.uuid4().hex[:6]}{ext}"
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    output_path = GALLERY_DIR / filename

    ref_files: List[Path] = []
    init_img_path: Optional[Path] = None
    end_img_path: Optional[Path] = None
    proc: Optional[ManagedProcess] = None
    started_monotonic = time.monotonic()
    started_ts = int(time.time())

    try:
        # Fast path: use resident sd-server.exe if deployed for the exact same image model
        if kind == "image" and not str(params.get("lora_name") or "").strip():
            resident_res = _try_resident_image_generate(
                model_entry,
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                init_image_b64=str(params.get("init_image_b64") or ""),
                output_path=output_path,
                timeout_s=timeout_s,
            )
            if resident_res is True and output_path.is_file():
                elapsed_s = round(time.monotonic() - started_monotonic, 1)
                item = {
                    "id": job_id,
                    "kind": kind,
                    "filename": filename,
                    "url": f"/api/media/file/{filename}",
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "model_id": str(model_entry["id"]),
                    "model_name": str(model_entry["name"]),
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "cfg_scale": cfg_scale,
                    "seed": seed,
                    "fps": fps,
                    "duration_s": duration_s,
                    "secs": elapsed_s,
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                with _STATE_LOCK:
                    items = _load_gallery()
                    items.insert(0, item)
                    _save_gallery(items)
                    _JOB_STATE.update({
                        "running": False,
                        "progress_pct": 100,
                        "status_text": f"完成 ({elapsed_s}s · 常駐極速)",
                        "error": "",
                    })
                _append_log(f"✅ 常駐極速生成完成：{filename} ({elapsed_s}s)")
                return {
                    "ok": True,
                    "filename": filename,
                    "url": item["url"],
                    "path": str(output_path),
                    "model_name": item["model_name"],
                    "secs": elapsed_s,
                    "item": item,
                }

        if params.get("init_image_b64"):
            init_img_path = _save_ref_image_b64(str(params["init_image_b64"]), "init")
            ref_files.append(init_img_path)
        if params.get("end_image_b64"):
            end_img_path = _save_ref_image_b64(str(params["end_image_b64"]), "end")
            ref_files.append(end_img_path)

        run_params = dict(params)
        run_params.update({
            "kind": kind,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "fps": fps,
            "duration_s": duration_s,
            "negative_prompt": negative_prompt,
        })
        cmd = build_command(
            model_entry,
            run_params,
            output_path,
            init_img_path=init_img_path,
            end_img_path=end_img_path,
            sd_cli_path=cli_info["path"],
        )

        with _STATE_LOCK:
            _ACTIVE_JOB_CANCELLED = False
            _JOB_STATE.update({
                "running": True,
                "id": job_id,
                "kind": kind,
                "progress_pct": 3,
                "status_text": f"啟動 {model_entry['name']}…",
                "started_at": started_ts,
                "error": "",
            })
            _JOB_STATE["logs"].clear()
            _JOB_STATE["logs"].append(f"🚀 [{job_id}] 開始生成：{model_entry['name']} ({width}x{height}, {steps} steps)")

        cli_dir = Path(cli_info["path"]).parent
        proc = spawn_managed_process(
            cmd,
            cwd=str(cli_dir),
            backend="sd.cpp",
            model_name=model_entry["name"],
            below_normal_priority=True,
        )
        with _STATE_LOCK:
            _ACTIVE_PROC = proc

        assert proc.stdout is not None
        deadline = time.monotonic() + max(10, int(timeout_s))
        timed_out = False

        for raw_line in iter(proc.stdout.readline, ""):
            if time.monotonic() > deadline:
                timed_out = True
                break
            line = raw_line.strip()
            if line:
                with _STATE_LOCK:
                    _JOB_STATE["logs"].append(line)
                    new_pct, new_status = _parse_progress_line(line, int(_JOB_STATE["progress_pct"]))
                    _JOB_STATE["progress_pct"] = new_pct
                    if new_status:
                        _JOB_STATE["status_text"] = new_status

        if timed_out:
            terminate_process_tree(proc, graceful_timeout_s=0.5)
            raise TimeoutError(f"生成逾時（超過 {timeout_s} 秒）")

        exit_code = proc.wait(timeout=10)
        with _STATE_LOCK:
            was_cancelled = _ACTIVE_JOB_CANCELLED
        if was_cancelled:
            return {"ok": False, "error": "任務已取消", "cancelled": True}
        if exit_code != 0:
            with _STATE_LOCK:
                tail = " | ".join(list(_JOB_STATE["logs"])[-4:])
            raise RuntimeError(f"sd-cli 結束碼 {exit_code}：{tail}")
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("sd-cli 執行完成，但找不到輸出成品檔")

        secs = round(time.monotonic() - started_monotonic, 2)
        item = {
            "id": uuid.uuid4().hex[:12],
            "kind": kind,
            "filename": filename,
            "url": f"/api/media/file/{filename}",
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "model_id": model_entry["id"],
            "model_name": model_entry["name"],
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "fps": fps,
            "duration_s": duration_s,
            "secs": secs,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        with _STATE_LOCK:
            items = _load_gallery()
            items.insert(0, item)
            _save_gallery(items)
            _JOB_STATE.update({
                "running": False,
                "progress_pct": 100,
                "status_text": f"完成 ({secs}s)",
                "error": "",
            })
            _JOB_STATE["logs"].append(f"✅ 完成：{filename} ({secs}s)")

        return {
            "ok": True,
            "filename": filename,
            "url": item["url"],
            "path": str(output_path),
            "model_name": model_entry["name"],
            "secs": secs,
            "item": item,
        }
    except Exception as exc:
        err_msg = str(exc)
        with _STATE_LOCK:
            _JOB_STATE.update({
                "running": False,
                "progress_pct": 0,
                "status_text": f"失敗：{err_msg[:80]}",
                "error": err_msg,
            })
            _JOB_STATE["logs"].append(f"❌ 失敗：{err_msg}")
        return {"ok": False, "error": err_msg}
    finally:
        if proc is not None:
            try:
                proc.close_job_handle()
            except Exception:
                pass
        with _STATE_LOCK:
            if _ACTIVE_PROC is proc:
                _ACTIVE_PROC = None
        for rf in ref_files:
            try:
                if rf.exists():
                    rf.unlink()
            except OSError:
                pass


def _reserve_job_slot() -> bool:
    with _STATE_LOCK:
        if _JOB_STATE["running"] or _ACTIVE_PROC is not None:
            return False
        _JOB_STATE["running"] = True
        _JOB_STATE["progress_pct"] = 1
        _JOB_STATE["status_text"] = "準備中…"
        _JOB_STATE["error"] = ""
        return True


def start_job(params: Dict[str, Any], *, timeout_s: int = 600) -> Dict[str, Any]:
    """Start an asynchronous media generation job in a background thread."""
    if not str(params.get("prompt") or "").strip():
        return {"ok": False, "error": "prompt 不可為空"}
    if not _reserve_job_slot():
        return {"ok": False, "error": "目前已有生成任務在執行中，請稍候或先取消"}

    def _worker() -> None:
        _execute_job_internal(dict(params), timeout_s=timeout_s)

    t = threading.Thread(target=_worker, name="SDCppGenWorker", daemon=True)
    t.start()
    return {"ok": True, "started": True}


def generate_sync(params: Dict[str, Any], timeout_s: int = 600) -> Dict[str, Any]:
    """Run a media generation job synchronously (for MCP tools & Nova live chat)."""
    if not str(params.get("prompt") or "").strip():
        return {"ok": False, "error": "prompt 不可為空"}
    if not _reserve_job_slot():
        return {"ok": False, "error": "目前已有生成任務在執行中，請稍候或先取消"}
    return _execute_job_internal(dict(params), timeout_s=timeout_s)


def get_status() -> Dict[str, Any]:
    """Return full Media Studio status payload matching the frontend API contract."""
    cli_info = find_sd_cli()
    scanned = scan_media_models()
    gallery = _load_gallery()
    with _STATE_LOCK:
        engine_payload = {
            "installed": bool(cli_info.get("installed")),
            "path": str(cli_info.get("path") or ""),
            "tag": str(cli_info.get("tag") or ""),
            "updating": bool(_UPDATE_STATE["updating"]),
            "update_progress": int(_UPDATE_STATE["update_progress"]),
            "update_msg": str(_UPDATE_STATE["update_msg"]),
        }
        job_payload = {
            "running": bool(_JOB_STATE["running"]),
            "id": str(_JOB_STATE["id"]),
            "kind": str(_JOB_STATE["kind"]),
            "progress_pct": int(_JOB_STATE["progress_pct"]),
            "status_text": str(_JOB_STATE["status_text"]),
            "started_at": int(_JOB_STATE["started_at"]),
            "logs": list(_JOB_STATE["logs"]),
        }
        server_payload = dict(_SERVER_STATE)
    return {
        "ok": True,
        "engine": engine_payload,
        "server": server_payload,
        "models": [_public_model_entry(m) for m in scanned["models"]],
        "loras": list(scanned["loras"]),
        "job": job_payload,
        "gallery": gallery,
        "gallery_dir": str(GALLERY_DIR),
    }
