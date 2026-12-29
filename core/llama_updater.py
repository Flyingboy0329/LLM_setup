from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, Optional, Tuple
import zipfile

import requests


def get_local_llama_version(exe_path: Path | str) -> str:
    p = Path(exe_path)
    if not p.is_file():
        return "未安裝"
    try:
        proc = subprocess.run(
            [str(p), "--version"],
            capture_output=True,
            text=True,
            timeout=6,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        return out[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


def fetch_latest_llama_cuda_release(cuda_variant: str = "cuda-13.5-x64") -> Dict[str, Any]:
    resp = requests.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "LLM_Setup_Tool"},
        timeout=15,
    )
    resp.raise_for_status()
    releases = resp.json()
    for rel in (releases if isinstance(releases, list) else []):
        tag = str(rel.get("tag_name") or "")
        if not tag.startswith("b"):
            continue
        assets = rel.get("assets") or []
        cudart_url = ""
        for a in assets:
            aname = str(a.get("name") or "")
            if aname == f"cudart-llama-bin-win-{cuda_variant}.zip":
                cudart_url = str(a.get("browser_download_url") or "")
                break
        target_name = f"llama-{tag}-bin-win-{cuda_variant}.zip"
        for a in assets:
            if str(a.get("name") or "") == target_name:
                return {
                    "tag": tag,
                    "asset_name": target_name,
                    "url": str(a.get("browser_download_url") or ""),
                    "cudart_url": cudart_url,
                    "size_bytes": int(a.get("size") or 0),
                }
        # Fallback: any win-cuda-*-x64 zip (non-cudart)
        for a in assets:
            name = str(a.get("name") or "")
            if name.startswith("llama-") and "win-cuda-" in name and name.endswith("-x64.zip"):
                return {
                    "tag": tag,
                    "asset_name": name,
                    "url": str(a.get("browser_download_url") or ""),
                    "cudart_url": cudart_url,
                    "size_bytes": int(a.get("size") or 0),
                }
    raise RuntimeError(f"在 GitHub Releases 找不到支援 {cuda_variant} 的 llama.cpp Windows CUDA 版本")


def download_and_extract_llama_release(
    download_url: str,
    target_dir: Path | str,
    *,
    progress_cb: Optional[Callable[[str], None]] = None,
    pct_cb: Optional[Callable[[int, str], None]] = None,
) -> Tuple[bool, str]:
    dest = Path(target_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "llama_release.zip"
        if progress_cb:
            progress_cb(f"⬇ 正在下載 {download_url} ...")
        if pct_cb:
            pct_cb(5, "連線 GitHub 下載中...")
        with requests.get(download_url, stream=True, timeout=60, headers={"User-Agent": "LLM_Setup_Tool"}) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            last_pct = -10
            with zip_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int((done / total) * 100)
                        if pct_cb:
                            pct_cb(max(5, min(88, int(pct * 0.85))), f"下載中 {pct}% ({done / (1024**2):.1f}/{total / (1024**2):.1f} MB)")
                        if progress_cb and (pct >= last_pct + 10 or pct == 100):
                            last_pct = pct
                            progress_cb(f"⬇ 下載中 {pct}% ({done / (1024**2):.1f} / {total / (1024**2):.1f} MB)")

        if progress_cb:
            progress_cb("📦 正在解壓縮並更新 llama-server.exe 與 DLL ...")
        if pct_cb:
            pct_cb(92, "解壓縮執行檔與 DLL...")

        updated_count = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                base_name = os.path.basename(member.filename)
                if not base_name:
                    continue
                if base_name.lower().endswith((".exe", ".dll")) or base_name.lower().startswith("license"):
                    out_file = dest / base_name
                    with zf.open(member, "r") as src, out_file.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    updated_count += 1

    return True, f"已更新 {updated_count} 個執行檔與 DLL 至 {dest}"
