from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class HFRepoFile:
    path: str
    size_bytes: int
    category: str  # "model_weight" | "mmproj" | "mtp" | "strata_pack" | "config" | "other"

    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024 ** 3)

    @property
    def size_text(self) -> str:
        if self.size_bytes >= 1024 ** 3:
            return f"{self.size_bytes / (1024 ** 3):.2f} GB"
        if self.size_bytes >= 1024 ** 2:
            return f"{self.size_bytes / (1024 ** 2):.1f} MB"
        if self.size_bytes >= 1024:
            return f"{self.size_bytes / 1024:.0f} KB"
        return f"{self.size_bytes} B"


_WEIGHT_EXTS = (".gguf", ".safetensors", ".bin", ".basalt", ".pt", ".strata", ".pack", ".nvfp4", ".fp4")
_MTP_STRICT_RE = re.compile(
    r"(?:^|[-_/])(mtp|dflash\d*|eagle\d+|eagle[-_](?:head|draft|spec|mtp)|draft[-_]eagle)(?:[-_.]|$)",
    re.IGNORECASE,
)
_BARE_EAGLE_RE = re.compile(r"(?:^|[-_/])eagle(?:[-_.]|$)", re.IGNORECASE)
_EAGLE_BASE_SIZE_RE = re.compile(r"(?:^|[-_/])eagle[-_]\d+(?:\.\d+)?b(?:[-_.]|$)", re.IGNORECASE)
_LORA_RE = re.compile(r"(?:^|[-_/])loras?(?:[-_.]|$)", re.IGNORECASE)


def _is_mtp_weight(lower_path: str, filename: str) -> bool:
    if "/mtp/" in lower_path or "/eagle/" in lower_path:
        return True
    if _MTP_STRICT_RE.search(filename):
        return True
    if _BARE_EAGLE_RE.search(filename):
        # Avoid misclassifying base models such as RWKV-v5-Eagle-7B or Eagle-7B
        if "rwkv" in lower_path or _EAGLE_BASE_SIZE_RE.search(filename):
            return False
        return True
    return False


def classify_hf_file(path: str) -> str:
    lower = (path or "").replace("\\", "/").lower()
    name = lower.rsplit("/", 1)[-1]
    is_weight = lower.endswith(_WEIGHT_EXTS)

    if is_weight and "mmproj" in lower:
        return "mmproj"
    if is_weight and _is_mtp_weight(lower, name):
        return "mtp"
    if is_weight and _LORA_RE.search(lower):
        return "other"
    if lower.endswith(".basalt") or name == "basalt.json":
        return "model_weight"
    if lower.endswith((".strata", ".pack")) or name == "run.json" or ".strata" in lower or "strata" in lower:
        if lower.endswith((*_WEIGHT_EXTS, ".json", ".zst", ".tar.zst")):
            return "strata_pack"
    if is_weight:
        return "model_weight"
    if lower.endswith((".json", ".txt", ".md", ".yaml", ".yml", ".model", ".tiktoken")):
        return "config"
    return "other"


def is_speed_estimable_file(category: str, path: str) -> bool:
    lower = (path or "").lower()
    name = lower.rsplit("/", 1)[-1]
    if category == "model_weight":
        return True
    if category == "strata_pack":
        return lower.endswith((*_WEIGHT_EXTS, ".zst", ".tar.zst")) or name == "run.json"
    return name in ("run.json", "basalt.json")


def search_hf_repos(
    query: str,
    *,
    limit: int = 24,
    token: Optional[str] = None,
) -> List[Dict[str, Any]]:
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    models = api.list_models(
        search=(query or "").strip() or "gguf",
        sort="downloads",
        limit=limit,
    )
    items: List[Dict[str, Any]] = []
    for m in models:
        items.append(
            {
                "id": m.id,
                "downloads": int(getattr(m, "downloads", 0) or 0),
                "likes": int(getattr(m, "likes", 0) or 0),
                "pipeline_tag": getattr(m, "pipeline_tag", "") or "text-generation",
                "tags": list(getattr(m, "tags", []) or [])[:8],
            }
        )
    return items


def fetch_hf_repo_tree(
    repo_id: str,
    *,
    revision: str = "main",
    token: Optional[str] = None,
) -> Tuple[List[HFRepoFile], Optional[Dict[str, Any]]]:
    from huggingface_hub import HfApi, hf_hub_url
    from huggingface_hub.hf_api import RepoFile
    import requests

    api = HfApi(token=token or None)
    entries = list(api.list_repo_tree(repo_id=repo_id, revision=revision, recursive=True, expand=True))

    files: List[HFRepoFile] = []
    has_config_json = False
    for entry in entries:
        if not isinstance(entry, RepoFile):
            continue
        rpath = str(getattr(entry, "path", "") or getattr(entry, "rfilename", ""))
        if not rpath:
            continue
        if rpath.lower() == "config.json":
            has_config_json = True
        size_bytes = int(getattr(entry, "size", 0) or 0)
        files.append(
            HFRepoFile(
                path=rpath,
                size_bytes=size_bytes,
                category=classify_hf_file(rpath),
            )
        )

    # Sort: weights first, then mmproj, mtp, strata_pack, config, other; largest first inside weights
    order = {"model_weight": 0, "mmproj": 1, "mtp": 2, "strata_pack": 3, "config": 4, "other": 5}
    files.sort(key=lambda f: (order.get(f.category, 9), -f.size_bytes if f.category == "model_weight" else 0, f.path.lower()))

    config_data: Optional[Dict[str, Any]] = None
    if has_config_json:
        try:
            url = hf_hub_url(repo_id=repo_id, filename="config.json", revision=revision)
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            resp = requests.get(url, headers=headers, timeout=4)
            if resp.ok:
                parsed = resp.json()
                if isinstance(parsed, dict):
                    config_data = parsed
        except Exception:
            config_data = None

    return files, config_data


def _ps_single_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def build_powershell_download_command(
    repo_id: str,
    filenames: List[str],
    dest_dir: Path | str,
    *,
    python_exe: Optional[Path | str] = None,
    token: Optional[str] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Build a background PowerShell command that downloads HF files into dest_dir."""
    py = str(python_exe or sys.executable)
    worker_script = str(Path(__file__).resolve().with_name("hf_download_worker.py"))
    target_dir = Path(dest_dir)
    repo_folder_name = repo_id.replace("/", "__")
    # Put multi-file / non-single-gguf downloads under repo subfolder, or directly in dest_dir
    download_root = str(target_dir / repo_folder_name) if len(filenames) > 1 else str(target_dir)

    ps_script = (
        "$ErrorActionPreference = 'Stop'; "
        f"& {_ps_single_quote(py)} {_ps_single_quote(worker_script)}"
    )

    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        ps_script,
    ]
    env = dict(os.environ)
    env["HF_DL_REPO"] = repo_id
    env["HF_DL_DEST"] = download_root
    env["HF_DL_FILES"] = "\n".join(filenames)
    env["PYTHONIOENCODING"] = "utf-8"
    if token:
        env["HF_TOKEN"] = token
    return cmd, env


def launch_powershell_download(
    repo_id: str,
    filenames: List[str],
    dest_dir: Path | str,
    *,
    python_exe: Optional[Path | str] = None,
    token: Optional[str] = None,
) -> subprocess.Popen[str]:
    cmd, env = build_powershell_download_command(
        repo_id=repo_id,
        filenames=filenames,
        dest_dir=dest_dir,
        python_exe=python_exe,
        token=token,
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
