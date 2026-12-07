"""Headless runner for the Blackwell-exclusive Basalt engine (jesdga95/basalt)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.hardware import get_nvidia_gpus, partition_blackwell_gpus
from core.process_manager import ManagedProcess, spawn_managed_process

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BASALT_CANDIDATES = (
    PROJECT_ROOT / "basalt" / "bin" / "basalt.exe",
    PROJECT_ROOT / "basalt" / "basalt.exe",
    Path.home() / "AppData" / "Local" / "Programs" / "Basalt" / "bin" / "basalt.exe",
    Path.home() / "AppData" / "Local" / "Programs" / "Basalt" / "basalt.exe",
    Path.home() / "AppData" / "Local" / "Basalt" / "bin" / "basalt.exe",
)


def find_basalt_cli(configured_path: Optional[str] = None) -> Optional[str]:
    """Locate Basalt CLI executable (`basalt.exe` / `basalt.cmd` / `basalt`)."""
    candidates: List[Path] = []
    if configured_path and str(configured_path).strip():
        candidates.append(Path(str(configured_path).strip()))

    env_override = os.environ.get("BASALT_CLI") or os.environ.get("BASALT_BIN")
    if env_override and env_override.strip():
        candidates.append(Path(env_override.strip()))

    for name in ("basalt.exe", "basalt.cmd", "basalt.bat", "basalt"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    candidates.extend(DEFAULT_BASALT_CANDIDATES)
    for cand in candidates:
        try:
            if cand.exists() and cand.is_file():
                return str(cand)
        except OSError:
            continue
    return None


def validate_basalt_environment(
    basalt_cmd: Optional[str],
    model_entry: Optional[Dict[str, Any]],
    *,
    gpus: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Validate Basalt CLI, model entry, and Blackwell GPU availability."""
    gpu_list = gpus if gpus is not None else get_nvidia_gpus()
    bw = partition_blackwell_gpus(gpu_list)

    if not basalt_cmd or not Path(basalt_cmd).is_file():
        return False, "找不到 Basalt CLI（basalt.exe / basalt.cmd），請先安裝 Basalt 或設定路徑。", bw

    if not model_entry or not isinstance(model_entry, dict):
        return False, "請先選取有效的 Basalt 模型 (.basalt 或 basalt*.json)。", bw

    model_path = Path(str(model_entry.get("path") or ""))
    if not model_path.exists():
        return False, f"找不到 Basalt 模型檔案：{model_path}", bw

    if not bw["supported"]:
        return False, "此引擎只支援 NVIDIA Blackwell 架構（sm_120+），目前電腦未偵測到支援的顯卡。", bw

    size_gb = float(model_entry.get("size_gb") or 0.0)
    usable_gb = float(bw.get("usable_supported_gb") or 0.0)
    if size_gb > 0 and usable_gb > 0 and size_gb > usable_gb + 24.0:
        return (
            False,
            f"可用 Blackwell 顯存僅約 {usable_gb:.1f} GB，不足以承載 {size_gb:.1f} GB 模型（已取消啟動）。",
            bw,
        )

    return True, "ok", bw


def build_basalt_serve_command(
    basalt_cmd: str,
    model_entry: Dict[str, Any],
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    gpu_indices: Optional[List[int]] = None,
) -> List[str]:
    """Build headless `basalt serve` command pinned strictly to Blackwell GPUs."""
    model_path = Path(str(model_entry["path"]))
    kind = str(model_entry.get("kind") or "basalt_file")

    if basalt_cmd.lower().endswith((".cmd", ".bat")):
        cmd = ["cmd.exe", "/c", str(basalt_cmd), "serve"]
    else:
        cmd = [str(basalt_cmd), "serve"]

    if kind == "basalt_config":
        cmd.extend(["--config", str(model_path)])
    else:
        cmd.append(str(model_path))

    cmd.extend(["--host", str(host), "--port", str(int(port))])
    if gpu_indices:
        # Expose re-indexed 0..N-1 when CUDA_VISIBLE_DEVICES restricts GPUs
        visible_map = ",".join(str(i) for i in range(len(gpu_indices)))
        cmd.extend(["--gpu", visible_map])
    return cmd


def start_basalt_server(
    cmd: List[str],
    *,
    port: int,
    model_name: str,
    blackwell_gpu_indices: List[int],
    cleanup_paths: Optional[List[Path]] = None,
    below_normal_priority: bool = False,
) -> ManagedProcess:
    """Spawn headless Basalt server pinned to Blackwell GPUs inside a Win32 Job Object."""
    env = dict(os.environ)
    if blackwell_gpu_indices:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(i)) for i in blackwell_gpu_indices)

    return spawn_managed_process(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        below_normal_priority=below_normal_priority,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        cleanup_paths=cleanup_paths,
        backend="basalt",
        port=int(port),
        model_name=str(model_name),
    )
