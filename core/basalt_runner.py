"""Headless runner for Basalt engine variants: Blackwell (jesdga95/basalt), Ada (KurrynDev13/Basalt-Ada), and Ampere (dunkman/Basalt-Ampere)."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.hardware import (
    PRIMARY_GPU_MIN_RESERVE_MB,
    SECONDARY_GPU_DEFAULT_RESERVE_MB,
    get_nvidia_gpus,
    is_blackwell_gpu,
    partition_blackwell_gpus,
    plan_multi_gpu_vram,
)
from core.process_manager import ManagedProcess, spawn_managed_process

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASALT_VARIANT_ORDER: Tuple[str, ...] = ("blackwell", "ada", "ampere")

BASALT_VARIANTS: Dict[str, Dict[str, Any]] = {
    "blackwell": {
        "id": "blackwell",
        "label": "Blackwell (RTX 50 系・原版)",
        "repo": "jesdga95/basalt",
        "engine_id": "basalt",
        "cli_setting_key": "basalt_cli_path",
        "env_keys": ("BASALT_CLI", "BASALT_BIN"),
        "default_rel_dir": Path("basalt"),
        "min_cc": 12.0,
        "max_cc": None,
        "arch_label": "Blackwell (sm_120+)",
        "efficiency": 0.88,
    },
    "ada": {
        "id": "ada",
        "label": "Ada (RTX 40 系)",
        "repo": "KurrynDev13/Basalt-Ada",
        "engine_id": "basalt_ada",
        "cli_setting_key": "basalt_ada_cli_path",
        "env_keys": ("BASALT_ADA_CLI",),
        "default_rel_dir": Path("engines") / "basalt_ada",
        "min_cc": 8.9,
        "max_cc": 12.0,
        "arch_label": "Ada Lovelace (sm_89)",
        "efficiency": 0.78,
    },
    "ampere": {
        "id": "ampere",
        "label": "Ampere (RTX 30 系)",
        "repo": "dunkman/Basalt-Ampere",
        "engine_id": "basalt_ampere",
        "cli_setting_key": "basalt_ampere_cli_path",
        "env_keys": ("BASALT_AMPERE_CLI",),
        "default_rel_dir": Path("engines") / "basalt_ampere",
        "min_cc": 8.0,
        "max_cc": 8.9,
        "arch_label": "Ampere (sm_80/86)",
        "efficiency": 0.70,
    },
}

DEFAULT_BASALT_CANDIDATES = (
    PROJECT_ROOT / "basalt" / "bin" / "basalt.exe",
    PROJECT_ROOT / "basalt" / "basalt.exe",
    Path.home() / "AppData" / "Local" / "Programs" / "Basalt" / "bin" / "basalt.exe",
    Path.home() / "AppData" / "Local" / "Programs" / "Basalt" / "basalt.exe",
    Path.home() / "AppData" / "Local" / "Basalt" / "bin" / "basalt.exe",
)

_SKIP_SEARCH_DIRS = frozenset({".venv", "venv", ".git", "__pycache__", "node_modules", "models"})


def normalize_basalt_variant(variant: Optional[str]) -> str:
    """Normalize arbitrary variant/engine-id strings to one of: blackwell, ada, ampere."""
    low = str(variant or "").strip().lower()
    if low in ("ada", "basalt_ada", "basalt-ada", "rtx40", "sm_89", "sm89"):
        return "ada"
    if low in ("ampere", "basalt_ampere", "basalt-ampere", "rtx30", "sm_80", "sm80", "sm_86", "sm86"):
        return "ampere"
    return "blackwell"


def get_basalt_variant_meta(variant: Optional[str]) -> Dict[str, Any]:
    """Return metadata dict for a normalized Basalt variant."""
    norm = normalize_basalt_variant(variant)
    return dict(BASALT_VARIANTS[norm])


def _is_gpu_for_variant(gpu: Dict[str, Any], variant: str) -> bool:
    """Match a GPU strictly to its architecture band so cross-arch GPUs are never mixed."""
    norm = normalize_basalt_variant(variant)
    cc = gpu.get("compute_cap")
    if cc is not None:
        try:
            cc_f = float(cc)
            if norm == "blackwell":
                return cc_f >= 12.0
            if norm == "ada":
                return 8.9 <= cc_f < 12.0
            return 8.0 <= cc_f < 8.9
        except (ValueError, TypeError):
            pass

    name = str(gpu.get("name") or "").lower()
    if norm == "blackwell":
        return is_blackwell_gpu(gpu)
    if norm == "ada":
        return any(tok in name for tok in ("rtx 40", "ada", "l40", "l4 ")) or name.endswith("l4")
    return any(
        tok in name
        for tok in ("rtx 30", "ampere", "a100", "a6000", "a5000", "a4000", "a40", "a30", "a10")
    )


def partition_basalt_gpus(
    gpus: List[Dict[str, Any]],
    variant: str = "blackwell",
    *,
    primary_reserve_mb: int = PRIMARY_GPU_MIN_RESERVE_MB,
    secondary_reserve_mb: int = SECONDARY_GPU_DEFAULT_RESERVE_MB,
) -> Dict[str, Any]:
    """Split detected GPUs into cards matching the selected single Basalt branch vs others."""
    norm = normalize_basalt_variant(variant)
    if norm == "blackwell":
        res = partition_blackwell_gpus(
            gpus,
            primary_reserve_mb=primary_reserve_mb,
            secondary_reserve_mb=secondary_reserve_mb,
        )
        res["variant"] = norm
        res["arch_label"] = BASALT_VARIANTS[norm]["arch_label"]
        res["min_cc"] = BASALT_VARIANTS[norm]["min_cc"]
        return res

    supported: List[Dict[str, Any]] = []
    unsupported: List[Dict[str, Any]] = []
    for pos, g in enumerate(gpus or []):
        item = dict(g)
        item.setdefault("index", pos)
        if _is_gpu_for_variant(item, norm):
            supported.append(item)
        else:
            unsupported.append(item)

    plan = plan_multi_gpu_vram(
        supported,
        primary_gpu_index=0,
        primary_reserve_mb=primary_reserve_mb,
        secondary_reserve_mb=secondary_reserve_mb,
    )
    total_supported_mb = sum(int(a["total_mb"]) for a in plan["gpu_allocations"])
    usable_supported_mb = int(plan["total_usable_mb"])
    return {
        "variant": norm,
        "arch_label": BASALT_VARIANTS[norm]["arch_label"],
        "min_cc": BASALT_VARIANTS[norm]["min_cc"],
        "supported": supported,
        "unsupported": unsupported,
        "supported_indices": [int(g["index"]) for g in supported],
        "total_supported_mb": total_supported_mb,
        "total_supported_gb": round(total_supported_mb / 1024, 2),
        "usable_supported_mb": usable_supported_mb,
        "usable_supported_gb": round(usable_supported_mb / 1024, 2),
    }


def _search_basalt_exe_in_dir(base_dir: Path, *, max_depth: int = 4) -> Optional[str]:
    """Fast bounded search for basalt.exe inside base_dir, skipping .venv/cache trees."""
    try:
        if not base_dir.is_dir():
            return None
    except OSError:
        return None

    for direct in (base_dir / "bin" / "basalt.exe", base_dir / "basalt.exe"):
        try:
            if direct.is_file():
                return str(direct)
        except OSError:
            continue

    stack: List[Tuple[Path, int]] = [(base_dir, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth >= max_depth:
            continue
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            name_low = entry.name.lower()
            try:
                if entry.is_file() and name_low == "basalt.exe":
                    return str(entry)
                if entry.is_dir() and name_low not in _SKIP_SEARCH_DIRS:
                    stack.append((entry, depth + 1))
            except OSError:
                continue
    return None


def find_basalt_cli(
    configured_path: Optional[str] = None,
    *,
    variant: str = "blackwell",
    workspace_dir: Optional[Path | str] = None,
) -> Optional[str]:
    """Locate Basalt CLI executable for the requested variant without falling back across variants."""
    norm = normalize_basalt_variant(variant)
    meta = BASALT_VARIANTS[norm]
    root = Path(workspace_dir).resolve() if workspace_dir else PROJECT_ROOT

    candidates: List[Path] = []
    if configured_path and str(configured_path).strip():
        candidates.append(Path(str(configured_path).strip()))

    for env_key in meta["env_keys"]:
        env_override = os.environ.get(env_key)
        if env_override and env_override.strip():
            candidates.append(Path(env_override.strip()))

    if norm == "blackwell":
        for name in ("basalt.exe", "basalt.cmd", "basalt.bat", "basalt"):
            found = shutil.which(name)
            if found:
                candidates.append(Path(found))
        candidates.append(root / "basalt" / "bin" / "basalt.exe")
        candidates.append(root / "basalt" / "basalt.exe")
        if root == PROJECT_ROOT:
            candidates.extend(DEFAULT_BASALT_CANDIDATES[2:])
    else:
        default_dir = root / meta["default_rel_dir"]
        candidates.append(default_dir / "bin" / "basalt.exe")
        candidates.append(default_dir / "basalt.exe")

    for cand in candidates:
        try:
            if cand.exists() and cand.is_file():
                return str(cand)
        except OSError:
            continue

    # Bounded recursive fallback within the variant's own install folder
    return _search_basalt_exe_in_dir(root / meta["default_rel_dir"])


def find_basalt_cli_for_settings(
    settings: Optional[Dict[str, Any]],
    variant: str = "blackwell",
    *,
    workspace_dir: Optional[Path | str] = None,
) -> Optional[str]:
    """Resolve Basalt CLI executable using the variant-specific settings key."""
    norm = normalize_basalt_variant(variant)
    cfg = settings if isinstance(settings, dict) else {}
    key = BASALT_VARIANTS[norm]["cli_setting_key"]
    return find_basalt_cli(cfg.get(key), variant=norm, workspace_dir=workspace_dir)


def _read_static_basalt_version(exe_path: Optional[str]) -> str:
    """Zero-subprocess version fallback when cached version string is unavailable."""
    if not exe_path:
        return "未安裝"
    try:
        p = Path(exe_path)
        for cand in (p.parent / "VERSION", p.parent.parent / "VERSION"):
            if cand.is_file():
                txt = cand.read_text(encoding="utf-8", errors="ignore").strip()
                if txt:
                    return txt[:64]
    except OSError:
        pass
    return "已安裝"


def pick_recommended_basalt_variant(gpus: Optional[List[Dict[str, Any]]]) -> str:
    """Pick the highest-architecture Basalt variant matching detected GPUs (default: blackwell)."""
    gpu_list = gpus or []
    for var in BASALT_VARIANT_ORDER:
        if partition_basalt_gpus(gpu_list, variant=var)["supported"]:
            return var
    return "blackwell"


def get_basalt_variants_info(
    settings: Optional[Dict[str, Any]] = None,
    gpus: Optional[List[Dict[str, Any]]] = None,
    *,
    workspace_dir: Optional[Path | str] = None,
    versions: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Return UI/API descriptor list for all 3 Basalt variants (zero-subprocess)."""
    cfg = settings if isinstance(settings, dict) else {}
    gpu_list = gpus if gpus is not None else get_nvidia_gpus()
    ver_map = versions if isinstance(versions, dict) else {}
    recommended = pick_recommended_basalt_variant(gpu_list)

    out: List[Dict[str, Any]] = []
    for var in BASALT_VARIANT_ORDER:
        meta = BASALT_VARIANTS[var]
        exe = find_basalt_cli_for_settings(cfg, variant=var, workspace_dir=workspace_dir)
        part = partition_basalt_gpus(gpu_list, variant=var)
        cached_ver = str(ver_map.get(meta["engine_id"]) or ver_map.get(var) or "").strip()
        if exe:
            version = cached_ver if (cached_ver and cached_ver != "未安裝") else _read_static_basalt_version(exe)
        else:
            version = "未安裝"
        out.append({
            "id": var,
            "label": meta["label"],
            "repo": meta["repo"],
            "engine_id": meta["engine_id"],
            "cli_setting_key": meta["cli_setting_key"],
            "arch_label": meta["arch_label"],
            "min_cc": meta["min_cc"],
            "installed": bool(exe),
            "exe_path": exe or str((Path(workspace_dir).resolve() if workspace_dir else PROJECT_ROOT) / meta["default_rel_dir"] / "bin" / "basalt.exe"),
            "version": version,
            "compatible_gpus": part["supported"],
            "recommended": var == recommended,
        })
    return out


def validate_basalt_environment(
    basalt_cmd: Optional[str],
    model_entry: Optional[Dict[str, Any]],
    *,
    gpus: Optional[List[Dict[str, Any]]] = None,
    variant: str = "blackwell",
) -> Tuple[bool, str, Dict[str, Any]]:
    """Validate Basalt CLI, model entry, and architecture-matched GPU availability."""
    norm = normalize_basalt_variant(variant)
    meta = BASALT_VARIANTS[norm]
    gpu_list = gpus if gpus is not None else get_nvidia_gpus()
    bw = partition_basalt_gpus(gpu_list, variant=norm)

    if not basalt_cmd or not Path(basalt_cmd).is_file():
        return (
            False,
            f"找不到 {meta['label']} 的 basalt.exe，請先至「設定 → 引擎安裝與更新中心」安裝 {meta['engine_id']} 或設定路徑。",
            bw,
        )

    if not model_entry or not isinstance(model_entry, dict):
        return False, "請先選取有效的 Basalt 模型 (.basalt 或 basalt*.json)。", bw

    model_path = Path(str(model_entry.get("path") or ""))
    if not model_path.exists():
        return False, f"找不到 Basalt 模型檔案：{model_path}", bw

    if not bw["supported"]:
        return (
            False,
            f"目前選擇的分支 {meta['label']} 需要 {meta['arch_label']} 顯卡，目前電腦未偵測到對應架構的顯卡。",
            bw,
        )

    size_gb = float(model_entry.get("size_gb") or 0.0)
    usable_gb = float(bw.get("usable_supported_gb") or 0.0)
    ram_budget_gb = 24.0
    try:
        import psutil
        ram_budget_gb = max(24.0, (psutil.virtual_memory().total / (1024 ** 3)) - 8.0)
    except Exception:
        pass
    if size_gb > 0 and usable_gb > 0 and size_gb > usable_gb + ram_budget_gb:
        return (
            False,
            f"可用 {meta['arch_label']} 顯存 ({usable_gb:.1f} GB) + 系統 RAM ({ram_budget_gb:.1f} GB) 不足以承載 {size_gb:.1f} GB 模型（已取消啟動）。",
            bw,
        )

    return True, "ok", bw


def _normalize_basalt_kv(kv_type: str) -> str:
    low = (kv_type or "").strip().lower()
    if low in ("fp16", "f16", "bf16"):
        return "fp16"
    if low in ("q4_0", "q4", "int4"):
        return "q4_0"
    if low in ("fp8", "f8"):
        return "fp8"
    return "int8"


_BASALT_MAGIC = b"BASALTMF"
_BASALT_HEADER = struct.Struct("<8sIIQBB6s32s")
_BASALT_ENTRY = struct.Struct("<64sQQ32sB15s")


def detect_basalt_has_vision(model_path: str | Path) -> bool:
    """Fast header-only check (<1ms) for whether a .basalt container includes a vision/mmproj section."""
    try:
        p = Path(str(model_path))
        if not p.is_file() or p.suffix.lower() != ".basalt":
            return False
        with p.open("rb") as f:
            hdr = f.read(_BASALT_HEADER.size)
            if len(hdr) < _BASALT_HEADER.size:
                return False
            magic, _ver, n_sections, *_ = _BASALT_HEADER.unpack(hdr)
            if magic != _BASALT_MAGIC or n_sections <= 0 or n_sections > 512:
                return False
            table = f.read(n_sections * _BASALT_ENTRY.size)
            for i in range(n_sections):
                off = i * _BASALT_ENTRY.size
                if off + _BASALT_ENTRY.size > len(table):
                    break
                raw_name = _BASALT_ENTRY.unpack_from(table, off)[0]
                name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                if name == "vision/mmproj":
                    return True
    except OSError:
        return False
    return False


def build_basalt_runtime_config(
    model_entry: Dict[str, Any],
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int = 65536,
    kv_type: str = "int8",
    n_slot: int = 2,
    gpu_indices: Optional[List[int]] = None,
    vision_mode: str = "off",
) -> Path:
    """Generate a temporary Basalt v2 JSON config so --max-context, --kv, --max-running, --vision, and --fit-max-tokens take effect."""
    model_path = Path(str(model_entry["path"]))
    alias = model_path.stem
    visible_gpu: Any = 0
    if gpu_indices and len(gpu_indices) > 1:
        visible_gpu = list(range(len(gpu_indices)))

    model_cfg: Dict[str, Any] = {
        "model": str(model_path),
        "alias": alias,
        "gpu": visible_gpu,
        "kv": _normalize_basalt_kv(kv_type),
        "max-context": max(4096, int(ctx_size or 65536)),
        "max-running": max(1, min(64, int(n_slot or 1))),
        "fit-max-tokens": True,
    }
    vm = str(vision_mode or "off").strip().lower()
    if vm in ("dynamic", "cpu") and detect_basalt_has_vision(model_path):
        model_cfg["vision"] = vm

    cfg: Dict[str, Any] = {
        "version": 2,
        "models": [model_cfg],
        "server": {
            "host": str(host),
            "port": int(port),
        },
    }
    target_dir = Path(tempfile.gettempdir()) / "ahpan_basalt_runtime"
    target_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = target_dir / f"basalt-runtime-{uuid.uuid4().hex[:12]}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg_path


def build_basalt_serve_command(
    basalt_cmd: str,
    model_entry: Dict[str, Any],
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    gpu_indices: Optional[List[int]] = None,
    runtime_config_path: Optional[Path] = None,
) -> List[str]:
    """Build headless `basalt serve` command pinned strictly to matched-arch GPUs."""
    model_path = Path(str(model_entry["path"]))
    kind = str(model_entry.get("kind") or "basalt_file")

    if basalt_cmd.lower().endswith((".cmd", ".bat")):
        cmd = ["cmd.exe", "/c", str(basalt_cmd), "serve"]
    else:
        cmd = [str(basalt_cmd), "serve"]

    if runtime_config_path is not None:
        cmd.extend(["--config", str(runtime_config_path)])
    elif kind == "basalt_config":
        cmd.extend(["--config", str(model_path), "--host", str(host), "--port", str(int(port)), "--fit-max-tokens"])
    else:
        cmd.extend(["--model", str(model_path), "--host", str(host), "--port", str(int(port)), "--fit-max-tokens"])
        if gpu_indices:
            visible_map = ",".join(str(i) for i in range(len(gpu_indices)))
            cmd.extend(["--gpu", visible_map])
    return cmd


def _resolve_basalt_cwd(cmd: List[str]) -> Path:
    """Resolve Basalt root directory (parent of bin/) so serve/ and .venv resolve cleanly."""
    exe_str = cmd[2] if (len(cmd) >= 3 and cmd[0].lower() == "cmd.exe") else (cmd[0] if cmd else "")
    if exe_str:
        p = Path(exe_str)
        if p.parent.name.lower() == "bin" and (p.parent.parent / "serve").is_dir():
            return p.parent.parent
        if (p.parent / "serve").is_dir():
            return p.parent
    return PROJECT_ROOT


def start_basalt_server(
    cmd: List[str],
    *,
    port: int,
    model_name: str,
    blackwell_gpu_indices: List[int],
    cleanup_paths: Optional[List[Path]] = None,
    below_normal_priority: bool = False,
) -> ManagedProcess:
    """Spawn headless Basalt server pinned to selected single-branch GPUs inside a Win32 Job Object."""
    env = dict(os.environ)
    if blackwell_gpu_indices:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(i)) for i in blackwell_gpu_indices)

    return spawn_managed_process(
        cmd,
        cwd=_resolve_basalt_cwd(cmd),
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
