"""Magnitude (NVFP4 / SSD streaming) backend discovery, Rust scanning, and CLI helpers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence

try:
    import llm_setup_rust as _rust_ext  # type: ignore
except Exception:
    _rust_ext = None

MAGNITUDE_DEFAULT_PORT = 10100
_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def find_magnitude_cli() -> Optional[str]:
    """Locate magnitude.exe on PATH or standard Windows install locations."""
    found = shutil.which("magnitude")
    if found and Path(found).is_file():
        return str(found)
    local_app = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    candidates = [
        local_app / "Programs" / "Magnitude" / "magnitude.exe",
        local_app / "Programs" / "Magnitude CLI" / "magnitude.exe",
        Path.home() / ".magnitude" / "bin" / "magnitude.exe",
        Path.home() / ".magnitude" / "bin" / "magnitude",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def get_magnitude_home() -> Path:
    return Path.home() / ".magnitude"


def _is_auxiliary_gguf(filename: str) -> bool:
    low = (filename or "").lower()
    if not low.endswith(".gguf"):
        return True
    if "mmproj" in low or "dflash" in low or low.startswith(("mtp-", "mtp_")):
        return True
    if low.endswith(("-lora.gguf", "_lora.gguf")):
        return True
    return False


def _sum_gguf_group_bytes(primary_path: Path) -> tuple[int, int]:
    """Return (total_bytes, shard_count) summing split shards like *-00001-of-00002.gguf."""
    m = _SHARD_RE.match(primary_path.name)
    if not m:
        try:
            return primary_path.stat().st_size, 1
        except OSError:
            return 0, 1
    base = m.group("base").lower()
    total = 0
    count = 0
    try:
        for sibling in primary_path.parent.glob("*.gguf"):
            sm = _SHARD_RE.match(sibling.name)
            if sm and sm.group("base").lower() == base:
                try:
                    total += sibling.stat().st_size
                    count += 1
                except OSError:
                    pass
    except OSError:
        pass
    if count == 0:
        try:
            return primary_path.stat().st_size, 1
        except OSError:
            return 0, 1
    return total, count


def get_magnitude_api_base(port: int = MAGNITUDE_DEFAULT_PORT) -> str:
    return f"http://127.0.0.1:{int(port)}/inference/v1"


def get_magnitude_api_key() -> str:
    cfg = read_magnitude_config()
    net = cfg.get("network") if isinstance(cfg.get("network"), dict) else {}
    key = str(net.get("apiKey") or "").strip()
    if net.get("requireApiKey", False):
        return key
    return key or "sk-local"


_SCAN_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "hub",
    "loras",
    "engines",
    "cache",
    ".cache",
    "tmp",
    "temp",
    "node_modules",
    ".venv",
    "venv",
}


def _iter_gguf_files_shallow(root: Path, max_depth: int = 2) -> List[Path]:
    found: List[Path] = []

    def _walk(cur: Path, depth: int) -> None:
        try:
            entries = sorted(cur.iterdir(), key=lambda x: x.name.lower())
        except OSError:
            return
        for entry in entries:
            try:
                if entry.is_file():
                    if entry.name.lower().endswith(".gguf"):
                        found.append(entry)
                elif entry.is_dir() and depth < max_depth:
                    if entry.name.lower() not in _SCAN_SKIP_DIRS and not entry.name.startswith("."):
                        _walk(entry, depth + 1)
            except OSError:
                continue

    _walk(root, 0)
    return found


def scan_magnitude_models_fast(extra_roots: Optional[Sequence[Path | str]] = None) -> List[Dict[str, Any]]:
    """
    Scan Magnitude-runnable GGUF/NVFP4 models across ~/.magnitude/config.json
    (modelsDirectory, models.paths, models.added HF hub caches) + extra_roots.
    Filters out mmproj/DFlash/MTP/LoRA auxiliary files and sums split shards accurately.
    """
    mag_cfg = read_magnitude_config()
    models_section = mag_cfg.get("models") if isinstance(mag_cfg.get("models"), dict) else {}
    drafters_map = models_section.get("drafters") if isinstance(models_section.get("drafters"), dict) else {}
    raw_hidden = models_section.get("hidden")
    hidden_set = {str(x).lower() for x in raw_hidden} if isinstance(raw_hidden, (list, tuple, set)) else set()

    results: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_ids: set[str] = set()

    def _has_drafter_for(mid: str, name: str) -> bool:
        low_id = mid.lower()
        low_name = name.lower()
        for k in drafters_map.keys():
            kl = str(k).lower()
            if kl in low_id or low_id in kl:
                return True
            parts = [p for p in re.split(r"[:/\-_]+", kl) if len(p) >= 4 and p not in ("local", "gguf", "q4", "k")]
            if parts and all(p in low_name for p in parts[:3]):
                return True
        return False

    # 1. Resolve HF models explicitly registered in ~/.magnitude/config.json -> models.added
    models_dir_str = str(mag_cfg.get("modelsDirectory") or "").strip()
    hub_candidates = []
    if models_dir_str:
        hub_candidates.append(Path(models_dir_str) / "hub")
    hub_candidates.append(get_magnitude_home() / "models" / "hub")

    added = models_section.get("added") if isinstance(models_section.get("added"), dict) else {}
    for model_id, meta in added.items():
        if not isinstance(model_id, str) or model_id.lower() in hidden_set:
            continue
        if _is_auxiliary_gguf(model_id.rsplit("/", 1)[-1]):
            continue
        if model_id.startswith("hf:"):
            parts = model_id[3:].split("/")
            if len(parts) >= 3:
                org, repo = parts[0], parts[1]
                filename = "/".join(parts[2:])
                meta_dict = meta if isinstance(meta, dict) else {}
                rev = str(meta_dict.get("revision") or "").strip()
                resolved_file: Optional[Path] = None
                for hub_dir in hub_candidates:
                    repo_dir = hub_dir / f"models--{org}--{repo}" / "snapshots"
                    if not repo_dir.is_dir():
                        continue
                    if rev and (repo_dir / rev / filename).is_file():
                        resolved_file = repo_dir / rev / filename
                        break
                    try:
                        snaps = list(repo_dir.iterdir())
                    except OSError:
                        snaps = []
                    for snap in snaps:
                        cand = snap / filename
                        if cand.is_file():
                            resolved_file = cand
                            break
                    if resolved_file:
                        break
                if resolved_file is not None:
                    sz_bytes, shards = _sum_gguf_group_bytes(resolved_file)
                    if sz_bytes <= 0:
                        continue
                    key = str(resolved_file.resolve()).lower()
                    seen_paths.add(key)
                    seen_ids.add(model_id.lower())
                    clean_base = _SHARD_RE.sub(r"\g<base>", resolved_file.name)
                    display_name = f"{org}/{clean_base}" if shards > 1 else f"{org}/{resolved_file.name}"
                    results.append({
                        "id": model_id,
                        "name": display_name,
                        "size_bytes": sz_bytes,
                        "size_gb": round(sz_bytes / (1024 ** 3), 2),
                        "shards": shards,
                        "path": str(resolved_file.resolve()),
                        "has_drafter": _has_drafter_for(model_id, display_name),
                        "source": "magnitude_hub",
                    })

    # 2. Scan direct GGUF directories from Magnitude config + extra_roots + ~/.magnitude/models
    scan_dirs: List[Path] = []
    raw_roots: List[str] = []
    if models_dir_str:
        raw_roots.append(models_dir_str)
    raw_paths = models_section.get("paths")
    if isinstance(raw_paths, (list, tuple, set)):
        for p_str in raw_paths:
            if isinstance(p_str, str) and p_str.strip():
                raw_roots.append(p_str.strip())
    for r in (extra_roots or []):
        rs = str(r).strip()
        if rs:
            raw_roots.append(rs)
    raw_roots.append(str(get_magnitude_home() / "models"))

    seen_dirs: set[str] = set()
    for r_str in raw_roots:
        rp = Path(r_str)
        if not rp.is_dir():
            continue
        dk = str(rp.resolve()).lower()
        if dk not in seen_dirs:
            seen_dirs.add(dk)
            scan_dirs.append(rp)

    for sdir in scan_dirs:
        ggufs = _iter_gguf_files_shallow(sdir, max_depth=2)
        seen_shard_bases: set[str] = set()
        for p in ggufs:
            if not p.is_file() or _is_auxiliary_gguf(p.name):
                continue
            m = _SHARD_RE.match(p.name)
            if m:
                bkey = f"{str(p.parent.resolve()).lower()}::{m.group('base').lower()}"
                if bkey in seen_shard_bases:
                    continue
                seen_shard_bases.add(bkey)
            pk = str(p.resolve()).lower()
            if pk in seen_paths:
                continue
            sz_bytes, shards = _sum_gguf_group_bytes(p)
            if sz_bytes < 50 * 1024 * 1024:
                continue
            seen_paths.add(pk)
            stem_low = p.stem.lower()
            if stem_low in hidden_set:
                continue
            mid = p.stem
            display_name = p.name
            if mid.lower() in seen_ids:
                parent_tag = p.parent.name or str(p.parent)
                mid = f"{parent_tag}/{p.stem}"
                display_name = f"{parent_tag}/{p.name}"
                suffix = 2
                while mid.lower() in seen_ids:
                    mid = f"{parent_tag}/{p.stem}#{suffix}"
                    suffix += 1
            if mid.lower() in hidden_set:
                continue
            seen_ids.add(mid.lower())
            results.append({
                "id": mid,
                "name": display_name,
                "size_bytes": sz_bytes,
                "size_gb": round(sz_bytes / (1024 ** 3), 2),
                "shards": shards,
                "path": str(p.resolve()),
                "has_drafter": _has_drafter_for(mid, display_name),
                "source": "local_gguf",
            })

    results.sort(key=lambda x: (-float(x.get("size_gb") or 0), str(x.get("name") or "").lower()))
    return results


def estimate_magnitude_tiers(
    model_size_gb: float,
    ctx_size: int,
    gpus: Sequence[Dict[str, Any]],
    *,
    n_slot: int = 1,
    kv_type: str = "q8_0",
    primary_reserve_mb: int = 1024,
    secondary_reserve_mb: int = 512,
    total_ram_gb: float = 32.0,
    available_ram_gb: float = 16.0,
    has_drafter: bool = False,
) -> Dict[str, Any]:
    """
    Three-tier VRAM / RAM / NVMe SSD placement estimator tailored for Magnitude's
    expert-streaming runtime (GPU hot cache -> RAM warm cache -> NVMe SSD cold stream).
    """
    from core.hardware import plan_multi_gpu_vram

    kv_key = str(kv_type or "q8_0").strip().lower()
    kv_gb_per_1k = {
        "fp16": 0.136, "f16": 0.136, "bf16": 0.136,
        "fp8": 0.068, "int8": 0.068, "q8_0": 0.068,
        "k8v4": 0.051, "q4_0": 0.036,
    }.get(kv_key, 0.068)

    eff_slots = max(1, int(n_slot))
    eff_ctx = max(0, int(ctx_size))
    kv_cache_gb = round((eff_ctx / 1024.0) * kv_gb_per_1k * eff_slots, 2)
    drafter_gb = 1.47 if has_drafter else 0.0
    runtime_overhead_gb = 1.10
    total_model_gb = max(0.0, float(model_size_gb))
    total_demand_gb = round(total_model_gb + kv_cache_gb + drafter_gb + runtime_overhead_gb, 2)

    vram_plan = plan_multi_gpu_vram(
        list(gpus),
        primary_gpu_index=0,
        primary_reserve_mb=primary_reserve_mb,
        secondary_reserve_mb=secondary_reserve_mb,
        model_vram_mb=int(round(total_demand_gb * 1024)),
    )
    total_usable_vram_gb = float(vram_plan.get("total_usable_gb") or 0.0)
    vram_used_gb = round(min(total_usable_vram_gb, total_demand_gb), 2)
    after_vram_gb = round(max(0.0, total_demand_gb - vram_used_gb), 2)

    # Magnitude keeps ~4 GB OS headroom in system RAM before streaming cold weights from NVMe SSD
    safe_avail_ram = max(0.0, float(available_ram_gb or 0.0))
    safe_total_ram = max(0.0, float(total_ram_gb or 0.0))
    usable_ram_gb = round(max(0.0, safe_avail_ram - 4.0), 2)
    ram_used_gb = round(min(usable_ram_gb, after_vram_gb), 2)
    ssd_stream_gb = round(max(0.0, after_vram_gb - ram_used_gb), 2)

    if total_usable_vram_gb <= 0.0 and usable_ram_gb <= 0.0 and total_demand_gb > 0.0:
        mode_tag = "insufficient_memory"
        status = "red"
    elif after_vram_gb <= 0.05:
        mode_tag = "gpu_full"
        status = "green"
    elif ssd_stream_gb <= 0.05:
        mode_tag = "vram_ram_hybrid"
        status = "green"
    else:
        mode_tag = "nvme_streaming"
        status = "yellow"

    return {
        "backend": "magnitude",
        "model_size_gb": round(total_model_gb, 2),
        "ctx_size": eff_ctx,
        "n_slot": eff_slots,
        "kv_type": kv_key,
        "kv_cache_gb": kv_cache_gb,
        "drafter_gb": drafter_gb,
        "runtime_overhead_gb": runtime_overhead_gb,
        "total_estimate_gb": total_demand_gb,
        "total_usable_gb": total_usable_vram_gb,
        "vram_used_gb": vram_used_gb,
        "ram_used_gb": ram_used_gb,
        "usable_ram_gb": usable_ram_gb,
        "total_ram_gb": round(safe_total_ram, 2),
        "ssd_stream_gb": ssd_stream_gb,
        "mode_tag": mode_tag,
        "status": status,
        **vram_plan,
    }


def validate_magnitude_environment() -> Dict[str, Any]:
    cli = find_magnitude_cli()
    issues: List[str] = []
    if not cli:
        issues.append("未偵測到 magnitude.exe（請至 設定 -> 引擎安裝中心 或 magnitude.dev 安裝）")
    return {
        "ok": len(issues) == 0,
        "cli_path": cli,
        "home_dir": str(get_magnitude_home()),
        "port": MAGNITUDE_DEFAULT_PORT,
        "issues": issues,
    }


def build_magnitude_serve_command(cli_path: str, port: Optional[int] = None) -> List[str]:
    _ = port
    return [str(cli_path), "serve"]


def build_magnitude_load_command(cli_path: str, model_id: str) -> List[str]:
    return [str(cli_path), "models", "load", str(model_id)]


def read_magnitude_config() -> Dict[str, Any]:
    cfg_path = get_magnitude_home() / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8", errors="ignore"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def query_magnitude_status(cli_path: Optional[str] = None) -> str:
    exe = cli_path or find_magnitude_cli()
    if not exe:
        return "magnitude CLI 未安裝"
    try:
        proc = subprocess.run(
            [exe, "status"],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return (proc.stdout or proc.stderr or "").strip()
    except Exception as exc:
        return f"查詢失敗: {exc}"
