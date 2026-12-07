from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "Models"

_EXCLUDED_DIR_NAMES = frozenset({
    "__pycache__",
    ".git",
    "image",
    "loras",
    "mtp",
    "models",
    "packs",
})


def resolve_models_root(
    settings: Optional[Dict[str, Any]] = None,
    default_dir: Optional[Path] = None,
) -> Path:
    """Resolve the single shared models root directory from settings or fallback."""
    if isinstance(settings, dict):
        raw = settings.get("custom_models_dir")
        if isinstance(raw, str) and raw.strip():
            return Path(raw.strip()).expanduser()
    if default_dir is not None:
        return Path(default_dir)
    return DEFAULT_MODELS_DIR


def scan_llama_models(models_root: Path | str) -> List[Path]:
    """Scan top-level regular .gguf files in models_root, excluding mmproj weights."""
    root = Path(models_root)
    if not root.exists() or not root.is_dir():
        return []

    seen: set[Path] = set()
    models: List[Path] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return []

    for entry in entries:
        try:
            if not entry.is_file():
                continue
            if entry.suffix.lower() != ".gguf":
                continue
            if entry.name.lower().startswith("mmproj"):
                continue
            resolved = entry.resolve()
            if resolved not in seen:
                seen.add(resolved)
                models.append(entry)
        except OSError:
            continue

    models.sort(key=lambda p: p.name.lower())
    return models


def _find_run_config_file(directory: Path) -> Optional[Tuple[Path, Dict[str, Any]]]:
    candidates: List[Path] = []
    try:
        for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            name_lower = entry.name.lower()
            if name_lower == "strata.json" or (
                name_lower.startswith("strata-")
                and name_lower.endswith(".json")
                and not name_lower.endswith(".shared-settings.json")
            ):
                candidates.append(entry)
    except OSError:
        return None

    for cfg_path in candidates:
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and (
            ("exe" in data and "args" in data) or "model_name" in data
        ):
            return cfg_path, data
    return None


def _is_primary_strata_file(entry: Path) -> bool:
    if not entry.is_file() or entry.suffix.lower() != ".strata":
        return False
    lower = entry.name.lower()
    return not ("vision" in lower or "engram" in lower or "-mtp" in lower)


def is_strata_model_dir(path: Path) -> Tuple[bool, str, Optional[str]]:
    """Classify whether path is a Strata-compatible model directory."""
    d = Path(path)
    if not d.exists() or not d.is_dir():
        return False, "not_dir", "Path is not an existing directory"

    if d.name.lower() in _EXCLUDED_DIR_NAMES:
        return False, "excluded", f"Excluded system/container directory: {d.name}"

    try:
        entries = list(d.iterdir())
    except OSError as exc:
        return False, "unreadable", str(exc)

    # 1. Run-config directory (strata.json or strata-*.json)
    if _find_run_config_file(d) is not None:
        return True, "run_config", None

    # 2. Strata pack directory (index.txt + (dense.bin or tokenizer/vocab.json))
    has_index = (d / "index.txt").is_file()
    has_dense = (d / "dense.bin").is_file()
    has_tok_vocab = (d / "tokenizer" / "vocab.json").is_file()
    if has_index and (has_dense or has_tok_vocab):
        return True, "pack", None

    # 3. Strata native container directory (*.strata excluding vision/engram/-mtp)
    if any(_is_primary_strata_file(e) for e in entries):
        return True, "strata_file", None

    # 4. Strata / HF safetensors directory (config.json dict + weights/pack markers)
    config_json = d / "config.json"
    if config_json.is_file():
        try:
            cfg_data = json.loads(config_json.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            cfg_data = None
        if isinstance(cfg_data, dict):
            has_weights = any(
                e.is_file()
                and (
                    e.suffix.lower() in (".safetensors", ".strata")
                    or e.name.lower() in ("model.safetensors.index.json", "dense.bin", "index.txt")
                )
                for e in entries
            )
            if has_weights:
                return True, "safetensors", None

    # Explicit rejection for GGUF-only subdirectories
    if any(e.is_file() and e.suffix.lower() == ".gguf" for e in entries):
        return False, "gguf_only", "Directory contains only .gguf files"

    return False, "unknown", "Not a recognized Strata model directory"


def _dir_size_bytes(directory: Path) -> int:
    total = 0
    try:
        for root_item in directory.iterdir():
            try:
                if root_item.is_file():
                    total += root_item.stat().st_size
                elif root_item.is_dir() and root_item.name.lower() not in (".git", "__pycache__"):
                    for sub_item in root_item.iterdir():
                        try:
                            if sub_item.is_file():
                                total += sub_item.stat().st_size
                        except OSError:
                            continue
            except OSError:
                continue
    except OSError:
        pass
    return total


def scan_strata_models(models_root: Path | str) -> List[Dict[str, Any]]:
    """Scan direct subdirs of models_root and models_root/packs for Strata models."""
    root = Path(models_root)
    if not root.exists() or not root.is_dir():
        return []

    candidate_dirs: List[Path] = []
    try:
        for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_dir():
                candidate_dirs.append(entry)
    except OSError:
        return []

    packs_dir = root / "packs"
    if packs_dir.is_dir():
        try:
            for entry in sorted(packs_dir.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_dir():
                    candidate_dirs.append(entry)
        except OSError:
            pass

    seen: set[Path] = set()
    results: List[Dict[str, Any]] = []

    for d in candidate_dirs:
        try:
            resolved = d.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)

        is_valid, kind, reason = is_strata_model_dir(d)
        if not is_valid:
            continue

        run_cfg_match = _find_run_config_file(d) if kind == "run_config" else None
        run_config_path = run_cfg_match[0] if run_cfg_match else None
        run_config_data = run_cfg_match[1] if run_cfg_match else {}

        pack_dir: Optional[Path] = d if kind == "pack" else None
        if pack_dir is None and isinstance(run_config_data.get("args"), list):
            args = run_config_data["args"]
            if "--pack" in args:
                idx = args.index("--pack")
                if idx + 1 < len(args):
                    candidate_pack = Path(str(args[idx + 1]))
                    if candidate_pack.is_dir():
                        pack_dir = candidate_pack

        tokenizer_dir: Optional[Path] = None
        if isinstance(run_config_data.get("tokenizer"), str) and run_config_data["tokenizer"].strip():
            cand_tok = Path(run_config_data["tokenizer"])
            if cand_tok.is_dir():
                tokenizer_dir = cand_tok
        if tokenizer_dir is None and (d / "tokenizer").is_dir():
            tokenizer_dir = d / "tokenizer"

        size_bytes = _dir_size_bytes(d)
        size_gb = round(size_bytes / (1024 ** 3), 2)

        launchable = kind in ("run_config", "pack", "strata_file")
        issue = None if launchable else "Raw safetensors directory requires a Strata pack or strata-*.json run config"

        model_name = str(run_config_data.get("model_name") or d.name)
        results.append({
            "id": model_name,
            "name": d.name,
            "path": str(d),
            "kind": kind,
            "run_config": str(run_config_path) if run_config_path else None,
            "pack_dir": str(pack_dir) if pack_dir else None,
            "tokenizer_dir": str(tokenizer_dir) if tokenizer_dir else None,
            "size_bytes": size_bytes,
            "size_gb": size_gb,
            "launchable": launchable,
            "issue": issue,
        })

    results.sort(key=lambda item: item["name"].lower())
    return results


def scan_basalt_models(models_root: Path | str) -> List[Dict[str, Any]]:
    """
    Scan the shared models_root for Basalt `.basalt` packs or `basalt*.json` configs.
    Isolated from `.gguf` and Strata packs.
    """
    root = Path(models_root)
    if not root.exists() or not root.is_dir():
        return []

    results: List[Dict[str, Any]] = []
    seen_paths: set[Path] = set()

    def _add_basalt_file(file_path: Path, kind: str) -> None:
        resolved = file_path.resolve()
        if resolved in seen_paths or not file_path.is_file():
            return
        seen_paths.add(resolved)
        size_bytes = file_path.stat().st_size if kind == "basalt_file" else _dir_size_bytes(file_path.parent)
        results.append({
            "id": file_path.stem,
            "name": file_path.name if kind == "basalt_file" else f"{file_path.parent.name}/{file_path.name}",
            "path": str(file_path),
            "kind": kind,
            "size_bytes": size_bytes,
            "size_gb": round(size_bytes / (1024 ** 3), 2),
            "launchable": True,
            "issue": None,
        })

    scan_dirs = [root]
    basalt_sub = root / "basalt"
    if basalt_sub.is_dir():
        scan_dirs.append(basalt_sub)

    for base in scan_dirs:
        try:
            entries = list(base.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_file():
                low = entry.name.lower()
                if low.endswith(".basalt"):
                    _add_basalt_file(entry, "basalt_file")
                elif low.startswith("basalt") and low.endswith(".json"):
                    _add_basalt_file(entry, "basalt_config")
            elif entry.is_dir() and entry.name.lower() not in _EXCLUDED_DIR_NAMES:
                basalt_files = sorted(entry.glob("*.basalt"))
                if basalt_files:
                    _add_basalt_file(basalt_files[0], "basalt_file")
                else:
                    cfg_files = sorted(entry.glob("basalt*.json"))
                    if cfg_files:
                        _add_basalt_file(cfg_files[0], "basalt_config")

    results.sort(key=lambda item: item["name"].lower())
    return results
