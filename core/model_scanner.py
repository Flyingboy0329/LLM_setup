from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import llm_setup_rust as _rust_ext  # type: ignore
except ImportError:
    _rust_ext = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "Models"

_EXCLUDED_DIR_NAMES = frozenset({
    "__pycache__",
    ".git",
    "blobs",
    "image",
    "loras",
    "mtp",
    "models",
    "packs",
    "readers",
    "snapshots",
})
_EXCLUDED_GGUF_DIR_NAMES = frozenset({
    "__pycache__",
    ".git",
    "blobs",
    "image",
    "loras",
    "mtp",
    "packs",
    "readers",
    "snapshots",
})
_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-\d{5}\.gguf$", re.IGNORECASE)
_SPLIT_SHARD_FULL_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def _is_valid_gguf_file(path: Path) -> bool:
    """Return True if path is a non-empty file starting with the GGUF magic header."""
    try:
        st = path.stat()
        if st.st_size < 4:
            return False
        with path.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def get_gguf_total_size_bytes(gguf_path: Path | str) -> int:
    """Return total byte size of a GGUF model, summing all shards if split (-00001-of-0000N)."""
    p = Path(gguf_path)
    m = _SPLIT_SHARD_FULL_RE.match(p.name)
    if not m:
        try:
            return p.stat().st_size
        except OSError:
            return 0
    base = m.group("base").lower()
    expected_total = m.group("total")
    total_bytes = 0
    found_any = False
    try:
        for sibling in p.parent.iterdir():
            if not sibling.is_file():
                continue
            sm = _SPLIT_SHARD_FULL_RE.match(sibling.name)
            if sm and sm.group("base").lower() == base and sm.group("total") == expected_total:
                try:
                    total_bytes += sibling.stat().st_size
                    found_any = True
                except OSError:
                    continue
    except OSError:
        pass
    if not found_any:
        try:
            return p.stat().st_size
        except OSError:
            return 0
    return total_bytes


def get_gguf_total_size_gb(gguf_path: Path | str) -> float:
    """Return total size in GiB of a GGUF model (summing split shards when applicable)."""
    return get_gguf_total_size_bytes(gguf_path) / (1024 ** 3)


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


def resolve_models_roots(
    settings: Optional[Dict[str, Any]] = None,
    default_dir: Optional[Path] = None,
) -> List[Path]:
    """Resolve all configured model root directories (primary custom_models_dir + models_dirs)."""
    raw_list: List[str] = []
    if isinstance(settings, dict):
        primary = settings.get("custom_models_dir")
        if isinstance(primary, str) and primary.strip():
            raw_list.append(primary.strip())
        extra = settings.get("models_dirs")
        if isinstance(extra, (list, tuple)):
            for item in extra:
                if isinstance(item, str) and item.strip():
                    raw_list.append(item.strip())
    roots: List[Path] = []
    seen: set[Path] = set()
    for raw in raw_list:
        p = Path(raw).expanduser()
        try:
            res = p.resolve()
        except OSError:
            res = p
        if res not in seen:
            seen.add(res)
            roots.append(p)
    if not roots:
        roots.append(Path(default_dir) if default_dir is not None else DEFAULT_MODELS_DIR)
    return roots


def _normalize_roots(models_root: Path | str | Sequence[Path | str]) -> List[Path]:
    if isinstance(models_root, (list, tuple, set)):
        items = [Path(r) for r in models_root]
    else:
        items = [Path(models_root)]
    out: List[Path] = []
    seen: set[Path] = set()
    for root in items:
        if not root.exists() or not root.is_dir():
            continue
        res = root.resolve()
        if res not in seen:
            seen.add(res)
            out.append(root)
    return out


def _is_non_llama_gguf(filename: str) -> bool:
    low = filename.lower()
    if (
        low.startswith("mmproj")
        or low.startswith("mtp-")
        or low.startswith("dflash")
        or "-dflash" in low
        or low.endswith(("-lora.gguf", "_lora.gguf"))
        or "-lora-" in low
    ):
        return True
    m = _SPLIT_SHARD_RE.search(low)
    if m and m.group(1) != "00001":
        return True
    return False


def _iter_gguf_dirs(
    root: Path,
    max_depth: int,
    *,
    excluded: frozenset[str] = _EXCLUDED_GGUF_DIR_NAMES,
) -> List[Path]:
    dirs: List[Path] = [root]
    frontier: List[Path] = [root]
    for _ in range(max_depth):
        next_frontier: List[Path] = []
        for cur in frontier:
            try:
                for sub in sorted(cur.iterdir(), key=lambda p: p.name.lower()):
                    if sub.is_dir() and sub.name.lower() not in excluded:
                        dirs.append(sub)
                        next_frontier.append(sub)
            except OSError:
                continue
        frontier = next_frontier
        if not frontier:
            break
    return dirs


def scan_llama_models(
    models_root: Path | str | Sequence[Path | str],
    *,
    recursive: bool = False,
    max_depth: int = 3,
) -> List[Path]:
    """Scan valid non-empty .gguf files across models_root(s), optionally recursing up to max_depth."""
    roots = _normalize_roots(models_root)
    if not roots:
        return []

    seen: set[Path] = set()
    models: List[Path] = []
    for root in roots:
        scan_dirs = _iter_gguf_dirs(root, max_depth, excluded=_EXCLUDED_GGUF_DIR_NAMES) if recursive else [root]
        for sdir in scan_dirs:
            try:
                entries = list(sdir.iterdir())
            except OSError:
                continue

            for entry in entries:
                try:
                    if not entry.is_file() or entry.suffix.lower() != ".gguf":
                        continue
                    if _is_non_llama_gguf(entry.name):
                        continue
                    if not _is_valid_gguf_file(entry):
                        continue
                    resolved = entry.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        models.append(entry)
                except OSError:
                    continue

    models.sort(key=lambda p: p.name.lower())
    return models


def scan_lora_adapters(models_root: Path | str | Sequence[Path | str]) -> List[Path]:
    """Scan LoRA GGUF adapters across models_root(s) and nested subdirectories (including loras/)."""
    roots = _normalize_roots(models_root)
    if not roots:
        return []
    lora_excluded = _EXCLUDED_GGUF_DIR_NAMES - {"loras"}
    seen: set[Path] = set()
    loras: List[Path] = []
    candidates: List[Path] = []
    for root in roots:
        for sdir in _iter_gguf_dirs(root, 3, excluded=lora_excluded):
            try:
                candidates.extend(sdir.glob("*.gguf"))
            except OSError:
                continue
    for p in candidates:
        low = p.name.lower()
        in_lora_dir = p.parent.name.lower() == "loras"
        if ("lora" in low or in_lora_dir) and "mmproj" not in low:
            if not _is_valid_gguf_file(p):
                continue
            try:
                res = p.resolve()
            except OSError:
                continue
            if res not in seen:
                seen.add(res)
                loras.append(p)
    loras.sort(key=lambda p: p.name.lower())
    return loras


def scan_mmproj_models(models_root: Path | str | Sequence[Path | str]) -> List[Path]:
    """Scan mmproj vision projector weights across models_root(s) and nested subdirectories."""
    roots = _normalize_roots(models_root)
    if not roots:
        return []
    seen: set[Path] = set()
    projs: List[Path] = []
    patterns = ("*mmproj*.gguf", "*MMPROJ*.GGUF", "*mmproj*.bin")
    candidates: List[Path] = []
    for root in roots:
        for sdir in _iter_gguf_dirs(root, 3):
            for pat in patterns:
                candidates.extend(sdir.glob(pat))
    for p in candidates:
        res = p.resolve()
        if res not in seen and p.is_file():
            seen.add(res)
            projs.append(p)
    projs.sort(key=lambda p: p.name.lower())
    return projs


def find_mtp_draft_model(model_path: Path | str) -> Optional[str]:
    """Find a matching MTP/DFlash2/draft GGUF in the model's directory, preferring DFlash2 > Q8_0 > Q4."""
    p = Path(model_path)
    parent = p.parent
    if not parent.is_dir():
        return None
    candidates = [
        f for f in parent.glob("*.gguf")
        if f.is_file()
        and f.resolve() != p.resolve()
        and ("mtp" in f.name.lower() or "dflash" in f.name.lower() or "draft" in f.name.lower())
    ]
    if not candidates:
        return None
    def _rank(f: Path) -> tuple[int, str]:
        low = f.name.lower()
        if "dflash2" in low:
            return (0, low)
        if "dflash" in low:
            return (1, low)
        if "q8_0" in low:
            return (2, low)
        if "q4" in low:
            return (3, low)
        return (4, low)
    candidates.sort(key=_rank)
    return str(candidates[0].resolve())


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
    """Compute total directory size recursively, consistently excluding .git and __pycache__."""
    total = 0
    if not directory.is_dir():
        return 0
    try:
        for dirpath, dirnames, filenames in os.walk(directory):
            dirnames[:] = [d for d in dirnames if d.lower() not in (".git", "__pycache__")]
            for fname in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, fname))
                except OSError:
                    continue
    except OSError:
        pass
    return total


def _find_strata_install_config(model_name: str) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Look up Strata's install manifest (%LOCALAPPDATA%\\Strata\\install\\strata-<name>.json) for pack weights."""
    candidates: List[Path] = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Strata" / "install" / f"strata-{model_name}.json")
    home_local = Path.home() / "AppData" / "Local" / "Strata" / "install" / f"strata-{model_name}.json"
    if home_local not in candidates:
        candidates.append(home_local)

    for cfg_path in candidates:
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, dict):
                    return cfg_path, data
            except (OSError, ValueError):
                pass
    return None


def relocate_missing_strata_path(
    raw_path: Any,
    search_roots: Sequence[Path] = (),
) -> Optional[Path]:
    """Resolve a Strata weight/asset path, auto-relocating under models_root(s) or packs/ if moved."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    p = Path(raw_path.strip())
    if p.exists():
        return p

    parent_name = p.parent.name
    leaf_name = p.name
    if not leaf_name:
        return None

    for root in search_roots:
        for base in (root, root / "packs"):
            if parent_name:
                cand = base / parent_name / leaf_name
                if cand.exists():
                    return cand
            cand_direct = base / leaf_name
            if cand_direct.exists():
                return cand_direct
    return None


def _resolve_strata_weight_breakdown(
    pack_or_model_dir: Path,
    run_config_data: Dict[str, Any],
    search_roots: Sequence[Path] = (),
) -> Tuple[int, int]:
    """
    Resolve total Strata footprint (bytes) and PLE/N-gram RAM-resident bytes
    across pack_dir + external weights referenced by strata-*.json.
    Deduplicates resolved paths so --native and --native-dense-gguf are not double-counted.
    """
    base_dir_bytes = _dir_size_bytes(pack_or_model_dir)
    if not isinstance(run_config_data, dict) or not run_config_data:
        return base_dir_bytes, 0

    try:
        base_resolved = pack_or_model_dir.resolve()
    except OSError:
        base_resolved = pack_or_model_dir

    seen_files: set[Path] = set()
    extra_bytes = 0
    ple_bytes = 0

    def _add_path(raw_path: Any, *, is_ple: bool = False) -> None:
        nonlocal extra_bytes, ple_bytes
        p = relocate_missing_strata_path(raw_path, search_roots)
        if p is None or not p.exists():
            return
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        if rp == base_resolved or base_resolved in rp.parents:
            return
        if rp in seen_files:
            return
        seen_files.add(rp)
        if p.is_file():
            try:
                sz = p.stat().st_size
                extra_bytes += sz
                if is_ple:
                    ple_bytes += sz
            except OSError:
                pass
        elif p.is_dir():
            sz = _dir_size_bytes(p)
            extra_bytes += sz
            if is_ple:
                ple_bytes += sz

    args = run_config_data.get("args")
    if isinstance(args, list):
        flag_map = {
            "--native": False,
            "--native-dense-gguf": False,
            "--ple-gguf": True,
            "--expert-profile": False,
            "--pack": False,
        }
        for i, tok in enumerate(args):
            if tok in flag_map and i + 1 < len(args):
                _add_path(args[i + 1], is_ple=flag_map[tok])

    vision = run_config_data.get("vision")
    if isinstance(vision, dict):
        _add_path(vision.get("mmproj"), is_ple=False)

    _add_path(run_config_data.get("qwen4_mtp"), is_ple=False)
    return base_dir_bytes + extra_bytes, ple_bytes


def _iter_strata_install_manifests() -> List[Tuple[Path, Dict[str, Any]]]:
    """Enumerate valid Strata install manifests from %LOCALAPPDATA%\\Strata\\install\\strata-*.json."""
    install_dirs: List[Path] = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        install_dirs.append(Path(local_app_data) / "Strata" / "install")
    home_local = Path.home() / "AppData" / "Local" / "Strata" / "install"
    if home_local not in install_dirs:
        install_dirs.append(home_local)

    seen_files: set[Path] = set()
    manifests: List[Tuple[Path, Dict[str, Any]]] = []
    for inst_dir in install_dirs:
        if not inst_dir.is_dir():
            continue
        try:
            for cfg_path in sorted(inst_dir.glob("strata-*.json"), key=lambda p: p.name.lower()):
                if not cfg_path.is_file():
                    continue
                try:
                    rp = cfg_path.resolve()
                except OSError:
                    rp = cfg_path
                if rp in seen_files:
                    continue
                seen_files.add(rp)
                try:
                    data = json.loads(cfg_path.read_text(encoding="utf-8-sig", errors="ignore"))
                except (OSError, ValueError):
                    continue
                if isinstance(data, dict) and (("exe" in data and "args" in data) or "model_name" in data):
                    manifests.append((cfg_path, data))
        except OSError:
            continue
    return manifests


def scan_strata_models(
    models_root: Path | str | Sequence[Path | str],
    *,
    include_system_strata: bool = False,
) -> List[Dict[str, Any]]:
    """Scan direct subdirs of models_root(s), packs/, and optionally Strata's install registry."""
    roots = _normalize_roots(models_root)
    if not roots and not include_system_strata:
        return []

    seen: set[Path] = set()
    results: List[Dict[str, Any]] = []

    if include_system_strata:
        for cfg_path, cfg_data in _iter_strata_install_manifests():
            args = cfg_data.get("args") if isinstance(cfg_data.get("args"), list) else []

            def _arg_val(flag: str) -> Optional[Path]:
                if flag in args:
                    idx = args.index(flag)
                    if idx + 1 < len(args) and str(args[idx + 1]).strip():
                        return Path(str(args[idx + 1]).strip())
                return None

            pack_dir = _arg_val("--pack")
            native_file = _arg_val("--native") or _arg_val("--native-dense-gguf")
            model_file = _arg_val("--model")

            has_live_pack = bool(pack_dir and pack_dir.is_dir())
            has_live_native = bool(native_file and native_file.is_file())
            has_live_model = bool(model_file and model_file.is_file())
            if not (has_live_pack or has_live_native or has_live_model):
                continue

            primary_dir = (
                pack_dir
                if has_live_pack and pack_dir is not None
                else (native_file.parent if has_live_native and native_file is not None else model_file.parent if model_file is not None else cfg_path.parent)
            )
            try:
                resolved_primary = primary_dir.resolve()
            except OSError:
                resolved_primary = primary_dir
            if resolved_primary in seen:
                continue
            seen.add(resolved_primary)

            tokenizer_dir: Optional[Path] = None
            if isinstance(cfg_data.get("tokenizer"), str) and cfg_data["tokenizer"].strip():
                cand_tok = Path(cfg_data["tokenizer"])
                if cand_tok.is_dir():
                    tokenizer_dir = cand_tok
            if tokenizer_dir is None and (primary_dir / "tokenizer").is_dir():
                tokenizer_dir = primary_dir / "tokenizer"

            size_bytes, ple_bytes = _resolve_strata_weight_breakdown(primary_dir, cfg_data, roots)
            size_gb = round(size_bytes / (1024 ** 3), 2)
            ple_size_gb = round(ple_bytes / (1024 ** 3), 2)
            model_name = str(cfg_data.get("model_name") or primary_dir.name)
            results.append({
                "id": model_name,
                "name": model_name,
                "path": str(primary_dir),
                "kind": "run_config",
                "run_config": str(cfg_path),
                "pack_dir": str(pack_dir) if has_live_pack and pack_dir is not None else None,
                "tokenizer_dir": str(tokenizer_dir) if tokenizer_dir else None,
                "size_bytes": size_bytes,
                "size_gb": size_gb,
                "ple_size_bytes": ple_bytes,
                "ple_size_gb": ple_size_gb,
                "launchable": True,
                "issue": None,
            })

    candidate_dirs: List[Path] = []
    for root in roots:
        try:
            for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_dir():
                    candidate_dirs.append(entry)
        except OSError:
            continue

        packs_dir = root / "packs"
        if packs_dir.is_dir():
            try:
                for entry in sorted(packs_dir.iterdir(), key=lambda p: p.name.lower()):
                    if entry.is_dir():
                        candidate_dirs.append(entry)
            except OSError:
                pass

    if include_system_strata:
        docs_packs = Path.home() / "Documents" / "Strata" / "packs"
        if docs_packs.is_dir():
            try:
                for entry in sorted(docs_packs.iterdir(), key=lambda p: p.name.lower()):
                    if entry.is_dir():
                        candidate_dirs.append(entry)
            except OSError:
                pass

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
        if run_cfg_match is None:
            run_cfg_match = _find_strata_install_config(d.name)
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

        size_bytes, ple_bytes = _resolve_strata_weight_breakdown(d, run_config_data, roots)
        size_gb = round(size_bytes / (1024 ** 3), 2)
        ple_size_gb = round(ple_bytes / (1024 ** 3), 2)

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
            "ple_size_bytes": ple_bytes,
            "ple_size_gb": ple_size_gb,
            "launchable": launchable,
            "issue": issue,
        })

    # Disambiguate colliding Strata pack names/ids across multiple drives or roots
    name_counts: Dict[str, int] = {}
    id_counts: Dict[str, int] = {}
    for item in results:
        nk = item["name"].lower()
        ik = item["id"].lower()
        name_counts[nk] = name_counts.get(nk, 0) + 1
        id_counts[ik] = id_counts.get(ik, 0) + 1

    def _disambig_tag(item_path: Path) -> str:
        parent = item_path.parent
        if parent.name.lower() == "packs" and parent.parent != parent:
            parent = parent.parent
        label = parent.name or item_path.drive.rstrip("\\/") or str(parent)
        if item_path.drive and item_path.drive.lower() not in label.lower():
            return f"{item_path.drive.rstrip(chr(92) + '/')}/{label}"
        return label

    used_ids: set[str] = set()
    used_names: set[str] = set()
    for item in results:
        p_obj = Path(item["path"])
        nk = item["name"].lower()
        ik = item["id"].lower()
        if name_counts.get(nk, 0) > 1 or id_counts.get(ik, 0) > 1:
            tag = _disambig_tag(p_obj)
            new_name = f"{item['name']} [{tag}]"
            new_id = f"{item['id']} [{tag}]"
            suffix = 2
            while new_id.lower() in used_ids or new_name.lower() in used_names:
                new_name = f"{item['name']} [{tag}#{suffix}]"
                new_id = f"{item['id']} [{tag}#{suffix}]"
                suffix += 1
            item["name"] = new_name
            item["id"] = new_id
        used_ids.add(item["id"].lower())
        used_names.add(item["name"].lower())

    results.sort(key=lambda item: item["name"].lower())
    return results


def scan_basalt_models(models_root: Path | str | Sequence[Path | str]) -> List[Dict[str, Any]]:
    """
    Scan all configured models_root(s) for Basalt `.basalt` packs or `basalt*.json` configs.
    Isolated from `.gguf` and Strata packs.
    """
    roots = _normalize_roots(models_root)
    if not roots:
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

    scan_dirs: List[Path] = []
    for root in roots:
        scan_dirs.append(root)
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
                    for bf in basalt_files:
                        _add_basalt_file(bf, "basalt_file")
                else:
                    cfg_files = sorted(entry.glob("basalt*.json"))
                    if cfg_files:
                        for cf in cfg_files:
                            _add_basalt_file(cf, "basalt_config")
                    else:
                        # Depth-2 support (e.g. models/jesdga/Qwen4-35B-A3B-Basalt/*.basalt)
                        try:
                            for sub in entry.iterdir():
                                if sub.is_dir() and sub.name.lower() not in _EXCLUDED_DIR_NAMES:
                                    for bf in sorted(sub.glob("*.basalt")):
                                        _add_basalt_file(bf, "basalt_file")
                        except OSError:
                            pass

    # Disambiguate colliding Strata pack names/ids across multiple drives or roots
    name_counts: Dict[str, int] = {}
    id_counts: Dict[str, int] = {}
    for item in results:
        nk = item["name"].lower()
        ik = item["id"].lower()
        name_counts[nk] = name_counts.get(nk, 0) + 1
        id_counts[ik] = id_counts.get(ik, 0) + 1

    def _disambig_tag(item_path: Path) -> str:
        parent = item_path.parent
        if parent.name.lower() == "packs" and parent.parent != parent:
            parent = parent.parent
        label = parent.name or item_path.drive.rstrip("\\/") or str(parent)
        if item_path.drive and item_path.drive.lower() not in label.lower():
            return f"{item_path.drive.rstrip(chr(92) + '/')}/{label}"
        return label

    used_ids: set[str] = set()
    used_names: set[str] = set()
    for item in results:
        p_obj = Path(item["path"])
        nk = item["name"].lower()
        ik = item["id"].lower()
        if name_counts.get(nk, 0) > 1 or id_counts.get(ik, 0) > 1:
            tag = _disambig_tag(p_obj)
            new_name = f"{item['name']} [{tag}]"
            new_id = f"{item['id']} [{tag}]"
            suffix = 2
            while new_id.lower() in used_ids or new_name.lower() in used_names:
                new_name = f"{item['name']} [{tag}#{suffix}]"
                new_id = f"{item['id']} [{tag}#{suffix}]"
                suffix += 1
            item["name"] = new_name
            item["id"] = new_id
        used_ids.add(item["id"].lower())
        used_names.add(item["name"].lower())

    results.sort(key=lambda item: item["name"].lower())
    return results
