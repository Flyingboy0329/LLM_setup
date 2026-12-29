from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.process_manager import ManagedProcess, spawn_managed_process

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_STRATA_CMD = PROJECT_ROOT / "engines" / "strata" / "control" / "bin" / "strata.cmd"
DEFAULT_STRATA_CMD = Path.home() / "AppData" / "Local" / "Programs" / "Strata" / "control" / "bin" / "strata.cmd"
STRATA_INSTALL_DIR = Path.home() / "AppData" / "Local" / "Strata" / "install"
KV_RESIDENT_MIN_CTX = 65536

_STRIP_PAIRED_FLAGS = frozenset({
    "--vram-reserve-mib",
    "--peer-reserve-mib",
    "--max-context",
    "--max-ctx",
    "--ctx",
    "--context",
    "--kv",
    "--batch",
    "--slots",
    "--parallel",
})


def _is_valid_strata_cli(path: Path) -> bool:
    name_lower = path.name.lower()
    if name_lower == "strata-desktop.exe" or "strata-desktop" in name_lower:
        return False
    return path.is_file()


def find_strata_cli(configured_path: Optional[str] = None) -> Optional[str]:
    """Locate headless strata.cmd CLI; never returns strata-desktop.exe."""
    candidates: List[Path] = []
    if isinstance(configured_path, str) and configured_path.strip():
        candidates.append(Path(configured_path.strip()).expanduser())
    candidates.append(LOCAL_STRATA_CMD)
    candidates.append(DEFAULT_STRATA_CMD)
    which_cmd = shutil.which("strata.cmd")
    if which_cmd:
        candidates.append(Path(which_cmd))

    for candidate in candidates:
        try:
            if _is_valid_strata_cli(candidate):
                return str(candidate.resolve())
        except OSError:
            continue
    return None


def validate_strata_environment(
    strata_cmd: Optional[str],
    model_entry: Optional[Dict[str, Any]],
    *,
    n_slot: int,
    ctx_size: int,
) -> Tuple[bool, str]:
    """Validate CLI, selected model directory, n_slot, and ctx_size without raising."""
    if not isinstance(strata_cmd, str) or not strata_cmd.strip():
        return False, "找不到 Strata CLI (strata.cmd)，請確認 Strata 已安裝並設定正確路徑。"
    cli_path = Path(strata_cmd.strip())
    if not _is_valid_strata_cli(cli_path):
        return False, f"Strata CLI 路徑無效或指向不允許的執行檔: {cli_path}"

    if not isinstance(model_entry, dict) or not model_entry.get("path"):
        return False, "請先選擇有效的 Strata 模型目錄。"
    model_dir = Path(str(model_entry["path"]))
    if not model_dir.is_dir():
        return False, f"Strata 模型目錄不存在: {model_dir}"
    if model_entry.get("launchable") is False:
        return False, str(model_entry.get("issue") or f"模型 {model_dir.name} 尚無法以 strata serve 啟動。")

    if isinstance(n_slot, bool) or not isinstance(n_slot, int) or not (1 <= n_slot <= 1024):
        return False, f"n-slot 並發數必須為 1..1024 的整數，收到: {n_slot!r}"

    if isinstance(ctx_size, bool) or not isinstance(ctx_size, int) or ctx_size < 512:
        return False, f"Context Size 必須 >= 512，收到: {ctx_size!r}"

    return True, "OK"


def _find_matching_install_config(pack_name: str) -> Optional[Dict[str, Any]]:
    if not STRATA_INSTALL_DIR.is_dir():
        return None
    target_lower = pack_name.lower()
    best_data: Optional[Dict[str, Any]] = None
    best_score = -1

    try:
        files = sorted(STRATA_INSTALL_DIR.glob("strata-*.json"))
    except OSError:
        return None

    for cfg_file in files:
        if cfg_file.name.lower().endswith(".shared-settings.json"):
            continue
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        model_name = str(data.get("model_name") or "").lower()
        args = data.get("args") if isinstance(data.get("args"), list) else []
        pack_arg = ""
        if "--pack" in args:
            idx = args.index("--pack")
            if idx + 1 < len(args):
                pack_arg = Path(str(args[idx + 1])).name.lower()

        score = 0
        if pack_arg == target_lower or model_name == target_lower:
            score = 1000
        elif model_name and (target_lower.startswith(model_name) or model_name.startswith(target_lower)):
            score = len(model_name)
        elif target_lower in cfg_file.stem.lower():
            score = len(target_lower)

        if score > best_score:
            best_score = score
            best_data = data

    return best_data if best_score > 0 else None


def _find_paired_model_dir(pack_dir: Path) -> Optional[Path]:
    """Search pack_dir.parent / 'models' and pack_dir.parent.parent / 'models' using longest prefix match."""
    pack_name = pack_dir.name.lower()
    search_roots = [pack_dir.parent / "models", pack_dir.parent.parent / "models"]
    best_dir: Optional[Path] = None
    best_len = -1

    for models_root in search_roots:
        if not models_root.is_dir():
            continue
        try:
            subdirs = [d for d in models_root.iterdir() if d.is_dir()]
        except OSError:
            continue
        for candidate in subdirs:
            cname = candidate.name.lower()
            if pack_name == cname:
                return candidate
            if pack_name.startswith(cname) and len(cname) > best_len:
                best_len = len(cname)
                best_dir = candidate

    if best_dir is not None:
        return best_dir

    # Fallback: longest common prefix >= 4 chars across model subdirs
    for models_root in search_roots:
        if not models_root.is_dir():
            continue
        try:
            subdirs = [d for d in models_root.iterdir() if d.is_dir()]
        except OSError:
            continue
        for candidate in subdirs:
            cname = candidate.name.lower()
            prefix_len = len(os.path.commonprefix([pack_name, cname]))
            if prefix_len >= 4 and prefix_len > best_len:
                best_len = prefix_len
                best_dir = candidate

    return best_dir


def _extract_paired_flag(args: Sequence[str], flag: str) -> Optional[str]:
    matched: Optional[str] = None
    i = 0
    n = len(args)
    while i < n:
        token = str(args[i])
        if token == flag:
            if i + 1 < n:
                matched = str(args[i + 1])
                i += 2
                continue
            i += 1
            continue
        if token.startswith(flag + "="):
            matched = token[len(flag) + 1:]
        i += 1
    return matched


def _synthesize_config_from_pack(model_entry: Dict[str, Any], pack_dir: Path) -> Dict[str, Any]:
    pack_name = pack_dir.name
    paired_dir = _find_paired_model_dir(pack_dir)
    install_fallback = _find_matching_install_config(pack_name)

    tokenizer_dir = pack_dir / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = pack_dir

    if paired_dir is not None:
        install_args: List[str] = (
            [str(a) for a in install_fallback.get("args", [])]
            if install_fallback and isinstance(install_fallback.get("args"), list)
            else []
        )
        args: List[str] = ["--pack", str(pack_dir)]
        trunks = sorted(paired_dir.glob("trunk*.gguf"))
        if trunks:
            trunk_path = str(trunks[0])
            args.extend(["--native", trunk_path, "--native-dense-gguf", trunk_path])

        ple_candidates = sorted(paired_dir.glob("*-00002-of-00002.gguf"))
        if not ple_candidates:
            ple_candidates = [
                g for g in sorted(paired_dir.glob("*.gguf"))
                if not g.name.lower().startswith("trunk") and not g.name.lower().startswith("mmproj")
            ]
        if ple_candidates:
            args.extend(["--ple-gguf", str(ple_candidates[0])])

        profiles = sorted(paired_dir.glob("expert-profile-*.bin"))
        if profiles:
            args.extend(["--expert-profile", str(profiles[0]), "--expert-cache", "auto"])

        prefill_val = _extract_paired_flag(install_args, "--prefill") or "4096"
        spec_val = _extract_paired_flag(install_args, "--spec") or "2"
        args.extend(["--prefill", prefill_val, "--spec", spec_val])

        kv_resident_val = _extract_paired_flag(install_args, "--kv-resident")
        if kv_resident_val:
            args.extend(["--kv-resident", kv_resident_val])

        arch = "qwen4exp_q4_lite" if "qwen4" in pack_name.lower() else (
            str(install_fallback.get("arch")) if install_fallback and install_fallback.get("arch") else "strata"
        )
        exe = (
            str(install_fallback.get("exe"))
            if install_fallback and install_fallback.get("exe")
            else ("component:strata-q4-lite" if (pack_dir / "dense.bin").is_file() or trunks else "component:strata")
        )
        cwd = (
            str(install_fallback.get("cwd"))
            if install_fallback and install_fallback.get("cwd")
            else (str(DEFAULT_STRATA_CMD.parent.parent) if DEFAULT_STRATA_CMD.parent.parent.is_dir() else str(PROJECT_ROOT))
        )

        cfg: Dict[str, Any] = {
            "exe": exe,
            "tokenizer": str(tokenizer_dir),
            "arch": arch,
            "cwd": cwd,
            "model_name": str(model_entry.get("name") or pack_name),
            "args": args,
        }

        mtp_dir = paired_dir / "mtp-rt"
        if mtp_dir.is_dir():
            cfg["qwen4_mtp"] = str(mtp_dir)
            cfg["qwen4_mtp_mode"] = (
                str(install_fallback.get("qwen4_mtp_mode"))
                if install_fallback and isinstance(install_fallback.get("qwen4_mtp_mode"), str) and install_fallback["qwen4_mtp_mode"].strip()
                else "auto"
            )
        elif install_fallback and isinstance(install_fallback.get("qwen4_mtp"), str) and install_fallback["qwen4_mtp"].strip():
            cfg["qwen4_mtp"] = str(install_fallback["qwen4_mtp"]).strip()
            cfg["qwen4_mtp_mode"] = (
                str(install_fallback.get("qwen4_mtp_mode"))
                if isinstance(install_fallback.get("qwen4_mtp_mode"), str) and install_fallback["qwen4_mtp_mode"].strip()
                else "auto"
            )

        if cfg.get("qwen4_mtp"):
            mtp_spec = install_fallback.get("qwen4_mtp_spec") if install_fallback else None
            if isinstance(mtp_spec, int) and not isinstance(mtp_spec, bool):
                cfg["qwen4_mtp_spec"] = mtp_spec
            else:
                cfg["qwen4_mtp_spec"] = 3
        elif install_fallback:
            if isinstance(install_fallback.get("qwen4_mtp_mode"), str) and install_fallback["qwen4_mtp_mode"].strip():
                cfg["qwen4_mtp_mode"] = install_fallback["qwen4_mtp_mode"].strip()
            mtp_spec = install_fallback.get("qwen4_mtp_spec")
            if isinstance(mtp_spec, int) and not isinstance(mtp_spec, bool):
                cfg["qwen4_mtp_spec"] = mtp_spec

        if install_fallback:
            for meta_key in ("effort", "thinking", "drafting", "shape_title"):
                if meta_key in install_fallback and install_fallback[meta_key] is not None:
                    cfg[meta_key] = install_fallback[meta_key]
            log_val = install_fallback.get("log")
            if isinstance(log_val, str) and log_val.strip():
                cfg["log"] = log_val.strip()

        mmprojs = sorted(paired_dir.glob("mmproj-*.gguf"))
        if mmprojs and trunks:
            vision_cfg = install_fallback.get("vision") if install_fallback and isinstance(install_fallback.get("vision"), dict) else None
            vision_exe = vision_cfg.get("exe") if vision_cfg else None
            if vision_exe:
                cfg["vision"] = {
                    "exe": vision_exe,
                    "mmproj": str(mmprojs[0]),
                    "model": str(trunks[0]),
                    "gpu": bool(vision_cfg.get("gpu", False)),
                    "max_tokens": int(vision_cfg.get("max_tokens", 300)),
                    "threads": int(vision_cfg.get("threads", 10)),
                }
                if "--vision" not in args:
                    args.append("--vision")
        return cfg

    if install_fallback is not None:
        cfg = copy.deepcopy(install_fallback)
        args = [str(a) for a in cfg.get("args", [])]
        if "--pack" in args:
            idx = args.index("--pack")
            if idx + 1 < len(args):
                args[idx + 1] = str(pack_dir)
        else:
            args = ["--pack", str(pack_dir)] + args
        if isinstance(cfg.get("vision"), dict) and "--vision" not in args:
            args.append("--vision")
        cfg["args"] = args
        cfg["tokenizer"] = str(tokenizer_dir)
        cfg["model_name"] = str(model_entry.get("name") or cfg.get("model_name") or pack_name)
        return cfg

    # Minimal pack synthesis when dense.bin + tokenizer exist in-place
    has_dense = (pack_dir / "dense.bin").is_file()
    if has_dense or (pack_dir / "tokenizer" / "vocab.json").is_file():
        args = ["--pack", str(pack_dir)]
        if has_dense:
            args.extend(["--prefill", "4096", "--spec", "2"])
        return {
            "exe": "component:strata-q4-lite" if has_dense else "component:strata",
            "tokenizer": str(tokenizer_dir),
            "arch": "qwen4exp_q4_lite" if "qwen4" in pack_name.lower() else "strata",
            "cwd": str(DEFAULT_STRATA_CMD.parent.parent) if DEFAULT_STRATA_CMD.parent.parent.is_dir() else str(PROJECT_ROOT),
            "model_name": str(model_entry.get("name") or pack_name),
            "args": args,
        }

    raise ValueError(f"無法為 Strata pack '{pack_name}' 對應 models/ 權重檔或安裝設定。")


def _strip_flags(args: Sequence[str], flags: frozenset[str]) -> List[str]:
    cleaned: List[str] = []
    i = 0
    while i < len(args):
        token = str(args[i])
        if any(token.startswith(flag + "=") for flag in flags):
            i += 1
            continue
        if token in flags:
            i += 2 if i + 1 < len(args) else 1
            continue
        cleaned.append(token)
        i += 1
    return cleaned


def _strip_paired_flags(args: Sequence[str]) -> List[str]:
    return _strip_flags(args, _STRIP_PAIRED_FLAGS)


def _ensure_qwen4_expert_profile(model_path: Path, fallback_dir: Path) -> Path:
    """Ensure a valid 40x256 STRP v1 expert-profile exists for Qwen4 multi-GPU --layer-split (required by Strata >=0.1.93)."""
    import struct

    for cand in (
        model_path / "expert-profile-40x256.bin",
        model_path.parent / "expert-profile-40x256.bin",
        fallback_dir / "expert-profile-40x256.bin",
    ):
        try:
            if cand.is_file() and cand.stat().st_size == 81944:
                return cand
        except OSError:
            pass

    target = fallback_dir / "expert-profile-40x256.bin"
    target.parent.mkdir(parents=True, exist_ok=True)
    n_layer, n_expert = 40, 256
    ranked = [(l, e) for e in range(n_expert) for l in range(n_layer)]
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (l, e) in enumerate(ranked):
        table[l][e] = slot
    buf = bytearray()
    buf += b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked))
    for l, e in ranked:
        buf += struct.pack("<HH", l, e)
    for l in range(n_layer):
        buf += struct.pack("<%di" % n_expert, *table[l])
    tmp = target.with_suffix(".bin.tmp")
    tmp.write_bytes(bytes(buf))
    tmp.replace(target)
    return target


def build_strata_runtime_config(
    model_entry: Dict[str, Any],
    *,
    hardware_plan: Dict[str, Any],
    ctx_size: int = 32768,
    kv_type: str = "int8",
    n_slot: int = 1,
    layer_split: Optional[str] = None,
    mcp_http_url: Optional[str] = None,
    allowed_hosts: Optional[List[str]] = None,
    offline: bool = False,
    runtime_dir: Optional[Path] = None,
    enable_mtp: bool = True,
    enable_vision: bool = True,
) -> Tuple[Path, bool]:
    """Synthesize an isolated runtime strata-runtime-<id>.json without mutating source configs."""
    kind = str(model_entry.get("kind") or "")
    model_path = Path(str(model_entry["path"]))
    run_cfg_path = model_entry.get("run_config")

    if run_cfg_path:
        cfg_file = Path(str(run_cfg_path))
        cfg = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict):
            raise ValueError(f"Strata 設定檔格式無效: {cfg_file}")
        cfg = copy.deepcopy(cfg)
    elif kind == "pack":
        pack_dir = Path(str(model_entry.get("pack_dir") or model_path))
        cfg = _synthesize_config_from_pack(model_entry, pack_dir)
    elif kind == "strata_file":
        install_fallback = _find_matching_install_config(model_path.name)
        if install_fallback is not None:
            cfg = copy.deepcopy(install_fallback)
        else:
            primary_strata = sorted(
                p for p in model_path.glob("*.strata")
                if not any(x in p.name.lower() for x in ("vision", "engram", "-mtp"))
            )
            if not primary_strata:
                raise ValueError(f"目錄 {model_path} 中找不到有效的 .strata 主模型檔案。")
            tok_dir = Path(str(model_entry.get("tokenizer_dir") or (model_path / "tokenizer")))
            if not tok_dir.is_dir():
                tok_dir = model_path
            cfg = {
                "exe": "component:strata",
                "tokenizer": str(tok_dir),
                "arch": "strata",
                "cwd": str(DEFAULT_STRATA_CMD.parent.parent) if DEFAULT_STRATA_CMD.parent.parent.is_dir() else str(PROJECT_ROOT),
                "model_name": str(model_entry.get("name") or model_path.name),
                "args": ["--model", str(primary_strata[0])],
            }
    elif kind == "safetensors":
        raise ValueError(
            f"模型 '{model_path.name}' 為原始 safetensors 目錄，尚未轉換為 Strata pack 或 strata-*.json，無法直接啟動。"
        )
    else:
        raise ValueError(f"不支援的 Strata 模型類型: {kind or 'unknown'} ({model_path})")

    # Strip inherited override blocks so Strata serve cannot re-merge stale flags via user_args.merge()
    cfg.pop("user_args", None)
    cfg.pop("args_written", None)

    # Guarantee required Strata keys
    cfg.setdefault("exe", "component:strata-q4-lite")
    cfg.setdefault("arch", "strata")
    cfg.setdefault(
        "cwd",
        str(DEFAULT_STRATA_CMD.parent.parent) if DEFAULT_STRATA_CMD.parent.parent.is_dir() else str(PROJECT_ROOT),
    )
    cfg.setdefault("model_name", str(model_entry.get("name") or model_path.name))
    if not cfg.get("tokenizer"):
        tok = model_entry.get("tokenizer_dir") or (model_path / "tokenizer")
        cfg["tokenizer"] = str(tok if Path(str(tok)).is_dir() else model_path)

    # Paired flag stripping & hardware/context injection
    raw_args = [str(a) for a in (cfg.get("args") or [])]

    # Auto-relocate moved Strata external weights (e.g. Documents\Strata\models\<dir> -> Desktop\models\packs\<dir>)
    try:
        from core.model_scanner import relocate_missing_strata_path, resolve_models_roots
        from core.config_manager import load_settings as _load_settings
        _reloc_roots = resolve_models_roots(_load_settings())
    except Exception:
        relocate_missing_strata_path = None
        _reloc_roots = []

    if relocate_missing_strata_path and _reloc_roots:
        _path_flags = {"--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile", "--model"}
        for idx in range(len(raw_args) - 1):
            if raw_args[idx] in _path_flags:
                reloc = relocate_missing_strata_path(raw_args[idx + 1], _reloc_roots)
                if reloc is not None:
                    raw_args[idx + 1] = str(reloc)
        if isinstance(cfg.get("vision"), dict):
            for vk in ("mmproj", "model"):
                if cfg["vision"].get(vk):
                    reloc = relocate_missing_strata_path(cfg["vision"][vk], _reloc_roots)
                    if reloc is not None:
                        cfg["vision"][vk] = str(reloc)
        if cfg.get("qwen4_mtp"):
            reloc = relocate_missing_strata_path(cfg["qwen4_mtp"], _reloc_roots)
            if reloc is not None:
                cfg["qwen4_mtp"] = str(reloc)

    args = _strip_paired_flags(raw_args)

    ctx_int = int(ctx_size)
    vram_reserve_mib = max(1024, int(hardware_plan.get("vram_reserve_mib", 1024)))
    peer_reserve_mib = max(0, min(512, int(hardware_plan.get("secondary_reserve_mb", 0))))
    args.extend([
        "--vram-reserve-mib", str(vram_reserve_mib),
        "--peer-reserve-mib", str(peer_reserve_mib),
        "--max-context", str(ctx_int),
        "--kv", str(kv_type or "int8"),
    ])

    # --kv-resident boundary: never exceed --max-context when ctx < 65536
    if ctx_int < KV_RESIDENT_MIN_CTX:
        args = _strip_flags(args, frozenset({"--kv-resident"}))
    else:
        existing_kv_res = _extract_paired_flag(args, "--kv-resident")
        if not existing_kv_res and cfg.get("arch") == "qwen4exp_q4_lite":
            args = _strip_flags(args, frozenset({"--kv-resident"}))
            args.extend(["--kv-resident", "32768"])

    if not enable_vision:
        cfg.pop("vision", None)
        args = [a for a in args if a != "--vision"]
    elif isinstance(cfg.get("vision"), dict) and "--vision" not in args:
        args.append("--vision")
    if not enable_mtp:
        cfg.pop("qwen4_mtp", None)
        cfg.pop("qwen4_mtp_mode", None)
        cfg.pop("qwen4_mtp_spec", None)
        args = [a for a in args if a != "--batch-mtp"]
    elif int(n_slot) >= 2 and cfg.get("qwen4_mtp") and "--batch-mtp" not in args:
        args.append("--batch-mtp")
    cfg["args"] = args

    target_dir = Path(runtime_dir) if runtime_dir is not None else (Path(tempfile.gettempdir()) / "ahpan_strata_runtime")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Multi-GPU planning fields
    if hardware_plan.get("strata_gpu_roles"):
        cfg["gpu_roles"] = dict(hardware_plan["strata_gpu_roles"])
    if hardware_plan.get("strata_gpu_order"):
        cfg["gpu"] = list(hardware_plan["strata_gpu_order"])
        cfg["gpu_order"] = "as_given"
        split_val = str(layer_split).strip() if layer_split is not None and str(layer_split).strip() else "auto"
        cfg["layer_split"] = split_val
        # Strata >=0.1.93 requires --expert-profile whenever --layer-split is active across GPUs
        if split_val.lower() not in ("off", "none", "0") and "--expert-profile" not in args:
            if cfg.get("arch") == "qwen4exp_q4_lite" or "qwen4" in str(cfg.get("model_name") or "").lower():
                prof_path = _ensure_qwen4_expert_profile(model_path, target_dir)
                args.extend(["--expert-profile", str(prof_path)])
            else:
                shipped = DEFAULT_STRATA_CMD.parent.parent / "data" / "expert-profile.bin"
                if shipped.is_file():
                    args.extend(["--expert-profile", str(shipped)])
            cfg["args"] = args

    # MCP & Offline contract
    if offline:
        cfg.pop("mcp_servers", None)
        cfg.pop("mcpServers", None)
        cfg.pop("before_load", None)
    elif mcp_http_url:
        mcp_servers = cfg.get("mcpServers")
        merged_mcp = dict(mcp_servers) if isinstance(mcp_servers, dict) else {}
        merged_mcp["ahpan-workstation"] = {"url": str(mcp_http_url)}
        cfg["mcpServers"] = merged_mcp

    # Allowed hosts (e.g. ngrok domain)
    if allowed_hosts:
        existing = cfg.get("allowed_hosts")
        merged_hosts: List[str] = []
        if isinstance(existing, str) and existing.strip():
            merged_hosts.append(existing.strip())
        elif isinstance(existing, list):
            for h in existing:
                if isinstance(h, str) and h.strip():
                    merged_hosts.append(h.strip())
        for h in allowed_hosts:
            if isinstance(h, str) and h.strip() and h.strip() not in merged_hosts:
                merged_hosts.append(h.strip())
        if merged_hosts:
            cfg["allowed_hosts"] = merged_hosts

    runtime_id = uuid.uuid4().hex[:12]

    if runtime_dir is not None and not run_cfg_path:
        cfg["log"] = str(target_dir / f"strata-runtime-{runtime_id}.log")
    elif not (isinstance(cfg.get("log"), str) and cfg["log"].strip()):
        cfg["log"] = str(target_dir / f"strata-runtime-{runtime_id}.log")
    Path(str(cfg["log"])).parent.mkdir(parents=True, exist_ok=True)

    runtime_path = target_dir / f"strata-runtime-{runtime_id}.json"
    runtime_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return runtime_path, True


def build_strata_serve_command(
    strata_cmd: str,
    profile_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    n_slot: int = 2,
    offline: bool = False,
    engine: str = "strata",
    ready_file: Optional[str | Path] = None,
    shutdown_timeout: float = 5.0,
    output_format: str = "human",
) -> List[str]:
    """Build headless `strata.cmd serve` command list (never passes --mcp-config)."""
    if isinstance(n_slot, bool) or not isinstance(n_slot, int) or not (1 <= n_slot <= 1024):
        raise ValueError(f"n_slot must be an int in 1..1024, got {n_slot!r}")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"port must be an int in 1..65535, got {port!r}")
    cmd = [
        "cmd.exe",
        "/c",
        str(strata_cmd),
        "serve",
        "--profile",
        str(profile_path),
        "--engine",
        str(engine),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--parallel",
        str(int(n_slot)),
        "--shutdown-timeout",
        str(int(shutdown_timeout)),
        "--output",
        str(output_format),
    ]
    if offline:
        cmd.append("--offline")
    if ready_file is not None:
        rf = Path(ready_file)
        rf.parent.mkdir(parents=True, exist_ok=True)
        rf.unlink(missing_ok=True)
        cmd.extend(["--ready-file", str(rf)])
    return cmd


def build_strata_update_command(
    strata_cmd: str,
    *,
    check_only: bool = False,
) -> List[str]:
    """Build non-interactive `strata.cmd update --yes` command list."""
    cmd = ["cmd.exe", "/c", str(strata_cmd), "update", "--yes"]
    if check_only:
        cmd.append("--check")
    return cmd


def start_strata_server(
    cmd: List[str],
    *,
    port: int,
    model_name: str,
    cleanup_paths: Optional[List[Path]] = None,
    below_normal_priority: bool = False,
) -> ManagedProcess:
    """Spawn headless Strata server inside a Win32 KILL_ON_JOB_CLOSE Job Object."""
    return spawn_managed_process(
        cmd,
        cwd=PROJECT_ROOT,
        below_normal_priority=below_normal_priority,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        cleanup_paths=cleanup_paths,
        backend="strata",
        port=port,
        model_name=model_name,
    )
