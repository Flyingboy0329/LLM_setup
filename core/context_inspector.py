from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any, BinaryIO, Dict, List, Optional

MAX_ALLOWED_CONTEXT = 1_048_576  # 1M tokens
STANDARD_CONTEXT_TIERS = (
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
)

# GGUF value types
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_SIZES = {
    _GGUF_TYPE_UINT8: 1,
    _GGUF_TYPE_INT8: 1,
    _GGUF_TYPE_UINT16: 2,
    _GGUF_TYPE_INT16: 2,
    _GGUF_TYPE_UINT32: 4,
    _GGUF_TYPE_INT32: 4,
    _GGUF_TYPE_FLOAT32: 4,
    _GGUF_TYPE_BOOL: 1,
    _GGUF_TYPE_UINT64: 8,
    _GGUF_TYPE_INT64: 8,
    _GGUF_TYPE_FLOAT64: 8,
}


def _read_gguf_string(f: BinaryIO) -> str:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        raise EOFError("Unexpected EOF reading GGUF string length")
    (length,) = struct.unpack("<Q", raw_len)
    if length > 16 * 1024 * 1024:
        raise ValueError("Implausible GGUF string length")
    data = f.read(length)
    if len(data) < length:
        raise EOFError("Unexpected EOF reading GGUF string data")
    return data.decode("utf-8", errors="replace")


def _skip_gguf_value(f: BinaryIO, vtype: int) -> None:
    if vtype in _SCALAR_SIZES:
        f.seek(_SCALAR_SIZES[vtype], 1)
        return
    if vtype == _GGUF_TYPE_STRING:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise EOFError()
        (length,) = struct.unpack("<Q", raw_len)
        f.seek(length, 1)
        return
    if vtype == _GGUF_TYPE_ARRAY:
        hdr = f.read(12)
        if len(hdr) < 12:
            raise EOFError()
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type in _SCALAR_SIZES:
            f.seek(count * _SCALAR_SIZES[elem_type], 1)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type)
        return
    raise ValueError(f"Unsupported GGUF type {vtype}")


def _read_gguf_int(f: BinaryIO, vtype: int) -> Optional[int]:
    fmt_map = {
        _GGUF_TYPE_UINT8: ("<B", 1),
        _GGUF_TYPE_INT8: ("<b", 1),
        _GGUF_TYPE_UINT16: ("<H", 2),
        _GGUF_TYPE_INT16: ("<h", 2),
        _GGUF_TYPE_UINT32: ("<I", 4),
        _GGUF_TYPE_INT32: ("<i", 4),
        _GGUF_TYPE_UINT64: ("<Q", 8),
        _GGUF_TYPE_INT64: ("<q", 8),
    }
    if vtype not in fmt_map:
        _skip_gguf_value(f, vtype)
        return None
    fmt, sz = fmt_map[vtype]
    raw = f.read(sz)
    if len(raw) < sz:
        raise EOFError()
    return int(struct.unpack(fmt, raw)[0])


def read_gguf_max_context(gguf_path: Path | str) -> Optional[int]:
    """Read `*.context_length` from a GGUF file header without loading weights."""
    p = Path(gguf_path)
    if not p.is_file():
        return None
    try:
        with p.open("rb") as f:
            if f.read(4) != b"GGUF":
                return None
            hdr = f.read(20)
            if len(hdr) < 20:
                return None
            _version, _tensor_count, kv_count = struct.unpack("<IQQ", hdr)
            for _ in range(min(kv_count, 4096)):
                key = _read_gguf_string(f)
                raw_type = f.read(4)
                if len(raw_type) < 4:
                    break
                (vtype,) = struct.unpack("<I", raw_type)
                if key.endswith(".context_length") or key == "context_length":
                    val = _read_gguf_int(f, vtype)
                    if val and val > 0:
                        return min(MAX_ALLOWED_CONTEXT, val)
                else:
                    _skip_gguf_value(f, vtype)
    except Exception:
        return None
    return None


def _extract_ctx_from_json_dict(data: Any) -> Optional[int]:
    if not isinstance(data, dict):
        return None
    for key in (
        "max_position_embeddings",
        "context_length",
        "max_seq_len",
        "n_ctx_train",
        "seq_length",
        "model_max_length",
    ):
        val = data.get(key)
        if isinstance(val, (int, float)) and val >= 1024:
            return min(MAX_ALLOWED_CONTEXT, int(val))
    for sub_key in ("text_config", "llm_config", "model_config"):
        sub = _extract_ctx_from_json_dict(data.get(sub_key))
        if sub:
            return sub
    return None


def detect_strata_max_context(entry: Optional[Dict[str, Any]]) -> int:
    """Detect declared max context from a Strata directory/pack, capped at 1M."""
    if not isinstance(entry, dict) or not entry.get("path"):
        return 131072
    root = Path(str(entry["path"]))
    if root.is_dir():
        for name in ("config.json", "run.json", "pack.json", "strata.json"):
            cand = root / name
            if cand.is_file():
                try:
                    val = _extract_ctx_from_json_dict(json.loads(cand.read_text(encoding="utf-8")))
                    if val:
                        return val
                except Exception:
                    pass
        for jf in sorted(root.glob("*.json"))[:8]:
            try:
                parsed = json.loads(jf.read_text(encoding="utf-8"))
                val = _extract_ctx_from_json_dict(parsed)
                if val:
                    return val
                src = parsed.get("source") if isinstance(parsed, dict) else None
                if isinstance(src, str) and src.strip():
                    src_ctx = read_gguf_max_context(src.strip())
                    if src_ctx:
                        return src_ctx
            except Exception:
                pass
        for gf in sorted(root.glob("*.gguf"))[:2]:
            val = read_gguf_max_context(gf)
            if val:
                return val
        # Also check sibling models/<base>/*.gguf under the shared models root (e.g. packs/<pack> -> models/<model>)
        models_sibling = root.parent.parent / "models"
        if models_sibling.is_dir():
            norm_root = root.name.lower()
            for sub in models_sibling.iterdir():
                if sub.is_dir() and norm_root.startswith(sub.name.lower()):
                    for gf in sorted(sub.glob("*.gguf"))[:3]:
                        val = read_gguf_max_context(gf)
                        if val:
                            return val
    return _fallback_context_by_name(str(entry.get("name") or root.name))


def _fallback_context_by_name(name: str) -> int:
    upper = (name or "").upper()
    if any(k in upper for k in ("QWEN3.5", "QWEN3.6", "QWEN3.8", "QWEN4")):
        return 262144
    if any(k in upper for k in ("GEMMA-4", "GEMMA4", "QWEN3")):
        return 131072
    return 32768


def detect_llama_max_context(model_path: Optional[Path | str]) -> int:
    if model_path:
        p = Path(model_path)
        val = read_gguf_max_context(p)
        if val:
            return val
        return _fallback_context_by_name(p.name)
    return 131072


def detect_gguf_ple_ngram_tensors(gguf_path: Path | str) -> Dict[str, Any]:
    """Inspect GGUF tensor table to detect PLE / N-gram / per-layer embedding tensors."""
    result: Dict[str, Any] = {
        "has_ple_ngram": False,
        "matched_count": 0,
        "override_tensor": "",
    }
    p = Path(gguf_path)
    if not p.is_file():
        return result
    try:
        with p.open("rb") as f:
            if f.read(4) != b"GGUF":
                return result
            hdr = f.read(20)
            if len(hdr) < 20:
                return result
            _version, tensor_count, kv_count = struct.unpack("<IQQ", hdr)
            for _ in range(min(kv_count, 4096)):
                _read_gguf_string(f)
                raw_type = f.read(4)
                if len(raw_type) < 4:
                    return result
                (vtype,) = struct.unpack("<I", raw_type)
                _skip_gguf_value(f, vtype)

            matched_count = 0
            found_ple = False
            found_ngram = False
            found_per_layer = False
            for _ in range(min(tensor_count, 4096)):
                tname = _read_gguf_string(f)
                nd_raw = f.read(4)
                if len(nd_raw) < 4:
                    break
                (nd,) = struct.unpack("<I", nd_raw)
                f.seek(8 * nd + 12, 1)
                low = tname.lower()
                if ".ple_" in low or low.startswith("ple_"):
                    found_ple = True
                    matched_count += 1
                elif "ngram" in low:
                    found_ngram = True
                    matched_count += 1
                elif "per_layer" in low:
                    found_per_layer = True
                    matched_count += 1

            patterns: List[str] = []
            if found_ple:
                patterns.append(r"\.ple_.*=CPU")
            if found_ngram:
                patterns.append(r".*ngram.*=CPU")
            if found_per_layer:
                patterns.append(r".*per_layer.*=CPU")

            if patterns:
                result["has_ple_ngram"] = True
                result["matched_count"] = matched_count
                result["override_tensor"] = ",".join(patterns)
    except Exception:
        return result
    return result


def build_context_options(max_ctx: int) -> List[int]:
    capped = max(4096, min(MAX_ALLOWED_CONTEXT, int(max_ctx or 131072)))
    opts = [t for t in STANDARD_CONTEXT_TIERS if t <= capped]
    if capped not in opts:
        opts.append(capped)
    return opts


def format_context_label(tokens: int) -> str:
    if tokens >= 1_048_576:
        return f"1M ({tokens})"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}K ({tokens})"
    return str(tokens)
