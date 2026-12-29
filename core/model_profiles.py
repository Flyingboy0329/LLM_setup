"""Per-model configuration profiles, failure flags (no_fit/no_spec), and measured tok/s ledger."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

_TPS_PATTERNS = (
    re.compile(r"eval time\s*=.*?/\s*\d+\s+(?:tokens|runs).*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)", re.IGNORECASE),
    re.compile(r"\b([\d.]+)\s*tok/s\b", re.IGNORECASE),
)


def parse_tok_s_from_log(line: str) -> Optional[float]:
    """Extract measured generation tok/s from an engine log line, if present."""
    text = str(line or "")
    for pat in _TPS_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                val = float(m.group(1))
                if 0.1 <= val <= 5000.0:
                    return round(val, 2)
            except ValueError:
                continue
    return None


def get_model_profile(cfg: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Return a copy of the saved profile dict for model_name (empty dict if none)."""
    if not isinstance(cfg, dict) or not model_name:
        return {}
    profiles = cfg.get("model_profiles")
    if not isinstance(profiles, dict):
        return {}
    entry = profiles.get(model_name)
    return dict(entry) if isinstance(entry, dict) else {}


def update_model_profile(cfg: Dict[str, Any], model_name: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Merge updates into cfg['model_profiles'][model_name] and return the updated entry."""
    if not isinstance(cfg, dict) or not model_name:
        return {}
    profiles = cfg.setdefault("model_profiles", {})
    if not isinstance(profiles, dict):
        profiles = {}
        cfg["model_profiles"] = profiles
    entry = profiles.get(model_name)
    if not isinstance(entry, dict):
        entry = {}
    entry.update(updates)
    profiles[model_name] = entry
    return entry


def record_model_tps(
    cfg: Dict[str, Any],
    model_name: str,
    tok_s: float,
    *,
    ctx_size: int = 0,
    max_records: int = 10,
) -> List[Dict[str, Any]]:
    """Append a measured tok/s sample to the model's tps_records ledger (bounded)."""
    entry = get_model_profile(cfg, model_name)
    records = list(entry.get("tps_records") or [])
    records.append({
        "tok_s": round(float(tok_s), 2),
        "ctx": int(ctx_size),
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    records = records[-max_records:]
    update_model_profile(cfg, model_name, {"tps_records": records, "last_tps": round(float(tok_s), 2)})
    return records


def format_model_ledger_badge(profile: Dict[str, Any]) -> str:
    """Build a short status string from a model's measured tok/s and safety flags."""
    if not isinstance(profile, dict) or not profile:
        return ""
    parts: List[str] = []
    last_tps = profile.get("last_tps")
    if isinstance(last_tps, (int, float)) and last_tps > 0:
        parts.append(f"實測 {last_tps:.1f} tok/s")
    safe_ctx = profile.get("safe_ctx")
    if isinstance(safe_ctx, int) and safe_ctx > 0:
        parts.append(f"安全Ctx {safe_ctx}")
    if profile.get("no_spec"):
        parts.append("⚠️ 曾Draft失敗")
    if profile.get("no_fit"):
        parts.append("no_fit")
    return " · ".join(parts)
