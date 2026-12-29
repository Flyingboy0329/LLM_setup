"""Configuration loader/saver and hardware tier planner for Ahpan Jarvis."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JARVIS_CONFIG_FILE = PROJECT_ROOT / "config" / "jarvis_config.json"

DEFAULT_JARVIS_CONFIG: Dict[str, Any] = {
    "jarvis_enabled": True,
    "model_tier": {
        "active_tier": "auto",
        "agile_max_gb": 14.0,
        "heavy_max_gb": 28.0,
        "tiers": {
            "agile_under_20b": {
                "label": "⚡ 敏捷級 (<20B)",
                "stt_device": "cuda:1",
                "thinking_filler_audio": False,
            },
            "heavy_20b_to_40b": {
                "label": "🔥 重裝級 (20B~40B)",
                "stt_device": "cpu",
                "thinking_filler_audio": True,
            },
            "titan_70b_to_100b_plus": {
                "label": "🧠 巨獸級 (70B~100B+)",
                "stt_device": "cpu",
                "thinking_filler_audio": True,
            },
        },
    },
    "wake_word": {
        "mode": "hybrid",
        "keyword": "hey_jarvis",
        "custom_aliases": ["jarvis", "賈維斯"],
        "sensitivity": 0.28,
        "hotkey": "Alt+Space",
        "global_hotkey_enabled": False,
        "follow_up_timeout_sec": 8,
    },
    "audio": {
        "output_device_id": "",
        "output_device_name": "系統預設",
        "output_volume": 0.9,
        "input_device_id": "",
        "input_device_name": "系統預設",
        "input_device_keyword": "Maono",
        "input_gain": 1.0,
        "stt_model": "large-v3-turbo",
        "tts_engine": "auto",
        "tts_enabled": True,
        "edge_voice": "zh-TW-HsiaoChenNeural",
        "edge_rate": "+14%",
        "edge_pitch": "+0Hz",
        "gptsovits_url": "http://127.0.0.1:9880/tts",
        "gptsovits_dir": "",
        "gptsovits_gpu_index": "1",
        "gptsovits_ref_audio": "",
        "gptsovits_prompt_text": "",
        "gptsovits_prompt_lang": "zh",
        "gptsovits_text_lang": "zh",
        "openai_tts_url": "http://127.0.0.1:8880/v1/audio/speech",
        "openai_tts_key": "",
        "openai_tts_model": "tts-1",
        "openai_tts_voice": "alloy",
        "openai_tts_speed": 1.05,
        "fish_api_key": "",
        "fish_reference_id": "",
        "allow_barge_in": True,
        "thinking_filler_delay_sec": 2.5,
        "thinking_filler_text": "收到，我想一下。",
    },
    "vision": {
        "camera_id": "",
        "camera_name": "Osmo Pocket 4",
        "fallback_index": 0,
        "capture_size": [1280, 720],
        "vision_trigger_keywords": ["看", "這個", "畫面", "零件", "桌面", "圖", "寫什麼", "鏡頭"],
    },
    "memory_and_icm": {
        "workspace_root": r"E:\Jarvis_Workspace",
        "local_db_url": "http://127.0.0.1:8765",
        "enable_clip_visual_search": True,
        "auto_update_context_md": True,
    },
    "persona": {
        "assistant_name": "Jarvis",
        "sandbox_dir": r"E:\Local DataBase\jarvis_persona",
        "active_mode": "companion",
        "auto_tune_enabled": True,
    },
    "security_policy": {
        "permission_level": "default",
        "allowed_roots": ["D:\\", "E:\\"],
        "blocked_roots": ["C:\\"],
        "force_recycle_bin_on_delete": True,
    },
    "mcp": {
        "enabled": True,
        "servers": {},
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_jarvis_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load Jarvis configuration merged with defaults."""
    path = config_path or JARVIS_CONFIG_FILE
    if not path.exists():
        save_jarvis_config(DEFAULT_JARVIS_CONFIG, path)
        return copy.deepcopy(DEFAULT_JARVIS_CONFIG)
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            return copy.deepcopy(DEFAULT_JARVIS_CONFIG)
        return _deep_merge(DEFAULT_JARVIS_CONFIG, raw)
    except (OSError, json.JSONDecodeError):
        return copy.deepcopy(DEFAULT_JARVIS_CONFIG)


def save_jarvis_config(cfg: Dict[str, Any], config_path: Path | None = None) -> None:
    """Persist Jarvis configuration as formatted UTF-8 JSON."""
    path = config_path or JARVIS_CONFIG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=4, ensure_ascii=False), encoding="utf-8")


def _read_secondary_gpu_free_mb() -> Optional[int]:
    """Read real free VRAM (MiB) on GPU 1 (RTX 3060) via pynvml when available."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            if pynvml.nvmlDeviceGetCount() >= 2:
                mem = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(1))
                return int(mem.free / (1024 * 1024))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None
    return None


def resolve_compute_tier(model_size_gb: float, cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Compute active tier: STT stays on CPU (0 VRAM SenseVoice), TTS cloning checks real GPU 1 free VRAM."""
    config = cfg or load_jarvis_config()
    tier_cfg = config.get("model_tier", {})
    tiers = tier_cfg.get("tiers", {})
    requested = str(tier_cfg.get("active_tier") or "auto")

    if requested in tiers:
        tier_id = requested
    else:
        agile_max = float(tier_cfg.get("agile_max_gb") or 14.0)
        heavy_max = float(tier_cfg.get("heavy_max_gb") or 28.0)
        if model_size_gb <= 0.0 or model_size_gb <= agile_max:
            tier_id = "agile_under_20b"
        elif model_size_gb <= heavy_max:
            tier_id = "heavy_20b_to_40b"
        else:
            tier_id = "titan_70b_to_100b_plus"

    spec = dict(tiers.get(tier_id) or {})
    gpu1_free_mb = _read_secondary_gpu_free_mb()
    voice_clone_vram_ok = (gpu1_free_mb >= 3000) if gpu1_free_mb is not None else (tier_id == "agile_under_20b")
    return {
        "tier_id": tier_id,
        "label": str(spec.get("label") or tier_id),
        "stt_device": "cpu",
        "gpu1_free_mb": gpu1_free_mb,
        "voice_clone_vram_ok": voice_clone_vram_ok,
        "thinking_filler_audio": bool(spec.get("thinking_filler_audio", False)),
        "model_size_gb": float(model_size_gb or 0.0),
    }
