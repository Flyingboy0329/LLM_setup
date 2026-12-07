import os
import json
import uuid
from pathlib import Path

# 相容打包後的根目錄判定
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
CONFIG_FILE = CONFIG_DIR / "settings.json"

DEFAULT_SETTINGS = {
    "admin_secret_key": uuid.uuid4().hex[:16],
    "ngrok_domain": "",
    "custom_models_dir": str(PROJECT_ROOT / "Models"),
    "active_backend": "llama.cpp",
    "strata_cli_path": str(Path.home() / "AppData" / "Local" / "Programs" / "Strata" / "control" / "bin" / "strata.cmd"),
    "strata_n_slot": 2,
    "strata_ctx_size": 32768,
    "strata_kv_type": "int8",
    "strata_offline": False,
    "strata_last_model": "",
    "strata_port": 8095,
    "strata_secondary_reserve_mb": 512,
}


def load_settings() -> dict:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_FILE.exists():
        save_settings(DEFAULT_SETTINGS)
        return DEFAULT_SETTINGS.copy()
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                return DEFAULT_SETTINGS.copy()
            return {**DEFAULT_SETTINGS, **data}
    except Exception:
        return DEFAULT_SETTINGS.copy()


def save_settings(settings: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=4, ensure_ascii=False)
