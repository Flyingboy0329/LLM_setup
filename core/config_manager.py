import copy
import os
import json
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

# 相容打包後的根目錄判定
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
CONFIG_FILE = CONFIG_DIR / "settings.json"

_SETTINGS_LOCK = threading.RLock()

DEFAULT_SETTINGS = {
    "admin_secret_key": uuid.uuid4().hex[:16],
    "ngrok_domain": "",
    "custom_models_dir": str(PROJECT_ROOT / "Models"),
    "models_dirs": [],
    "active_backend": "llama.cpp",
    "strata_cli_path": "",
    "strata_n_slot": 2,
    "strata_ctx_size": 32768,
    "strata_kv_type": "int8",
    "strata_offline": False,
    "strata_last_model": "",
    "strata_port": 8095,
    "strata_secondary_reserve_mb": 512,
    "active_llama_dir": "",
    "auto_restart": False,
    "lan_access": False,
    "ui_zoom": 1.0,
    "minimize_to_tray": False,
    "model_profiles": {},
    "remote_app_enabled": True,
    "remote_app_port": 8780,
    "remote_app_token": uuid.uuid4().hex[:16],
}


def _atomic_write_json(target: Path, payload: dict, *, indent: int = 4) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=indent, ensure_ascii=False)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            tf.write(serialized)
            tf.flush()
            try:
                os.fsync(tf.fileno())
            except OSError:
                pass

        last_err: OSError | None = None
        for attempt in range(8):
            try:
                os.replace(tmp_path, target)
                tmp_path = None
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.01 * (attempt + 1))
            except OSError as exc:
                last_err = exc
                time.sleep(0.01 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _backup_corrupt_file(path: Path) -> None:
    try:
        if path.is_file() and path.stat().st_size > 0:
            backup = path.with_name(f"{path.name}.corrupt")
            shutil.copy2(path, backup)
    except OSError:
        pass


def load_settings() -> dict:
    with _SETTINGS_LOCK:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        if not CONFIG_FILE.exists():
            defaults = copy.deepcopy(DEFAULT_SETTINGS)
            save_settings(defaults)
            return copy.deepcopy(defaults)
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    _backup_corrupt_file(CONFIG_FILE)
                    return copy.deepcopy(DEFAULT_SETTINGS)
                merged = copy.deepcopy(DEFAULT_SETTINGS)
                merged.update(copy.deepcopy(data))
                return merged
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.01 * (attempt + 1))
            except json.JSONDecodeError:
                _backup_corrupt_file(CONFIG_FILE)
                return copy.deepcopy(DEFAULT_SETTINGS)
            except Exception:
                return copy.deepcopy(DEFAULT_SETTINGS)
        if last_err is not None:
            return copy.deepcopy(DEFAULT_SETTINGS)
        return copy.deepcopy(DEFAULT_SETTINGS)


def save_settings(settings: dict) -> None:
    with _SETTINGS_LOCK:
        _atomic_write_json(CONFIG_FILE, settings, indent=4)
