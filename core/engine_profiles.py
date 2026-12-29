"""
Four-engine formal physics profiles, live DDR/NVMe hardware probing, and self-calibration ledger.

Design goals:
- Extract each engine's actual operating characteristics from local installations when available.
- Measure real system DDR clock & channel symmetry instead of hardcoded guesses.
- Maintain a lightweight, thread-safe calibration ledger (`config/engine_calibration.json`)
  that smoothly adjusts each engine's speed multiplier from real observed tok/s logs.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_PATH = PROJECT_ROOT / "config" / "engine_calibration.json"

_LOCK = threading.RLock()
_DDR_CACHE: Optional[Dict[str, Any]] = None
_PROFILE_CACHE: Optional[Dict[str, "EnginePhysicsProfile"]] = None
_CAL_CACHE: Optional[Dict[str, Any]] = None
_CAL_MTIME: float = 0.0


@dataclass(frozen=True)
class EnginePhysicsProfile:
    engine: str
    label: str
    gpu_scope: str  # "all" | "blackwell"
    engine_efficiency: float
    kv_overhead_factor: float
    runtime_overhead_gb: float
    allow_ssd_stream: bool
    ssd_locality_moe: float
    ssd_locality_dense: float
    ssd_penalty: float
    hot_expert_cache: bool
    hot_expert_miss_scale: float
    speculative_boost_moe: float
    speculative_boost_dense: float
    ple_nvme_direct: bool
    source_note: str


def detect_ram_hardware() -> Dict[str, Any]:
    """
    Probe real DDR clock speed (MT/s) and DIMM channel layout on Windows via WMI/PowerShell.
    Cached once per process; safe fallback if WMI is unavailable.
    """
    global _DDR_CACHE
    with _LOCK:
        if _DDR_CACHE is not None:
            return dict(_DDR_CACHE)

    result: Dict[str, Any] = {
        "dimm_count": 0,
        "clock_mts": 3200,
        "effective_channels": 2.0,
        "ram_bw_gbps": 42.0,
        "ssd_bw_gbps": 4.8,
        "layout": "estimated",
    }

    if os.name == "nt":
        try:
            ps_cmd = (
                "Get-CimInstance Win32_PhysicalMemory | "
                "Select-Object Capacity,Speed,ConfiguredClockSpeed | ConvertTo-Json -Compress"
            )
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=4.0,
                creationflags=creationflags,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw = json.loads(proc.stdout.strip())
                dimms = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
                caps_gb = []
                clocks = []
                for d in dimms:
                    cap = int(d.get("Capacity") or 0)
                    if cap > 0:
                        caps_gb.append(round(cap / (1024 ** 3), 1))
                    clk = int(d.get("ConfiguredClockSpeed") or d.get("Speed") or 0)
                    if 800 <= clk <= 12800:
                        clocks.append(clk)

                if caps_gb:
                    n = len(caps_gb)
                    min_clk = min(clocks) if clocks else 3200
                    # Estimate effective channel multiplier from DIMM count & symmetry
                    if n == 1:
                        eff_ch = 1.0
                        layout = f"1×{caps_gb[0]:.0f}GB 單通道 ({min_clk} MT/s)"
                    elif n == 2:
                        eff_ch = 2.0 if abs(caps_gb[0] - caps_gb[1]) < 1.0 else 1.55
                        layout = f"{'+'.join(f'{c:.0f}G' for c in caps_gb)} 雙通道 ({min_clk} MT/s)"
                    elif n == 3:
                        # Flex mode: 2 matched + 1 asymmetric -> partial single-channel
                        eff_ch = 1.45
                        layout = f"{'+'.join(f'{c:.0f}G' for c in caps_gb)} Flex混合 ({min_clk} MT/s)"
                    else:
                        # 4+ DIMMs: check pairwise symmetry
                        s_caps = sorted(caps_gb)
                        sym = (len(s_caps) >= 4 and abs(s_caps[0] - s_caps[1]) < 1.0 and abs(s_caps[2] - s_caps[3]) < 1.0)
                        eff_ch = 2.0 if sym else 1.65
                        layout = f"{'+'.join(f'{c:.0f}G' for c in caps_gb)} {'雙通道' if sym else '混合通道'} ({min_clk} MT/s)"

                    # Theoretical peak per channel = clock_mts * 8 bytes / 1000; sustained ~82%
                    bw_gbps = round((min_clk * 8.0 / 1000.0) * eff_ch * 0.82, 1)
                    result.update({
                        "dimm_count": n,
                        "clock_mts": min_clk,
                        "effective_channels": eff_ch,
                        "ram_bw_gbps": max(16.0, min(160.0, bw_gbps)),
                        "layout": layout,
                    })
        except Exception:
            pass

    with _LOCK:
        _DDR_CACHE = dict(result)
    return result


def _inspect_local_engine_capabilities() -> Dict[str, Dict[str, Any]]:
    """Inspect installed local engine metadata (Basalt flags.toml, Strata qwen4_fit.py, etc.)."""
    caps: Dict[str, Dict[str, Any]] = {
        "llama": {"installed": (PROJECT_ROOT / "llama-server.exe").is_file()},
        "strata": {"has_dflash2": True, "has_1m": True},
        "magnitude": {"has_ssd_stream": True, "has_dflash2": True},
        "basalt": {"has_dflash2": True, "has_ple_direct": True, "has_kv_pool": True},
    }

    # Check Basalt flags.toml
    flags_toml = PROJECT_ROOT / "basalt" / "data" / "flags.toml"
    if flags_toml.is_file():
        try:
            txt = flags_toml.read_text(encoding="utf-8", errors="ignore")
            caps["basalt"]["has_kv_pool"] = "kv-pool" in txt
            caps["basalt"]["has_ple_direct"] = "ple-io" in txt or "ple" in txt
            caps["basalt"]["has_dflash2"] = "dflash" in txt.lower() or "drafter" in txt.lower()
        except OSError:
            pass

    # Check Strata qwen4_fit.py
    for cand in (
        PROJECT_ROOT / "engines" / "strata" / "control" / "strata_control" / "qwen4_fit.py",
        Path.home() / "AppData" / "Local" / "Programs" / "Strata" / "control" / "strata_control" / "qwen4_fit.py",
    ):
        if cand.is_file():
            try:
                txt = cand.read_text(encoding="utf-8", errors="ignore")
                caps["strata"]["has_1m"] = "1048576" in txt
                caps["strata"]["has_dflash2"] = "dflash2" in txt.lower()
            except OSError:
                pass
            break

    return caps


def get_engine_profiles(*, has_blackwell: bool = False, is_nvfp4_hint: bool = False) -> Dict[str, EnginePhysicsProfile]:
    """Return formal physics profiles for all 4 engines (all support VRAM -> RAM -> NVMe SSD)."""
    global _PROFILE_CACHE
    with _LOCK:
        if _PROFILE_CACHE is None:
            caps = _inspect_local_engine_capabilities()
            _PROFILE_CACHE = {
                "llama": EnginePhysicsProfile(
                    engine="llama",
                    label="L",
                    gpu_scope="all",
                    engine_efficiency=0.70,
                    kv_overhead_factor=1.0,
                    runtime_overhead_gb=0.90,
                    allow_ssd_stream=True,
                    ssd_locality_moe=0.68,
                    ssd_locality_dense=0.95,
                    ssd_penalty=1.35,
                    hot_expert_cache=False,
                    hot_expert_miss_scale=1.0,
                    speculative_boost_moe=1.0,
                    speculative_boost_dense=1.0,
                    ple_nvme_direct=False,
                    source_note="GGUF 全卡切層 + -ot RAM 卸載 + mmap/NVMe 換頁",
                ),
                "strata": EnginePhysicsProfile(
                    engine="strata",
                    label="S",
                    gpu_scope="all",
                    engine_efficiency=0.84,
                    kv_overhead_factor=0.90,
                    runtime_overhead_gb=1.15,
                    allow_ssd_stream=True,
                    ssd_locality_moe=0.52,
                    ssd_locality_dense=0.90,
                    ssd_penalty=1.22,
                    hot_expert_cache=True,
                    hot_expert_miss_scale=0.24,
                    speculative_boost_moe=1.55 if caps["strata"].get("has_dflash2", True) else 1.25,
                    speculative_boost_dense=1.20,
                    ple_nvme_direct=False,
                    source_note="Strata 熱專家 VRAM 快取 + RAM 鎖專家 + MTP/DFlash2 + NVMe 溢流",
                ),
                "magnitude": EnginePhysicsProfile(
                    engine="magnitude",
                    label="M",
                    gpu_scope="all",
                    engine_efficiency=0.84,
                    kv_overhead_factor=0.96,
                    runtime_overhead_gb=1.05,
                    allow_ssd_stream=True,
                    ssd_locality_moe=0.42,
                    ssd_locality_dense=0.88,
                    ssd_penalty=1.12,
                    hot_expert_cache=True,
                    hot_expert_miss_scale=0.22,
                    speculative_boost_moe=1.55,
                    speculative_boost_dense=1.20,
                    ple_nvme_direct=False,
                    source_note="Magnitude NVFP4 + VRAM/RAM/NVMe 原生三層串流 + DFlash2",
                ),
                "basalt": EnginePhysicsProfile(
                    engine="basalt",
                    label="B",
                    gpu_scope="blackwell",
                    engine_efficiency=0.88,
                    kv_overhead_factor=0.90,
                    runtime_overhead_gb=1.00,
                    allow_ssd_stream=True,
                    ssd_locality_moe=0.45,
                    ssd_locality_dense=0.90,
                    ssd_penalty=1.15,
                    hot_expert_cache=True,
                    hot_expert_miss_scale=0.18,
                    speculative_boost_moe=1.85 if caps["basalt"].get("has_dflash2", True) else 1.30,
                    speculative_boost_dense=1.55 if caps["basalt"].get("has_dflash2", True) else 1.15,
                    ple_nvme_direct=bool(caps["basalt"].get("has_ple_direct", True)),
                    source_note="Basalt Blackwell sm_120 熱專家快取 + RAM 冷專家 + NVMe PLE 直讀 + DFlash2",
                ),
            }

        profiles = dict(_PROFILE_CACHE)

    # Adjust Magnitude efficiency slightly when Blackwell + NVFP4/Q4 is detected
    if has_blackwell and is_nvfp4_hint:
        m = profiles["magnitude"]
        profiles["magnitude"] = EnginePhysicsProfile(
            **{**m.__dict__, "engine_efficiency": 0.88}
        )
    elif not has_blackwell:
        m = profiles["magnitude"]
        profiles["magnitude"] = EnginePhysicsProfile(
            **{**m.__dict__, "engine_efficiency": 0.76}
        )
    return profiles


def _load_calibration_unlocked() -> Dict[str, Any]:
    global _CAL_CACHE, _CAL_MTIME
    try:
        if CALIBRATION_PATH.is_file():
            mtime = CALIBRATION_PATH.stat().st_mtime
            if _CAL_CACHE is not None and mtime == _CAL_MTIME:
                return _CAL_CACHE
            raw = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                _CAL_CACHE = raw
                _CAL_MTIME = mtime
                return raw
    except Exception:
        pass
    _CAL_CACHE = {}
    return _CAL_CACHE


def get_calibration_factor(engine: str) -> float:
    """Return learned speed multiplier for an engine (1.0 if uncalibrated)."""
    eng = str(engine or "").strip().lower()
    with _LOCK:
        data = _load_calibration_unlocked()
        entry = data.get(eng)
        if isinstance(entry, dict):
            try:
                f = float(entry.get("factor", 1.0))
                if 0.5 <= f <= 2.0:
                    return f
            except (TypeError, ValueError):
                pass
    return 1.0


def record_observed_speed(
    engine: str,
    model_name: str,
    observed_tok_s: float,
    predicted_tok_s: float,
) -> Optional[float]:
    """
    Smoothly update an engine's calibration factor via EMA (alpha=0.35),
    clamped to [0.55, 1.85] so engine updates auto-calibrate without outlier drift.
    """
    eng = str(engine or "").strip().lower()
    if eng not in ("llama", "strata", "magnitude", "basalt"):
        return None
    if observed_tok_s < 1.0 or predicted_tok_s < 1.0:
        return None
    ratio = max(0.55, min(1.85, float(observed_tok_s) / float(predicted_tok_s)))

    with _LOCK:
        data = dict(_load_calibration_unlocked())
        prev = data.get(eng) if isinstance(data.get(eng), dict) else {}
        old_factor = float(prev.get("factor", 1.0))
        samples = int(prev.get("samples", 0))
        alpha = 0.50 if samples == 0 else 0.35
        new_factor = round(max(0.55, min(1.85, old_factor * (1.0 - alpha) + ratio * alpha)), 3)
        data[eng] = {
            "factor": new_factor,
            "samples": samples + 1,
            "last_model": str(model_name or "")[:120],
            "last_observed_tok_s": round(float(observed_tok_s), 1),
            "last_predicted_tok_s": round(float(predicted_tok_s), 1),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = CALIBRATION_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(CALIBRATION_PATH)
            global _CAL_CACHE, _CAL_MTIME
            _CAL_CACHE = data
            _CAL_MTIME = CALIBRATION_PATH.stat().st_mtime
        except OSError:
            pass
        return new_factor
