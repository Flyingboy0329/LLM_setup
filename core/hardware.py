import os
import sys
import time
import shutil
import threading
import subprocess
from typing import List, Dict, Any, Optional

PRIMARY_GPU_MIN_RESERVE_MB = 1024
SECONDARY_GPU_DEFAULT_RESERVE_MB = 512
SECONDARY_GPU_MAX_RESERVE_MB = 512


def find_nvidia_smi() -> str:
    """動態定位 nvidia-smi 執行檔，避免依賴特定系統環境變數"""
    smi_path = shutil.which("nvidia-smi")
    if smi_path:
        return smi_path

    candidate_paths = [
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        r"C:\Windows\SysWOW64\nvidia-smi.exe",
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return path

    return ""


_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE_DATA: Optional[List[Dict[str, Any]]] = None
_GPU_CACHE_TS: float = 0.0


def _parse_int_field(val: str, default: int = 0) -> int:
    try:
        return int(round(float(val)))
    except (ValueError, TypeError):
        return default


def _parse_float_field(val: str) -> Optional[float]:
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def get_nvidia_gpus(*, cache_ttl: float = 0.0) -> List[Dict[str, Any]]:
    """
    Query NVIDIA GPUs via nvidia-smi.
    When cache_ttl > 0, returns a shallow copy of recent results within TTL
    to avoid blocking the UI thread on repeated model/context switches.
    """
    global _GPU_CACHE_DATA, _GPU_CACHE_TS
    if cache_ttl > 0.0:
        now = time.monotonic()
        with _GPU_CACHE_LOCK:
            if _GPU_CACHE_DATA is not None and (now - _GPU_CACHE_TS) <= cache_ttl:
                return [dict(g) for g in _GPU_CACHE_DATA]
    """動態取得所有 GPU 的詳細硬體遙測資料 (支援 CLI 與 pynvml 雙軌機制)"""
    smi_executable = find_nvidia_smi()

    if smi_executable:
        cmd = [
            smi_executable,
            "--query-gpu=index,name,memory.total,memory.free,temperature.gpu,compute_cap",
            "--format=csv,noheader,nounits",
        ]
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            output = subprocess.check_output(
                cmd,
                encoding="utf-8",
                errors="replace",
                timeout=3,
                creationflags=creationflags,
            ).strip()
            if output:
                gpus = []
                for line in output.split("\n"):
                    if not line.strip():
                        continue
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 5:
                        idx = _parse_int_field(parts[0], len(gpus))
                        total_mb = max(0, _parse_int_field(parts[2], 0))
                        free_mb = max(0, _parse_int_field(parts[3], 0))
                        temp_val = _parse_int_field(parts[4], 0)
                        cc_val: Optional[float] = _parse_float_field(parts[5]) if len(parts) >= 6 else None
                        gpus.append({
                            "index": idx,
                            "name": parts[1],
                            "total_mb": total_mb,
                            "free_mb": free_mb,
                            "total_gb": round(total_mb / 1024, 1),
                            "temp": temp_val,
                            "compute_cap": cc_val,
                        })
                with _GPU_CACHE_LOCK:
                    _GPU_CACHE_DATA = [dict(g) for g in gpus]
                    _GPU_CACHE_TS = time.monotonic()
                return gpus
        except Exception as e:
            print(f"[WARN] nvidia-smi CLI 查詢失敗，嘗試切換備援: {e}")

    try:
        import pynvml

        nvml_inited = False
        try:
            pynvml.nvmlInit()
            nvml_inited = True
            device_count = pynvml.nvmlDeviceGetCount()
            gpus = []
            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                try:
                    temp = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
                except Exception:
                    temp = 0

                total_mb = int(mem_info.total / (1024 ** 2))
                free_mb = int(mem_info.free / (1024 ** 2))
                cc_val: Optional[float] = None
                try:
                    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                    cc_val = float(f"{major}.{minor}")
                except Exception:
                    cc_val = None
                gpus.append({
                    "index": i,
                    "name": name,
                    "total_mb": total_mb,
                    "free_mb": free_mb,
                    "total_gb": round(total_mb / 1024, 1),
                    "temp": temp,
                    "compute_cap": cc_val,
                })
            with _GPU_CACHE_LOCK:
                _GPU_CACHE_DATA = [dict(g) for g in gpus]
                _GPU_CACHE_TS = time.monotonic()
            return gpus
        finally:
            if nvml_inited:
                try:
                    pynvml.nvmlShutdown()
                except Exception:
                    pass
    except Exception as e:
        print(f"[WARN] 原生 NVML 驅動調用未果: {e}")

    with _GPU_CACHE_LOCK:
        _GPU_CACHE_DATA = []
        _GPU_CACHE_TS = time.monotonic()
    return []


def is_blackwell_gpu(gpu: Dict[str, Any]) -> bool:
    """Return True when a GPU is NVIDIA Blackwell (sm_120+ / compute_cap >= 12.0)."""
    cc = gpu.get("compute_cap")
    if cc is not None:
        try:
            return float(cc) >= 12.0
        except (ValueError, TypeError):
            pass
    name = str(gpu.get("name") or "").lower()
    return any(tok in name for tok in ("rtx 50", "blackwell", "gb10", "gb20"))


def partition_blackwell_gpus(
    gpus: List[Dict[str, Any]],
    *,
    primary_reserve_mb: int = PRIMARY_GPU_MIN_RESERVE_MB,
    secondary_reserve_mb: int = SECONDARY_GPU_DEFAULT_RESERVE_MB,
) -> Dict[str, Any]:
    """Split detected GPUs into Blackwell-supported vs unsupported cards."""
    supported: List[Dict[str, Any]] = []
    unsupported: List[Dict[str, Any]] = []
    for pos, g in enumerate(gpus or []):
        item = dict(g)
        item.setdefault("index", pos)
        if is_blackwell_gpu(item):
            supported.append(item)
        else:
            unsupported.append(item)

    # Align VRAM reservation calculation with plan_multi_gpu_vram to eliminate reserve discrepancies
    bw_plan = plan_multi_gpu_vram(
        supported,
        primary_gpu_index=0,
        primary_reserve_mb=primary_reserve_mb,
        secondary_reserve_mb=secondary_reserve_mb,
    )
    total_supported_mb = sum(int(a["total_mb"]) for a in bw_plan["gpu_allocations"])
    usable_supported_mb = int(bw_plan["total_usable_mb"])
    return {
        "supported": supported,
        "unsupported": unsupported,
        "supported_indices": [int(g["index"]) for g in supported],
        "total_supported_mb": total_supported_mb,
        "total_supported_gb": round(total_supported_mb / 1024, 2),
        "usable_supported_mb": usable_supported_mb,
        "usable_supported_gb": round(usable_supported_mb / 1024, 2),
    }


def get_recommended_context_size(model_file_size_gb: float, total_vram_gb: float) -> int:
    """
    IE 動態平衡算式：
    剩餘顯存 = 總顯存 - 模型權重 - CUDA 基礎底噪 (約 1.5G)
    """
    if total_vram_gb <= 0:
        return 4096

    usable_vram = total_vram_gb - 1.5
    remaining_for_kv = usable_vram - model_file_size_gb

    if remaining_for_kv >= 10.0:
        return 32768
    elif remaining_for_kv >= 5.0:
        return 16384
    elif remaining_for_kv >= 2.0:
        return 8192
    elif remaining_for_kv >= 0.8:
        return 4096
    else:
        return 2048


def plan_multi_gpu_vram(
    gpus: List[Dict[str, Any]],
    *,
    primary_gpu_index: int = 0,
    primary_reserve_mb: int = PRIMARY_GPU_MIN_RESERVE_MB,
    secondary_reserve_mb: int = SECONDARY_GPU_DEFAULT_RESERVE_MB,
    model_vram_mb: Optional[int] = None,
) -> Dict[str, Any]:
    """
    R3 多 GPU VRAM 預留規劃：
    - 主 GPU (Slot 1 / primary_gpu_index) 永遠固定保留 >= 1024 MiB (1.0 GB)
    - 副 GPU 允許塞滿 (0 MiB) 或保留最多 512 MiB (0.5 GB)，預設 512 MiB
    - 若指定 model_vram_mb，優先填滿副 GPU 可用容量，剩餘需求再分配給主 GPU
    """
    effective_primary_reserve = max(PRIMARY_GPU_MIN_RESERVE_MB, int(primary_reserve_mb))
    effective_secondary_reserve = max(0, min(SECONDARY_GPU_MAX_RESERVE_MB, int(secondary_reserve_mb)))

    if not gpus:
        return {
            "primary_gpu": None,
            "primary_reserve_mb": effective_primary_reserve,
            "secondary_reserve_mb": effective_secondary_reserve,
            "gpu_allocations": [],
            "total_usable_mb": 0,
            "total_usable_gb": 0.0,
            "tensor_split": None,
            "strata_gpu_order": [],
            "strata_gpu_roles": {},
            "vram_reserve_mib": effective_primary_reserve,
        }

    normalized = []
    for pos, g in enumerate(gpus):
        idx = int(g.get("index", pos))
        total_mb = int(g.get("total_mb") or round(float(g.get("total_gb", 0)) * 1024))
        normalized.append({
            "index": idx,
            "name": str(g.get("name", f"GPU {idx}")),
            "total_mb": max(0, total_mb),
        })

    normalized.sort(key=lambda item: item["index"])
    available_indices = {item["index"] for item in normalized}
    actual_primary = int(primary_gpu_index) if int(primary_gpu_index) in available_indices else normalized[0]["index"]

    allocations: List[Dict[str, Any]] = []
    for item in normalized:
        idx = item["index"]
        is_primary = idx == actual_primary
        reserved_mb = effective_primary_reserve if is_primary else effective_secondary_reserve
        usable_mb = max(0, item["total_mb"] - reserved_mb)
        allocations.append({
            "index": idx,
            "name": item["name"],
            "role": "main" if is_primary else "helper",
            "total_mb": item["total_mb"],
            "reserved_mb": reserved_mb,
            "usable_mb": usable_mb,
            "allocated_mb": usable_mb if model_vram_mb is None else 0,
            "reserved_gb": round(reserved_mb / 1024, 2),
            "usable_gb": round(usable_mb / 1024, 2),
        })

    if model_vram_mb is not None and int(model_vram_mb) > 0:
        remaining = int(model_vram_mb)
        for alloc in allocations:
            if alloc["role"] != "main":
                take = min(alloc["usable_mb"], remaining)
                alloc["allocated_mb"] = take
                remaining -= take
        for alloc in allocations:
            if alloc["role"] == "main":
                take = min(alloc["usable_mb"], remaining)
                alloc["allocated_mb"] = take
                remaining -= take

    total_usable_mb = sum(a["usable_mb"] for a in allocations)
    tensor_split = (
        ",".join(str(max(0, a["usable_mb"])) for a in allocations)
        if len(allocations) >= 2
        else None
    )
    strata_gpu_order = [a["index"] for a in allocations if a["role"] != "main"] + [
        a["index"] for a in allocations if a["role"] == "main"
    ]
    strata_gpu_roles = {str(a["index"]): a["role"] for a in allocations}

    return {
        "primary_gpu": actual_primary,
        "primary_reserve_mb": effective_primary_reserve,
        "secondary_reserve_mb": effective_secondary_reserve,
        "gpu_allocations": allocations,
        "total_usable_mb": total_usable_mb,
        "total_usable_gb": round(total_usable_mb / 1024, 2),
        "tensor_split": tensor_split,
        "strata_gpu_order": strata_gpu_order,
        "strata_gpu_roles": strata_gpu_roles,
        "vram_reserve_mib": effective_primary_reserve,
    }


def calculate_hardware_plan(
    gpus: List[Dict[str, Any]],
    custom_ctx: int = 32768,
    *,
    primary_reserve_mb: int = PRIMARY_GPU_MIN_RESERVE_MB,
    secondary_reserve_mb: int = SECONDARY_GPU_DEFAULT_RESERVE_MB,
    model_vram_mb: Optional[int] = None,
) -> Dict[str, Any]:
    """
    雙卡與單卡算力分流最佳化策略：
    - 整合 R3 多 GPU VRAM 預留規劃（主卡 >= 1024 MiB，副卡 0..512 MiB）
    - 完整保留既有回傳鍵（tier, ngl, main_gpu, tensor_split, desc）
    """
    vram_plan = plan_multi_gpu_vram(
        gpus,
        primary_gpu_index=0,
        primary_reserve_mb=primary_reserve_mb,
        secondary_reserve_mb=secondary_reserve_mb,
        model_vram_mb=model_vram_mb,
    )
    gpu_count = len(vram_plan["gpu_allocations"])

    if gpu_count >= 2:
        plan = {
            "tier": "V5-D28 (副卡滿載 / 主卡留 1GB 雙卡戰略版)",
            "ngl": 99,
            "main_gpu": vram_plan["primary_gpu"],
            "tensor_split": vram_plan["tensor_split"],
            "desc": (
                f"優先填滿副卡 (預留 {vram_plan['secondary_reserve_mb']} MiB)，"
                f"主卡 GPU {vram_plan['primary_gpu']} 固定保留 {vram_plan['primary_reserve_mb']} MiB"
            ),
        }
    elif gpu_count == 1:
        only_gpu = vram_plan["gpu_allocations"][0]
        vram = round(only_gpu["total_mb"] / 1024, 1)
        plan = {
            "tier": f"V3-S{int(vram)} (單卡直推版)",
            "ngl": 99,
            "main_gpu": vram_plan["primary_gpu"],
            "tensor_split": None,
            "desc": (
                f"單卡模式運行，總顯存: {vram} GB "
                f"(保留 {vram_plan['primary_reserve_mb']} MiB)"
            ),
        }
    else:
        plan = {
            "tier": "CPU-ONLY (純計算機模式)",
            "ngl": 0,
            "main_gpu": 0,
            "tensor_split": None,
            "desc": "未檢測到可用的 NVIDIA GPU，切換至純 CPU 推論",
        }

    plan.update(vram_plan)
    return plan


def get_system_memory_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) using psutil when available."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return round(vm.total / (1024 ** 3), 2), round(vm.available / (1024 ** 3), 2)
    except Exception:
        return 32.0, 18.0


def estimate_vram_audit(
    backend: str,
    model_size_gb: float,
    ctx_size: int,
    gpus: List[Dict[str, Any]],
    *,
    n_slot: int = 1,
    kv_type: str = "int8",
    primary_reserve_mb: int = PRIMARY_GPU_MIN_RESERVE_MB,
    secondary_reserve_mb: int = SECONDARY_GPU_DEFAULT_RESERVE_MB,
    ram_offload_gb: float = 0.0,
    total_ram_gb: Optional[float] = None,
    available_ram_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """
    共用的 VRAM CONSUMPTION ANALYZER 試算器，支援 llama.cpp 與 Strata（含 n_slot 並發 KV 倍率）。
    """
    kv_key = str(kv_type or "int8").strip().lower()
    kv_gb_per_1k = {
        "fp16": 0.136,
        "f16": 0.136,
        "bf16": 0.136,
        "fp8": 0.068,
        "int8": 0.068,
        "q8_0": 0.068,
        "k8v4": 0.051,
        "q4_0": 0.036,
    }.get(kv_key, 0.068)

    effective_slots = max(1, int(n_slot))
    effective_ctx = max(0, int(ctx_size))
    target_gpus = gpus
    excluded_gpus: List[Dict[str, Any]] = []
    backend_low = str(backend).strip().lower()
    if backend_low == "basalt":
        bw = partition_blackwell_gpus(
            gpus,
            primary_reserve_mb=primary_reserve_mb,
            secondary_reserve_mb=secondary_reserve_mb,
        )
        target_gpus = bw["supported"]
        excluded_gpus = bw["unsupported"]

    has_target_gpu = bool(target_gpus)
    kv_cache_gb = round((effective_ctx / 1024.0) * kv_gb_per_1k * effective_slots, 2)
    runtime_overhead_gb = 1.15 if has_target_gpu else 0.0
    model_gb = max(0.0, float(model_size_gb))
    total_estimate_gb = round(model_gb + kv_cache_gb + runtime_overhead_gb, 2)

    vram_plan = plan_multi_gpu_vram(
        target_gpus,
        primary_gpu_index=0,
        primary_reserve_mb=primary_reserve_mb,
        secondary_reserve_mb=secondary_reserve_mb,
        model_vram_mb=int(round(total_estimate_gb * 1024)),
    )

    total_physical_mb = sum(a["total_mb"] for a in vram_plan["gpu_allocations"])
    total_physical_gb = round(total_physical_mb / 1024, 2)
    total_usable_gb = vram_plan["total_usable_gb"]
    remaining_usable_gb = round(total_usable_gb - total_estimate_gb, 2)
    remaining_physical_gb = round(total_physical_gb - total_estimate_gb, 2)

    if total_ram_gb is None or available_ram_gb is None:
        sys_tot, sys_avail = get_system_memory_gb()
        if total_ram_gb is None:
            total_ram_gb = sys_tot
        if available_ram_gb is None:
            available_ram_gb = sys_avail

    vram_used_gb = round(min(total_usable_gb, total_estimate_gb), 2)
    vram_spill_gb = round(max(0.0, total_estimate_gb - total_usable_gb), 2)
    ram_offload_val = round(max(0.0, float(ram_offload_gb)), 2)
    ram_demand_gb = round(ram_offload_val + vram_spill_gb, 2)
    avail_ram_val = round(max(0.0, float(available_ram_gb)), 2)
    tot_ram_val = round(max(0.0, float(total_ram_gb)), 2)
    ram_used_gb = round(min(avail_ram_val, ram_demand_gb), 2)
    ssd_spill_gb = round(max(0.0, ram_demand_gb - avail_ram_val), 2)

    if not has_target_gpu:
        if backend_low == "basalt" or ssd_spill_gb > 0.0:
            status = "red"
        elif (avail_ram_val - ram_demand_gb) >= 2.0:
            status = "green"
        else:
            status = "yellow"
    elif remaining_usable_gb >= 2.0:
        status = "green"
    elif remaining_usable_gb >= 0.0:
        status = "yellow"
    else:
        status = "red"

    return {
        "backend": backend,
        "model_size_gb": round(model_gb, 2),
        "ctx_size": effective_ctx,
        "n_slot": effective_slots,
        "kv_type": kv_key,
        "kv_cache_gb": kv_cache_gb,
        "runtime_overhead_gb": runtime_overhead_gb,
        "total_estimate_gb": total_estimate_gb,
        "total_physical_gb": total_physical_gb,
        "total_usable_gb": total_usable_gb,
        "remaining_usable_gb": remaining_usable_gb,
        "remaining_physical_gb": remaining_physical_gb,
        "vram_used_gb": vram_used_gb,
        "vram_spill_gb": vram_spill_gb,
        "ram_offload_gb": ram_offload_val,
        "ram_demand_gb": ram_demand_gb,
        "ram_used_gb": ram_used_gb,
        "available_ram_gb": avail_ram_val,
        "total_ram_gb": tot_ram_val,
        "ssd_spill_gb": ssd_spill_gb,
        "excluded_gpus": excluded_gpus,
        "status": status,
        **vram_plan,
    }
