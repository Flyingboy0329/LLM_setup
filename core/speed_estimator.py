from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, Iterable, List, Optional

from core.basalt_runner import (
    get_basalt_variant_meta,
    normalize_basalt_variant,
    partition_basalt_gpus,
)
from core.engine_profiles import (
    EnginePhysicsProfile,
    detect_ram_hardware,
    get_calibration_factor,
    get_engine_profiles,
)


@dataclass(frozen=True)
class ModelSpecs:
    total_params_b: float
    active_params_b: float
    is_moe: bool
    quant_bits: float
    has_vision: bool


@dataclass(frozen=True)
class EngineSpeedEstimate:
    engine: str
    label: str
    tok_s: float
    tier: str  # "green" (>=51), "yellow" (20..50), "red" (<20 or oob)
    oob: bool
    supported: bool
    ram_spill_gb: float
    vram_used_gb: float
    usable_vram_gb: float
    note: str
    ssd_spill_gb: float = 0.0
    ram_bw_gbps: float = 42.0

    @property
    def badge_text(self) -> str:
        if not self.supported:
            return f"{self.label} N/A"
        if self.oob:
            return f"{self.label} OOM"
        return f"{self.label} {int(round(self.tok_s))} t/s"


_GPU_BW_TABLE = (
    ("5090", 1792.0),
    ("5080", 960.0),
    ("5070 TI", 896.0),
    ("5070", 672.0),
    ("5060 TI", 448.0),
    ("5060", 448.0),
    ("4090", 1008.0),
    ("4080", 717.0),
    ("4070 TI", 504.0),
    ("4070", 504.0),
    ("4060 TI", 288.0),
    ("4060", 272.0),
    ("3090", 936.0),
    ("3080", 760.0),
    ("3070", 448.0),
    ("3060 TI", 448.0),
    ("3060", 360.0),
)


def estimate_gpu_bandwidth_gbps(gpu_name: str, total_gb: float = 0.0) -> float:
    upper = (gpu_name or "").upper()
    for token, bw in _GPU_BW_TABLE:
        if token in upper:
            return bw
    if total_gb >= 24.0:
        return 850.0
    if total_gb >= 16.0:
        return 450.0
    return 320.0


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _gpu_total_gb(g: Dict[str, Any]) -> float:
    gb = _safe_float(g.get("total_gb"), 0.0)
    if gb > 0.0:
        return gb
    mb = _safe_float(g.get("total_mb"), 0.0)
    if mb > 0.0:
        return mb / 1024.0
    return 0.0


def _parse_quant_bits(name: str) -> float:
    upper = (name or "").upper()
    bpw_match = re.search(r"(\d+(?:\.\d+)?)\s*BPW", upper)
    if bpw_match:
        val = _safe_float(bpw_match.group(1), 0.0)
        if 0.5 <= val <= 32.0:
            return val
    if any(k in upper for k in ("BF16", "FP16", "F16")):
        return 16.0
    if any(k in upper for k in ("NVFP4", "MXFP4", "FP4")):
        return 4.3
    if any(k in upper for k in ("Q8_0", "MXFP8", "FP8", "INT8", "Q8")):
        return 8.0
    if "Q6_K" in upper:
        return 6.5
    if "Q5_K" in upper:
        return 5.5
    if any(k in upper for k in ("Q4_K", "Q4_0", "IQ4", "INT4")):
        return 4.3
    if any(k in upper for k in ("Q3_K", "IQ3")):
        return 3.5
    if any(k in upper for k in ("Q2_K", "IQ2", "UD-Q2")):
        return 2.6
    if "IQ1" in upper:
        return 1.7
    return 4.5


def parse_model_hints(
    name: str,
    size_gb: float,
    config: Optional[Dict[str, Any]] = None,
) -> ModelSpecs:
    upper = (name or "").upper()
    quant_bits = _parse_quant_bits(upper)
    has_vision = any(k in upper for k in ("VL", "VISION", "MMPROJ", "GEMMA-4", "GEMMA 4", "GEMMA4"))

    total_b = 0.0
    active_b = 0.0
    is_moe = False

    # Check MoE pattern like 35B-A3B, 26B-A4B, 120B-A12B
    moe_match = re.search(r"(\d+(?:\.\d+)?)\s*B[-_ ]A(\d+(?:\.\d+)?)\s*B?", upper)
    if moe_match:
        total_b = float(moe_match.group(1))
        active_b = float(moe_match.group(2))
        is_moe = True
    else:
        mix_match = re.search(r"(\d+)\s*[Xx]\s*(\d+(?:\.\d+)?)\s*B", upper)
        if mix_match:
            experts = float(mix_match.group(1))
            per_b = float(mix_match.group(2))
            total_b = experts * per_b
            active_b = min(total_b, per_b * 2.0)
            is_moe = True
        else:
            b_match = re.search(r"(\d+(?:\.\d+)?)\s*B(?:\b|[-_])", upper)
            if b_match:
                total_b = float(b_match.group(1))
                active_b = total_b

    # Known Basalt/modern MoE families whose filenames may omit "-AxB"
    if not is_moe:
        if "MISTRAL-5-NANO" in upper or "MISTRAL5" in upper:
            is_moe = True
            total_b = total_b or 110.0
            active_b = 6.0
        elif "DEEPSEEK-V4" in upper or "DEEPSEEK4" in upper:
            is_moe = True
            total_b = total_b or 100.0
            active_b = 8.0
        elif "QWEN3.8-FLASH" in upper:
            is_moe = True
            total_b = total_b or 80.0
            active_b = 5.0
        elif "HY4-FLASH" in upper or "ERNIE-5.5" in upper:
            is_moe = True
            total_b = total_b or 40.0
            active_b = 4.0

    if isinstance(config, dict):
        cfg_src = config
        if not (cfg_src.get("num_local_experts") or cfg_src.get("num_experts")):
            for sub_k in ("text_config", "llm_config", "model_config"):
                sub = config.get(sub_k)
                if isinstance(sub, dict) and (sub.get("num_local_experts") or sub.get("num_experts")):
                    cfg_src = sub
                    break
        num_experts = _safe_float(cfg_src.get("num_local_experts") or cfg_src.get("num_experts"), 0.0)
        top_k = _safe_float(cfg_src.get("num_experts_per_tok"), 0.0)
        if num_experts > 1 and top_k >= 1:
            is_moe = True
            if total_b > 0 and active_b == total_b:
                # Approximate active fraction for MoE when filename lacked -AxB
                active_ratio = min(0.45, max(0.08, (top_k / num_experts) * 1.4))
                active_b = round(total_b * active_ratio, 2)

    safe_size_gb = max(0.0, _safe_float(size_gb, 0.0))
    if total_b <= 0 and safe_size_gb > 0:
        # Infer params from file size & quant bits
        total_b = max(1.0, (safe_size_gb * 8.0) / max(1.5, quant_bits))
        active_b = total_b

    if active_b <= 0:
        active_b = total_b

    return ModelSpecs(
        total_params_b=total_b,
        active_params_b=min(total_b, active_b),
        is_moe=is_moe,
        quant_bits=quant_bits,
        has_vision=has_vision,
    )


def _tier_for_speed(tok_s: float, oob: bool, supported: bool) -> str:
    if not supported or oob or tok_s < 20.0:
        return "red"
    if tok_s <= 50.0:
        return "yellow"
    return "green"


def _estimate_single_engine(
    *,
    engine: str,
    label: str,
    specs: ModelSpecs,
    size_gb: float,
    gpus: List[Dict[str, Any]],
    usable_ram_gb: float,
    ram_bw_gbps: float,
    ctx_len: int,
    n_slot: int,
    engine_efficiency: float,
    kv_overhead_factor: float,
    runtime_overhead_gb: float,
    supported: bool = True,
    unsupported_note: str = "",
    allow_ssd_stream: bool = True,
    ssd_bw_gbps: float = 4.8,
    profile: Optional[EnginePhysicsProfile] = None,
    calibration_factor: float = 1.0,
    model_name: str = "",
) -> EngineSpeedEstimate:
    if not supported or not gpus:
        # Pure CPU/RAM fallback if supported (e.g. llama.cpp without GPUs), else N/A
        if not supported:
            return EngineSpeedEstimate(
                engine=engine,
                label=label,
                tok_s=0.0,
                tier="red",
                oob=False,
                supported=False,
                ram_spill_gb=0.0,
                vram_used_gb=0.0,
                usable_vram_gb=0.0,
                note=unsupported_note or "硬體架構不支援此引擎",
                ssd_spill_gb=0.0,
                ram_bw_gbps=ram_bw_gbps,
            )

    usable_vram_gb = 0.0
    bw_weighted_sum = 0.0
    for idx, g in enumerate(gpus):
        total_g = _gpu_total_gb(g)
        reserve = 1.0 if idx == 0 else 0.5
        avail = max(0.0, total_g - reserve)
        usable_vram_gb += avail
        bw_weighted_sum += avail * estimate_gpu_bandwidth_gbps(str(g.get("name") or ""), total_g)

    valid_size_gb = _safe_float(size_gb, 0.0)
    if valid_size_gb <= 0.0:
        return EngineSpeedEstimate(
            engine=engine,
            label=label,
            tok_s=0.0,
            tier="red",
            oob=False,
            supported=False,
            ram_spill_gb=0.0,
            vram_used_gb=0.0,
            usable_vram_gb=round(usable_vram_gb, 1),
            note="模型檔案大小無效，無法估算速度",
            ssd_spill_gb=0.0,
            ram_bw_gbps=ram_bw_gbps,
        )

    avg_gpu_bw = (bw_weighted_sum / usable_vram_gb) if usable_vram_gb > 0 else 0.0

    # Basalt Qwen4 .basalt packs keep PLE n-gram tables on NVMe SSD (--ple-io direct = 0 GB VRAM/RAM)
    ple_nvme_direct = profile.ple_nvme_direct if profile is not None else (engine == "basalt")
    name_up = (model_name or "").upper()
    basalt_ple_ssd_gb = 0.0
    if ple_nvme_direct and specs.is_moe and valid_size_gb > 20.0 and ("QWEN4" in name_up or "Q4_LITE" in name_up):
        if specs.total_params_b <= 45.0:
            if valid_size_gb >= 52.0:
                basalt_ple_ssd_gb = 19.5
            elif valid_size_gb >= 38.0 and specs.quant_bits <= 5.0:
                basalt_ple_ssd_gb = 19.5
            else:
                basalt_ple_ssd_gb = 10.73

    effective_model_gb = max(0.2, valid_size_gb - basalt_ple_ssd_gb)

    # KV cache + runtime overhead estimation
    if engine in ("basalt", "strata") and specs.is_moe:
        kv_gb = max(0.3, (ctx_len / 8192.0) * max(1, n_slot) * 0.14 * kv_overhead_factor)
    else:
        kv_gb = max(0.4, (ctx_len / 8192.0) * max(1, n_slot) * (0.45 + 0.02 * min(40.0, specs.active_params_b)))
        kv_gb *= kv_overhead_factor
    total_needed_gb = effective_model_gb + kv_gb + runtime_overhead_gb

    total_mem_gb = usable_vram_gb + max(0.0, usable_ram_gb)
    if total_mem_gb <= 0.0 or (total_needed_gb > total_mem_gb and not allow_ssd_stream):
        return EngineSpeedEstimate(
            engine=engine,
            label=label,
            tok_s=0.0,
            tier="red",
            oob=True,
            supported=supported,
            ram_spill_gb=max(0.0, total_needed_gb - usable_vram_gb),
            vram_used_gb=usable_vram_gb,
            usable_vram_gb=round(usable_vram_gb, 1),
            note=f"需 {total_needed_gb:.1f} GB，超出顯卡+可用記憶體 ({total_mem_gb:.1f} GB)",
            ssd_spill_gb=0.0,
            ram_bw_gbps=ram_bw_gbps,
        )

    vram_used_gb = min(usable_vram_gb, total_needed_gb)
    after_vram_gb = max(0.0, total_needed_gb - vram_used_gb)
    ram_spill_gb = min(max(0.0, usable_ram_gb), after_vram_gb) if allow_ssd_stream else after_vram_gb
    ssd_spill_gb = max(0.0, after_vram_gb - ram_spill_gb) if allow_ssd_stream else 0.0

    # Bytes read per generated token
    active_ratio = (specs.active_params_b / specs.total_params_b) if specs.total_params_b > 0 else 1.0
    if specs.is_moe and engine in ("basalt", "strata", "magnitude"):
        active_weights_gb = max(0.6, (specs.active_params_b * specs.quant_bits) / 8.0) + 0.35 + (0.12 * kv_gb)
    else:
        overhead_gb = 0.75 if specs.is_moe else 0.25
        active_weights_gb = max(0.5, effective_model_gb * active_ratio) + overhead_gb + (0.18 * kv_gb)

    if total_needed_gb > 0:
        vram_fraction = vram_used_gb / total_needed_gb
        ram_fraction = ram_spill_gb / total_needed_gb
        ssd_fraction = ssd_spill_gb / total_needed_gb
    else:
        vram_fraction = 1.0
        ram_fraction = 0.0
        ssd_fraction = 0.0

    eff_gpu_bw = max(1.0, avg_gpu_bw * engine_efficiency)
    if len(gpus) > 1 and vram_used_gb > _gpu_total_gb(gpus[0]) - 1.0:
        eff_gpu_bw *= 0.84

    eff_ram_bw = max(8.0, ram_bw_gbps * 0.62)

    hot_cache = profile.hot_expert_cache if profile is not None else (engine in ("basalt", "strata", "magnitude"))
    miss_scale = profile.hot_expert_miss_scale if profile is not None else 0.20
    ssd_loc_moe = profile.ssd_locality_moe if profile is not None else 0.45
    ssd_loc_dense = profile.ssd_locality_dense if profile is not None else 0.90
    ssd_pen = profile.ssd_penalty if profile is not None else 1.15

    sec_per_tok = (active_weights_gb * vram_fraction) / eff_gpu_bw
    if ram_spill_gb > 0:
        if hot_cache and specs.is_moe and vram_used_gb >= 10.0 and ssd_spill_gb <= 0.1:
            miss_rate = min(0.26, max(0.04, (ram_spill_gb / max(1.0, effective_model_gb)) * miss_scale))
            sec_per_tok = (active_weights_gb * (1.0 - miss_rate)) / eff_gpu_bw
            sec_per_tok += ((active_weights_gb * miss_rate) / eff_ram_bw) * 1.05
        else:
            sec_per_tok += ((active_weights_gb * ram_fraction) / eff_ram_bw) * 1.12

    if ssd_spill_gb > 0:
        ssd_locality = ssd_loc_moe if specs.is_moe else ssd_loc_dense
        sec_per_tok += ((active_weights_gb * ssd_fraction * ssd_locality) / max(1.0, ssd_bw_gbps)) * ssd_pen

    if profile is not None:
        spec_boost = profile.speculative_boost_moe if specs.is_moe else profile.speculative_boost_dense
        if spec_boost > 1.0:
            sec_per_tok /= spec_boost

    raw_tok_s = (1.0 / max(0.004, sec_per_tok)) * max(0.55, min(1.85, calibration_factor))
    raw_tok_s = max(0.5, min(240.0, raw_tok_s))
    tok_s_1dp = round(raw_tok_s, 1)
    display_tok_s = int(round(tok_s_1dp))
    tier = _tier_for_speed(float(display_tok_s), oob=False, supported=supported)

    total_ssd_gb = round(ssd_spill_gb + basalt_ple_ssd_gb, 1)
    if ssd_spill_gb > 0.1:
        note = (
            f"三層串流：VRAM {vram_used_gb:.1f} GB + RAM {ram_spill_gb:.1f} GB + NVMe {total_ssd_gb:.1f} GB "
            f"(預估約 {display_tok_s} tok/s)"
        )
    elif ram_spill_gb > 0.1:
        extra_ple = f" + NVMe PLE {basalt_ple_ssd_gb:.1f} GB" if basalt_ple_ssd_gb > 0 else ""
        note = (
            f"VRAM+RAM 混跑：顯卡 {vram_used_gb:.1f} GB + 系統 RAM {ram_spill_gb:.1f} GB{extra_ple} "
            f"(預估約 {display_tok_s} tok/s)"
        )
    else:
        note = f"純顯卡運行：{total_needed_gb:.1f} / {usable_vram_gb:.1f} GB VRAM (預估約 {display_tok_s} tok/s)"

    return EngineSpeedEstimate(
        engine=engine,
        label=label,
        tok_s=tok_s_1dp,
        tier=tier,
        oob=False,
        supported=supported,
        ram_spill_gb=round(ram_spill_gb, 1),
        vram_used_gb=round(vram_used_gb, 1),
        usable_vram_gb=round(usable_vram_gb, 1),
        note=note,
        ssd_spill_gb=total_ssd_gb,
        ram_bw_gbps=ram_bw_gbps,
    )


def estimate_three_engines(
    model_name: str,
    size_gb: float,
    gpus: Iterable[Dict[str, Any]],
    total_ram_gb: float,
    available_ram_gb: Optional[float] = None,
    *,
    ctx_len: int = 8192,
    n_slot: int = 1,
    config: Optional[Dict[str, Any]] = None,
    basalt_variant: Optional[str] = None,
) -> Dict[str, EngineSpeedEstimate]:
    gpu_list = [dict(g) for g in gpus]
    specs = parse_model_hints(model_name, size_gb, config=config)

    # Unified total-RAM basis (minus OS floor) so running an engine doesn't falsely zero out HF estimates
    safe_total_ram = max(0.0, _safe_float(total_ram_gb, 0.0))
    if safe_total_ram > 0.0:
        os_floor = 8.0 if safe_total_ram >= 24.0 else max(2.0, safe_total_ram * 0.25)
        usable_ram = max(0.0, safe_total_ram - os_floor)
        if available_ram_gb is not None:
            safe_avail = max(0.0, _safe_float(available_ram_gb, 0.0))
            if safe_avail > usable_ram:
                usable_ram = min(safe_total_ram, safe_avail)
    else:
        usable_ram = 0.0

    ddr_hw = detect_ram_hardware()
    ram_bw_gbps = float(ddr_hw.get("ram_bw_gbps") or (42.0 if safe_total_ram <= 64.0 else 56.0))
    ssd_bw_gbps = float(ddr_hw.get("ssd_bw_gbps") or 4.8)

    bw_gpus = list(partition_basalt_gpus(gpu_list, variant="blackwell").get("supported") or [])
    if basalt_variant:
        selected_b_var = normalize_basalt_variant(basalt_variant)
        selected_b_gpus = list(partition_basalt_gpus(gpu_list, variant=selected_b_var).get("supported") or [])
    else:
        selected_b_var = "blackwell"
        selected_b_gpus = []
        for cand_var in ("blackwell", "ada", "ampere"):
            cand_gpus = list(partition_basalt_gpus(gpu_list, variant=cand_var).get("supported") or [])
            if cand_gpus:
                selected_b_var = cand_var
                selected_b_gpus = cand_gpus
                break

    b_meta = get_basalt_variant_meta(selected_b_var)
    low_name = (model_name or "").lower()
    is_nvfp4_hint = any(k in low_name for k in ("nvfp4", "mxfp4", "fp4", "q4", "3.5bpw"))
    profiles = get_engine_profiles(has_blackwell=bool(bw_gpus), is_nvfp4_hint=is_nvfp4_hint)

    results: Dict[str, EngineSpeedEstimate] = {}
    for key in ("llama", "strata", "magnitude", "basalt"):
        prof = profiles[key]
        if key == "basalt":
            eng_gpus = selected_b_gpus
            eng_supported = bool(selected_b_gpus)
            eng_eff = float(b_meta.get("efficiency") or prof.engine_efficiency)
            unsupported_note = f"無 {b_meta['arch_label']} 顯卡，無法啟動 {b_meta['label']}"
        else:
            eng_gpus = gpu_list
            eng_supported = True
            eng_eff = prof.engine_efficiency
            unsupported_note = ""
        results[key] = _estimate_single_engine(
            engine=key,
            label=prof.label,
            specs=specs,
            size_gb=size_gb,
            gpus=eng_gpus,
            usable_ram_gb=usable_ram,
            ram_bw_gbps=ram_bw_gbps,
            ctx_len=ctx_len,
            n_slot=max(1, n_slot) if key in ("strata", "magnitude") else 1,
            engine_efficiency=eng_eff,
            kv_overhead_factor=prof.kv_overhead_factor,
            runtime_overhead_gb=prof.runtime_overhead_gb,
            supported=eng_supported,
            unsupported_note=unsupported_note,
            allow_ssd_stream=prof.allow_ssd_stream,
            ssd_bw_gbps=ssd_bw_gbps,
            profile=prof,
            calibration_factor=get_calibration_factor(key),
            model_name=model_name,
        )
    return results


estimate_four_engines = estimate_three_engines
