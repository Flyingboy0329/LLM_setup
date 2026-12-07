from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional

from core.basalt_runner import partition_blackwell_gpus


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


def _parse_quant_bits(name: str) -> float:
    upper = (name or "").upper()
    if any(k in upper for k in ("BF16", "FP16", "F16")):
        return 16.0
    if any(k in upper for k in ("Q8_0", "FP8", "INT8", "Q8")):
        return 8.0
    if "Q6_K" in upper:
        return 6.5
    if "Q5_K" in upper:
        return 5.5
    if any(k in upper for k in ("Q4_K", "Q4_0", "IQ4", "INT4", "NVFP4", "FP4")):
        return 4.3
    if any(k in upper for k in ("Q3_K", "IQ3")):
        return 3.5
    if any(k in upper for k in ("Q2_K", "IQ2", "UD-Q2")):
        return 2.6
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

    if config:
        num_experts = float(config.get("num_local_experts") or config.get("num_experts") or 0)
        top_k = float(config.get("num_experts_per_tok") or 0)
        if num_experts > 1 and top_k >= 1:
            is_moe = True
            if total_b > 0 and active_b == total_b:
                # Approximate active fraction for MoE when filename lacked -AxB
                active_ratio = min(0.45, max(0.08, (top_k / num_experts) * 1.4))
                active_b = round(total_b * active_ratio, 2)

    if total_b <= 0 and size_gb > 0:
        # Infer params from file size & quant bits
        total_b = max(1.0, (size_gb * 8.0) / max(2.0, quant_bits))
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
            )

    usable_vram_gb = 0.0
    bw_weighted_sum = 0.0
    for idx, g in enumerate(gpus):
        total_g = float(g.get("total_gb") or 0.0)
        reserve = 1.0 if idx == 0 else 0.5
        avail = max(0.0, total_g - reserve)
        usable_vram_gb += avail
        bw_weighted_sum += avail * estimate_gpu_bandwidth_gbps(str(g.get("name") or ""), total_g)

    avg_gpu_bw = (bw_weighted_sum / usable_vram_gb) if usable_vram_gb > 0 else 0.0

    # KV cache + runtime overhead estimation
    kv_gb = max(0.4, (ctx_len / 8192.0) * max(1, n_slot) * (0.45 + 0.02 * min(40.0, specs.active_params_b)))
    kv_gb *= kv_overhead_factor
    total_needed_gb = max(0.2, size_gb) + kv_gb + runtime_overhead_gb

    if total_needed_gb > usable_vram_gb + max(0.0, usable_ram_gb):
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
            note=f"需 {total_needed_gb:.1f} GB，超出顯卡+可用記憶體 ({usable_vram_gb + usable_ram_gb:.1f} GB)",
        )

    vram_used_gb = min(usable_vram_gb, total_needed_gb)
    ram_spill_gb = max(0.0, total_needed_gb - usable_vram_gb)

    # Bytes read per generated token (MoE touches active_params_b + embedding/KV/router overhead)
    active_ratio = (specs.active_params_b / specs.total_params_b) if specs.total_params_b > 0 else 1.0
    overhead_gb = 0.75 if specs.is_moe else 0.25
    active_weights_gb = max(0.5, size_gb * active_ratio) + overhead_gb + (0.18 * kv_gb)

    if total_needed_gb > 0:
        ram_fraction = ram_spill_gb / total_needed_gb
        vram_fraction = 1.0 - ram_fraction
    else:
        ram_fraction = 0.0
        vram_fraction = 1.0

    eff_gpu_bw = max(1.0, avg_gpu_bw * engine_efficiency)
    # Multi-GPU PCIe sync penalty when spanning >1 GPU
    if len(gpus) > 1 and vram_used_gb > float(gpus[0].get("total_gb") or 0.0) - 1.0:
        eff_gpu_bw *= 0.84

    eff_ram_bw = max(8.0, ram_bw_gbps * 0.56)

    sec_per_tok = (active_weights_gb * vram_fraction) / eff_gpu_bw
    if ram_spill_gb > 0:
        # CPU offload kernel launch + PCIe copy penalty
        sec_per_tok += ((active_weights_gb * ram_fraction) / eff_ram_bw) * 1.12

    tok_s = max(1.0, min(220.0, 1.0 / max(0.004, sec_per_tok)))
    tier = _tier_for_speed(tok_s, oob=False, supported=supported)

    if ram_spill_gb > 0.1:
        note = (
            f"VRAM 不足：顯卡 {vram_used_gb:.1f} GB + 溢入系統 RAM {ram_spill_gb:.1f} GB "
            f"(預估約 {tok_s:.0f} tok/s)"
        )
    else:
        note = f"純顯卡運行：{total_needed_gb:.1f} / {usable_vram_gb:.1f} GB VRAM (預估約 {tok_s:.0f} tok/s)"

    return EngineSpeedEstimate(
        engine=engine,
        label=label,
        tok_s=round(tok_s, 1),
        tier=tier,
        oob=False,
        supported=supported,
        ram_spill_gb=round(ram_spill_gb, 1),
        vram_used_gb=round(vram_used_gb, 1),
        usable_vram_gb=round(usable_vram_gb, 1),
        note=note,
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
) -> Dict[str, EngineSpeedEstimate]:
    gpu_list = [dict(g) for g in gpus]
    specs = parse_model_hints(model_name, size_gb, config=config)

    # Usable RAM leaves headroom for OS
    if available_ram_gb is not None:
        usable_ram = max(2.0, float(available_ram_gb) - 2.0)
    else:
        usable_ram = max(4.0, float(total_ram_gb) * 0.72)

    # Conservative dual-channel DDR4/DDR5 estimate
    ram_bw_gbps = 42.0 if total_ram_gb <= 64.0 else 56.0

    llama_est = _estimate_single_engine(
        engine="llama",
        label="L",
        specs=specs,
        size_gb=size_gb,
        gpus=gpu_list,
        usable_ram_gb=usable_ram,
        ram_bw_gbps=ram_bw_gbps,
        ctx_len=ctx_len,
        n_slot=n_slot,
        engine_efficiency=0.68,
        kv_overhead_factor=1.0,
        runtime_overhead_gb=0.9,
        supported=True,
    )

    strata_est = _estimate_single_engine(
        engine="strata",
        label="S",
        specs=specs,
        size_gb=size_gb,
        gpus=gpu_list,
        usable_ram_gb=usable_ram,
        ram_bw_gbps=ram_bw_gbps,
        ctx_len=ctx_len,
        n_slot=max(1, n_slot),
        engine_efficiency=0.72,
        kv_overhead_factor=1.08,
        runtime_overhead_gb=1.15,
        supported=True,
    )

    bw_part = partition_blackwell_gpus(gpu_list)
    blackwell_gpus = list(bw_part.get("supported") or [])
    basalt_est = _estimate_single_engine(
        engine="basalt",
        label="B",
        specs=specs,
        size_gb=size_gb,
        gpus=blackwell_gpus,
        usable_ram_gb=usable_ram,
        ram_bw_gbps=ram_bw_gbps,
        ctx_len=ctx_len,
        n_slot=1,
        engine_efficiency=0.76,
        kv_overhead_factor=0.95,
        runtime_overhead_gb=1.0,
        supported=bool(blackwell_gpus),
        unsupported_note="無 Blackwell (sm_120+) 顯卡，無法啟動 Basalt",
    )

    return {
        "llama": llama_est,
        "strata": strata_est,
        "basalt": basalt_est,
    }
