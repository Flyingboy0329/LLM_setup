"""Multi-GPU VRAM reservation planning and Strata runtime config tests (R3)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.hardware import (
    PRIMARY_GPU_MIN_RESERVE_MB,
    SECONDARY_GPU_MAX_RESERVE_MB,
    calculate_hardware_plan,
    estimate_vram_audit,
    get_nvidia_gpus,
    plan_multi_gpu_vram,
)
from core.strata_runner import build_strata_runtime_config


HOST_GPUS = [
    {"index": 0, "name": "NVIDIA GeForce RTX 5060 Ti", "total_mb": 16311, "total_gb": 15.9},
    {"index": 1, "name": "NVIDIA GeForce RTX 3060", "total_mb": 12288, "total_gb": 12.0},
]


class VramPlanningTests(unittest.TestCase):
    def test_host_dual_gpu_default_and_full_secondary_fill(self):
        plan_default = plan_multi_gpu_vram(HOST_GPUS)
        self.assertEqual(plan_default["primary_gpu"], 0)
        self.assertEqual(plan_default["primary_reserve_mb"], 1024)
        self.assertEqual(plan_default["secondary_reserve_mb"], 512)
        self.assertEqual(plan_default["vram_reserve_mib"], 1024)
        self.assertEqual(plan_default["strata_gpu_order"], [1, 0])
        self.assertEqual(plan_default["strata_gpu_roles"], {"0": "main", "1": "helper"})

        allocs = {a["index"]: a for a in plan_default["gpu_allocations"]}
        self.assertEqual(allocs[0]["reserved_mb"], 1024)
        self.assertEqual(allocs[0]["usable_mb"], 16311 - 1024)
        self.assertEqual(allocs[1]["reserved_mb"], 512)
        self.assertEqual(allocs[1]["usable_mb"], 12288 - 512)

        plan_full_secondary = plan_multi_gpu_vram(HOST_GPUS, secondary_reserve_mb=0)
        allocs_full = {a["index"]: a for a in plan_full_secondary["gpu_allocations"]}
        self.assertEqual(allocs_full[0]["reserved_mb"], 1024)
        self.assertEqual(allocs_full[1]["reserved_mb"], 0)
        self.assertEqual(allocs_full[1]["usable_mb"], 12288)

    def test_primary_reserve_always_clamped_to_at_least_1024_mib(self):
        for attempted_primary in (0, 256, 512, 1023, -100):
            with self.subTest(attempted_primary=attempted_primary):
                plan = plan_multi_gpu_vram(
                    HOST_GPUS,
                    primary_reserve_mb=attempted_primary,
                    secondary_reserve_mb=0,
                )
                self.assertGreaterEqual(plan["primary_reserve_mb"], PRIMARY_GPU_MIN_RESERVE_MB)
                self.assertGreaterEqual(plan["vram_reserve_mib"], 1024)
                primary_alloc = next(a for a in plan["gpu_allocations"] if a["role"] == "main")
                self.assertGreaterEqual(primary_alloc["reserved_mb"], 1024)
                self.assertGreaterEqual(
                    primary_alloc["total_mb"] - primary_alloc["allocated_mb"],
                    1024,
                )

    def test_secondary_reserve_clamped_and_helpers_filled_first(self):
        # Secondary reserve clamped to [0, 512]
        plan_high = plan_multi_gpu_vram(HOST_GPUS, secondary_reserve_mb=2048)
        self.assertLessEqual(plan_high["secondary_reserve_mb"], SECONDARY_GPU_MAX_RESERVE_MB)
        plan_neg = plan_multi_gpu_vram(HOST_GPUS, secondary_reserve_mb=-50)
        self.assertEqual(plan_neg["secondary_reserve_mb"], 0)

        # Model fits entirely on secondary GPU 1 -> primary GPU 0 stays unused (0 allocated)
        plan_fit_helper = plan_multi_gpu_vram(HOST_GPUS, model_vram_mb=10000, secondary_reserve_mb=512)
        allocs = {a["index"]: a for a in plan_fit_helper["gpu_allocations"]}
        self.assertEqual(allocs[1]["allocated_mb"], 10000)
        self.assertEqual(allocs[0]["allocated_mb"], 0)
        self.assertGreaterEqual(allocs[0]["total_mb"] - allocs[0]["allocated_mb"], 1024)

        # Model spills over helper GPU 1 -> fills GPU 1 usable first, remainder onto GPU 0
        plan_spill = plan_multi_gpu_vram(HOST_GPUS, model_vram_mb=15000, secondary_reserve_mb=512)
        allocs_spill = {a["index"]: a for a in plan_spill["gpu_allocations"]}
        self.assertEqual(allocs_spill[1]["allocated_mb"], 12288 - 512)
        self.assertEqual(allocs_spill[0]["allocated_mb"], 15000 - (12288 - 512))
        self.assertGreaterEqual(allocs_spill[0]["total_mb"] - allocs_spill[0]["allocated_mb"], 1024)

    def test_heterogeneous_two_and_three_gpu_mocks(self):
        configs = [
            (
                [
                    {"index": 1, "name": "Mock Helper A", "total_mb": 8192},
                    {"index": 0, "name": "Mock Main", "total_mb": 24576},
                ],
                0,
                16000,
            ),
            (
                [
                    {"index": 0, "name": "Slot 1 Main", "total_mb": 16384},
                    {"index": 1, "name": "Helper 1", "total_mb": 12288},
                    {"index": 2, "name": "Helper 2", "total_mb": 8192},
                ],
                0,
                25000,
            ),
            (
                [
                    {"index": 0, "name": "Aux 0", "total_mb": 8192},
                    {"index": 1, "name": "Slot 1 Main", "total_mb": 24576},
                    {"index": 2, "name": "Aux 2", "total_mb": 12288},
                ],
                1,
                22000,
            ),
        ]
        for gpus, primary_idx, model_mb in configs:
            with self.subTest(primary_idx=primary_idx, count=len(gpus)):
                plan = plan_multi_gpu_vram(
                    gpus,
                    primary_gpu_index=primary_idx,
                    primary_reserve_mb=0,
                    secondary_reserve_mb=512,
                    model_vram_mb=model_mb,
                )
                self.assertEqual(plan["primary_gpu"], primary_idx)
                self.assertGreaterEqual(plan["vram_reserve_mib"], 1024)
                self.assertEqual(plan["strata_gpu_order"][-1], primary_idx)

                for alloc in plan["gpu_allocations"]:
                    if alloc["index"] == primary_idx:
                        self.assertEqual(alloc["role"], "main")
                        self.assertGreaterEqual(alloc["reserved_mb"], 1024)
                        self.assertGreaterEqual(alloc["total_mb"] - alloc["allocated_mb"], 1024)
                    else:
                        self.assertEqual(alloc["role"], "helper")
                        self.assertLessEqual(alloc["reserved_mb"], 512)
                        self.assertGreaterEqual(alloc["reserved_mb"], 0)

    def test_calculate_hardware_plan_and_estimate_vram_audit(self):
        hw_plan = calculate_hardware_plan(
            HOST_GPUS,
            custom_ctx=32768,
            primary_reserve_mb=512,
            secondary_reserve_mb=0,
        )
        for legacy_key in ("tier", "ngl", "main_gpu", "tensor_split", "desc"):
            self.assertIn(legacy_key, hw_plan)
        self.assertEqual(hw_plan["main_gpu"], 0)
        self.assertGreaterEqual(hw_plan["vram_reserve_mib"], 1024)
        self.assertEqual(hw_plan["strata_gpu_order"], [1, 0])
        self.assertEqual(hw_plan["strata_gpu_roles"], {"0": "main", "1": "helper"})

        # Single GPU and CPU-only fallback
        single = calculate_hardware_plan([HOST_GPUS[0]], primary_reserve_mb=0)
        self.assertIsNone(single["tensor_split"])
        self.assertGreaterEqual(single["vram_reserve_mib"], 1024)

        cpu_only = calculate_hardware_plan([])
        self.assertEqual(cpu_only["ngl"], 0)
        self.assertEqual(cpu_only["gpu_allocations"], [])

        # Audit tests for llama.cpp vs strata and n_slot KV scaling
        audit_slot1 = estimate_vram_audit(
            "strata",
            model_size_gb=18.0,
            ctx_size=32768,
            gpus=HOST_GPUS,
            n_slot=1,
            kv_type="int8",
            primary_reserve_mb=0,
            secondary_reserve_mb=512,
        )
        audit_slot4 = estimate_vram_audit(
            "strata",
            model_size_gb=18.0,
            ctx_size=32768,
            gpus=HOST_GPUS,
            n_slot=4,
            kv_type="int8",
            primary_reserve_mb=0,
            secondary_reserve_mb=512,
        )
        audit_llama = estimate_vram_audit(
            "llama.cpp",
            model_size_gb=18.0,
            ctx_size=32768,
            gpus=HOST_GPUS,
            n_slot=1,
            kv_type="q8_0",
        )
        self.assertEqual(audit_llama["backend"], "llama.cpp")
        self.assertGreaterEqual(audit_slot1["vram_reserve_mib"], 1024)
        self.assertAlmostEqual(audit_slot4["kv_cache_gb"], audit_slot1["kv_cache_gb"] * 4, places=1)
        self.assertIn(audit_slot1["status"], ("green", "yellow", "red"))
        self.assertEqual(audit_slot4["status"], "red")

    def test_build_strata_runtime_config_enforces_reserve_roles_and_no_parallel_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "mock-strata-model"
            tok_dir = model_dir / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")

            src_cfg_path = model_dir / "strata-mock.json"
            src_cfg_path.write_text(
                json.dumps({
                    "exe": "component:strata-q4-lite",
                    "tokenizer": str(tok_dir),
                    "arch": "qwen4exp_q4_lite",
                    "model_name": "mock-qwen4",
                    "args": [
                        "--pack", str(model_dir),
                        "--vram-reserve-mib", "700",
                        "--batch", "4",
                        "--slots", "8",
                        "--parallel", "1",
                        "--max-context=4096",
                        "--kv", "fp16",
                    ],
                }),
                encoding="utf-8",
            )

            hw_plan = calculate_hardware_plan(HOST_GPUS, primary_reserve_mb=512, secondary_reserve_mb=0)
            # Even if a caller passes a tampered low vram_reserve_mib, runtime config must clamp >= 1024
            tampered_plan = dict(hw_plan, vram_reserve_mib=512)

            entry = {
                "id": "mock-qwen4",
                "name": "mock-strata-model",
                "path": str(model_dir),
                "kind": "run_config",
                "run_config": str(src_cfg_path),
                "pack_dir": str(model_dir),
                "tokenizer_dir": str(tok_dir),
                "launchable": True,
            }

            runtime_path, should_cleanup = build_strata_runtime_config(
                entry,
                hardware_plan=tampered_plan,
                ctx_size=32768,
                kv_type="int8",
                mcp_http_url="http://127.0.0.1:8765/mcp",
                allowed_hosts=["demo.ngrok.app"],
                offline=False,
                runtime_dir=tmp_path / "runtime",
            )
            self.assertTrue(should_cleanup)
            self.assertTrue(runtime_path.is_file())
            generated = json.loads(runtime_path.read_text(encoding="utf-8"))

            args = generated["args"]
            self.assertIn("--vram-reserve-mib", args)
            reserve_val = int(args[args.index("--vram-reserve-mib") + 1])
            self.assertGreaterEqual(reserve_val, 1024)

            # Must strip --batch, --slots, --parallel so CLI --parallel never conflicts
            for forbidden in ("--batch", "--slots", "--parallel"):
                self.assertNotIn(forbidden, args)
                self.assertFalse(any(a.startswith(forbidden + "=") for a in args))

            self.assertEqual(args[args.index("--max-context") + 1], "32768")
            self.assertEqual(args[args.index("--kv") + 1], "int8")
            self.assertEqual(generated["gpu_roles"], {"0": "main", "1": "helper"})
            self.assertEqual(generated["gpu"], [1, 0])
            self.assertEqual(generated["gpu_order"], "as_given")
            self.assertEqual(generated["layer_split"], "auto")
            self.assertIn("ahpan-workstation", generated["mcpServers"])
            self.assertIn("demo.ngrok.app", generated["allowed_hosts"])

            # Offline mode must strip MCP fields
            offline_path, _ = build_strata_runtime_config(
                entry,
                hardware_plan=hw_plan,
                mcp_http_url="http://127.0.0.1:8765/mcp",
                offline=True,
                runtime_dir=tmp_path / "runtime",
            )
            offline_cfg = json.loads(offline_path.read_text(encoding="utf-8"))
            self.assertNotIn("mcpServers", offline_cfg)
            self.assertNotIn("mcp_servers", offline_cfg)
            self.assertNotIn("before_load", offline_cfg)

    def test_build_strata_runtime_config_strips_user_args_args_written_and_max_ctx(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "mock-user-args-model"
            tok_dir = model_dir / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")

            src_cfg_path = model_dir / "strata-userargs.json"
            src_cfg_path.write_text(
                json.dumps({
                    "exe": "component:strata-q4-lite",
                    "tokenizer": str(tok_dir),
                    "arch": "qwen4exp_q4_lite",
                    "model_name": "mock-user-args",
                    "user_args": ["--vram-reserve-mib", "512", "--kv", "fp16", "--max-ctx", "4096"],
                    "args_written": ["--max-ctx", "4096", "--vram-reserve-mib", "512"],
                    "args": [
                        "--pack", str(model_dir),
                        "--max-ctx", "4096",
                        "--max-ctx=2048",
                        "--vram-reserve-mib", "512",
                        "--kv", "fp16",
                    ],
                }),
                encoding="utf-8",
            )

            hw_plan = calculate_hardware_plan(HOST_GPUS, primary_reserve_mb=0, secondary_reserve_mb=512)
            entry = {
                "id": "mock-user-args",
                "name": "mock-user-args-model",
                "path": str(model_dir),
                "kind": "run_config",
                "run_config": str(src_cfg_path),
                "pack_dir": str(model_dir),
                "tokenizer_dir": str(tok_dir),
                "launchable": True,
            }

            runtime_path, _ = build_strata_runtime_config(
                entry,
                hardware_plan=hw_plan,
                ctx_size=32768,
                kv_type="int8",
                offline=True,
                runtime_dir=tmp_path / "runtime",
            )
            generated = json.loads(runtime_path.read_text(encoding="utf-8"))
            self.assertNotIn("user_args", generated)
            self.assertNotIn("args_written", generated)

            args = generated["args"]
            self.assertNotIn("--max-ctx", args)
            self.assertFalse(any(a.startswith("--max-ctx=") for a in args))
            self.assertEqual(int(args[args.index("--vram-reserve-mib") + 1]), 1024)
            self.assertEqual(args[args.index("--max-context") + 1], "32768")
            self.assertEqual(args[args.index("--kv") + 1], "int8")

    def test_get_nvidia_gpus_parses_float_temperature(self):
        csv_output = (
            "0, NVIDIA GeForce RTX 5060 Ti, 16311, 15000, 45.33\n"
            "1, NVIDIA GeForce RTX 3060, 12288, 11800, 40.6\n"
        )
        with patch("core.hardware.find_nvidia_smi", return_value="nvidia-smi"), \
             patch("core.hardware.subprocess.check_output", return_value=csv_output):
            gpus = get_nvidia_gpus()

        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["temp"], 45)
        self.assertEqual(gpus[1]["temp"], 41)


if __name__ == "__main__":
    unittest.main()
