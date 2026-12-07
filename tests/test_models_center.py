import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QComboBox

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.context_inspector import (
    build_context_options,
    detect_gguf_ple_ngram_tensors,
    read_gguf_max_context,
)

from core.hf_browser import (
    build_powershell_download_command,
    classify_hf_file,
    is_speed_estimable_file,
)
from core.speed_estimator import _tier_for_speed, estimate_three_engines
from gui.app_window import DiskTile, MidnightDashboardWindow


class ModelsCenterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_three_engines_estimate_vram_and_ram_spill(self):
        gpus = [
            {"index": 0, "name": "NVIDIA GeForce RTX 5060 Ti", "total_gb": 16.0, "compute_cap": "12.0"},
            {"index": 1, "name": "NVIDIA GeForce RTX 3060", "total_gb": 12.0, "compute_cap": "8.6"},
        ]
        # 20.2 GB MoE fits in dual-GPU VRAM for llama & strata, but spills to RAM on Blackwell-only basalt
        ests = estimate_three_engines(
            "Qwen3.5-35B-A3B-Q4_K_M.gguf",
            20.2,
            gpus,
            total_ram_gb=32.0,
            available_ram_gb=24.0,
        )
        self.assertEqual(ests["llama"].ram_spill_gb, 0.0)
        self.assertEqual(ests["llama"].tier, "green")
        self.assertEqual(ests["strata"].ram_spill_gb, 0.0)
        self.assertTrue(ests["basalt"].supported)
        self.assertGreater(ests["basalt"].ram_spill_gb, 4.0)
        self.assertLess(ests["basalt"].tok_s, ests["llama"].tok_s)

        # Heavy Dense model spilling into RAM drops to red (<20 tok/s)
        dense_ests = estimate_three_engines(
            "Qwen3-32B-Q8_0.gguf",
            34.0,
            gpus,
            total_ram_gb=64.0,
            available_ram_gb=48.0,
        )
        self.assertGreater(dense_ests["llama"].ram_spill_gb, 5.0)
        self.assertEqual(dense_ests["llama"].tier, "red")
        self.assertEqual(dense_ests["basalt"].tier, "red")

        # Extreme size triggers OOB
        oob_ests = estimate_three_engines(
            "Huge-405B-F16.gguf",
            400.0,
            gpus,
            total_ram_gb=32.0,
            available_ram_gb=20.0,
        )
        self.assertTrue(oob_ests["llama"].oob)
        self.assertTrue(oob_ests["strata"].oob)
        self.assertTrue(oob_ests["basalt"].oob)

    def test_speed_tier_thresholds(self):
        self.assertEqual(_tier_for_speed(19.9, oob=False, supported=True), "red")
        self.assertEqual(_tier_for_speed(20.0, oob=False, supported=True), "yellow")
        self.assertEqual(_tier_for_speed(50.0, oob=False, supported=True), "yellow")
        self.assertEqual(_tier_for_speed(51.0, oob=False, supported=True), "green")

    def test_hf_file_classification_and_powershell_command(self):
        self.assertEqual(classify_hf_file("Qwen3.5-35B-A3B-Q4_K_M.gguf"), "model_weight")
        self.assertEqual(classify_hf_file("mmproj-BF16.gguf"), "mmproj")
        self.assertEqual(classify_hf_file("mtp/mtp-head.safetensors"), "mtp")
        self.assertEqual(classify_hf_file("config.json"), "config")
        self.assertTrue(is_speed_estimable_file("model_weight", "a.gguf"))
        self.assertFalse(is_speed_estimable_file("mmproj", "mmproj-BF16.gguf"))

        cmd, env = build_powershell_download_command(
            "unsloth/Qwen3.5-35B-A3B-GGUF",
            ["Qwen3.5-35B-A3B-Q4_K_M.gguf", "mmproj-BF16.gguf"],
            Path("C:/Models"),
        )
        self.assertEqual(cmd[0], "powershell.exe")
        self.assertEqual(env["HF_DL_REPO"], "unsloth/Qwen3.5-35B-A3B-GGUF")
        self.assertIn("mmproj-BF16.gguf", env["HF_DL_FILES"])
        self.assertIn("hf_download_worker.py", cmd[-1])

    def test_storage_label_and_models_center_tabs(self):
        bar = DiskTile("C:")
        bar.update_disk(930.4, 156.2, 83)
        self.assertEqual(bar.lbl_info.text(), "剩 156 GB / 930 GB")
        self.assertNotIn("餘", bar.lbl_info.text())
        self.assertNotIn("共", bar.lbl_info.text())

        win = MidnightDashboardWindow()
        try:
            self.assertEqual(win.models_center.sub_stack.count(), 3)
            self.assertEqual(win.models_center.hf_stack.count(), 2)
            self.assertTrue(hasattr(win, "home_page"))
            self.assertTrue(hasattr(win, "edit_set_hf_token"))
            self.assertTrue(hasattr(win.models_center, "_dl_state"))
            self.assertGreaterEqual(win.home_page.rec_rows_layout.count(), 3)
            win.switch_main_page(0)
            self.assertEqual(win.models_center._cur_rec_filter, "適合我的模型")
            self.assertIn("#08090F", win.models_center.rec_container.styleSheet())
            self.assertIn("#08090F", win.models_center.inst_container.styleSheet())
            self.assertIsInstance(win.edit_ctx, QComboBox)
            self.assertIsInstance(win.edit_strata_ctx, QComboBox)
            win.edit_strata_ctx.set_max_context(262144, preferred_ctx=65536)
            self.assertEqual(win.edit_strata_ctx.text(), "65536")
            self.assertEqual(win.edit_strata_ctx.itemData(win.edit_strata_ctx.count() - 1), 262144)
        finally:
            win.close()

    def test_context_inspector_gguf_and_caps(self):
        self.assertEqual(build_context_options(262144)[-1], 262144)
        self.assertEqual(build_context_options(2_000_000)[-1], 1_048_576)

        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "test.gguf"
            key = b"qwen35moe.context_length"
            payload = (
                b"GGUF"
                + struct.pack("<IQQ", 3, 0, 1)
                + struct.pack("<Q", len(key))
                + key
                + struct.pack("<II", 4, 262144)
            )
            gguf.write_bytes(payload)
            self.assertEqual(read_gguf_max_context(gguf), 262144)

    def test_detect_gguf_ple_ngram_tensors_and_llama_cmd(self):
        from core.server_runner import build_llama_command

        with tempfile.TemporaryDirectory() as tmp:
            # 1. GGUF with PLE tensor -> detected
            gguf_ple = Path(tmp) / "qwen4.gguf"
            tname = b"blk.1.ple_key.weight"
            payload = (
                b"GGUF"
                + struct.pack("<IQQ", 3, 1, 0)
                + struct.pack("<Q", len(tname))
                + tname
                + struct.pack("<I", 2)
                + struct.pack("<QQ", 2048, 8192)
                + struct.pack("<IQ", 0, 0)
            )
            gguf_ple.write_bytes(payload)
            info = detect_gguf_ple_ngram_tensors(gguf_ple)
            self.assertTrue(info["has_ple_ngram"])
            self.assertEqual(info["matched_count"], 1)
            self.assertIn("ple_", info["override_tensor"])

            from unittest.mock import patch
            with patch("core.server_runner.no_mmap_arguments", return_value=["--load-mode", "none"]):
                cmd = build_llama_command("llama-server.exe", str(gguf_ple), override_tensor=info["override_tensor"])
            self.assertIn("-ot", cmd)
            self.assertIn(info["override_tensor"], cmd)

            # 2. Standard GGUF without PLE/N-gram -> not detected
            gguf_std = Path(tmp) / "std.gguf"
            tname2 = b"blk.0.attn_q.weight"
            payload2 = (
                b"GGUF"
                + struct.pack("<IQQ", 3, 1, 0)
                + struct.pack("<Q", len(tname2))
                + tname2
                + struct.pack("<I", 2)
                + struct.pack("<QQ", 4096, 4096)
                + struct.pack("<IQ", 0, 0)
            )
            gguf_std.write_bytes(payload2)
            self.assertFalse(detect_gguf_ple_ngram_tensors(gguf_std)["has_ple_ngram"])


if __name__ == "__main__":
    unittest.main()
