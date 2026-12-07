"""Tests for Basalt Blackwell GPU filtering, model scanning, and warning dialog."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication

from core.basalt_runner import build_basalt_serve_command, validate_basalt_environment
from core.hardware import partition_blackwell_gpus
from core.model_scanner import scan_basalt_models
import gui.app_window as app_window


HOST_GPUS_CC = [
    {"index": 0, "name": "NVIDIA GeForce RTX 5060 Ti", "total_mb": 16311, "total_gb": 15.9, "compute_cap": 12.0},
    {"index": 1, "name": "NVIDIA GeForce RTX 3060", "total_mb": 12288, "total_gb": 12.0, "compute_cap": 8.6},
]


class BasaltIntegrationTests(unittest.TestCase):
    def test_partition_blackwell_gpus_excludes_ampere_3060(self):
        bw = partition_blackwell_gpus(HOST_GPUS_CC)
        self.assertEqual(bw["supported_indices"], [0])
        self.assertEqual(len(bw["supported"]), 1)
        self.assertEqual(bw["supported"][0]["name"], "NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual(len(bw["unsupported"]), 1)
        self.assertEqual(bw["unsupported"][0]["name"], "NVIDIA GeForce RTX 3060")
        self.assertEqual(bw["usable_supported_mb"], 16311 - 1024)

        bw_none = partition_blackwell_gpus([HOST_GPUS_CC[1]])
        self.assertEqual(bw_none["supported"], [])
        self.assertEqual(len(bw_none["unsupported"]), 1)

    def test_scan_basalt_models_and_command_builder(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ignore.gguf").write_bytes(b"gguf")
            (root / "demo.basalt").write_bytes(b"basalt-pack")
            fake_cli = root / "basalt.exe"
            fake_cli.write_bytes(b"mz")

            models = scan_basalt_models(root)
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0]["name"], "demo.basalt")
            self.assertEqual(models[0]["kind"], "basalt_file")

            ok, reason, bw = validate_basalt_environment(str(fake_cli), models[0], gpus=HOST_GPUS_CC)
            self.assertTrue(ok, reason)
            self.assertEqual(bw["supported_indices"], [0])

            cmd = build_basalt_serve_command(str(fake_cli), models[0], port=8080, gpu_indices=bw["supported_indices"])
            self.assertEqual(cmd[:3], [str(fake_cli), "serve", str(root / "demo.basalt")])
            self.assertIn("--gpu", cmd)
            self.assertEqual(cmd[cmd.index("--gpu") + 1], "0")

            ok_no_bw, reason_no_bw, _ = validate_basalt_environment(str(fake_cli), models[0], gpus=[HOST_GPUS_CC[1]])
            self.assertFalse(ok_no_bw)
            self.assertIn("Blackwell", reason_no_bw)

    def test_basalt_warning_dialog_cancel_and_accept_flow(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "demo.basalt").write_bytes(b"basalt-pack")
            fake_cli = root / "basalt.exe"
            fake_cli.write_bytes(b"mz")
            cfg_file = root / "settings.json"
            cfg_file.write_text(json.dumps({"custom_models_dir": str(root)}), encoding="utf-8")

            with patch.object(app_window, "load_settings", side_effect=lambda: json.loads(cfg_file.read_text(encoding="utf-8"))), \
                 patch.object(app_window, "save_settings", side_effect=lambda d: cfg_file.write_text(json.dumps(d), encoding="utf-8")), \
                 patch.object(app_window, "find_basalt_cli", return_value=str(fake_cli)), \
                 patch.object(app_window, "get_nvidia_gpus", return_value=HOST_GPUS_CC):
                win = app_window.MidnightDashboardWindow()
                try:
                    self.assertEqual(win.backend_tabs.count(), 4)
                    self.assertIn("Basalt", win.backend_tabs.tabText(3))
                    self.assertEqual(win.page_stack.count(), 5)
                    self.assertEqual(win.page_stack.currentIndex(), 2)
                    self.assertLessEqual(win.col_left_widget.width(), 380)
                    for idx in range(5):
                        win.switch_main_page(idx)
                        self.assertEqual(win.page_stack.currentIndex(), idx)
                    win.switch_main_page(2)

                    # User clicks No -> must NOT launch
                    with patch.object(win, "_confirm_basalt_blackwell_warning", return_value=False) as mock_warn, \
                         patch.object(win, "_launch_basalt_server") as mock_launch:
                        win.toggle_basalt_engine()
                        mock_warn.assert_called_once()
                        mock_launch.assert_not_called()

                    # User clicks Yes -> launches Basalt
                    with patch.object(win, "_confirm_basalt_blackwell_warning", return_value=True) as mock_warn, \
                         patch.object(win, "_launch_basalt_server") as mock_launch:
                        win.toggle_basalt_engine()
                        mock_warn.assert_called_once()
                        mock_launch.assert_called_once()
                finally:
                    win.close()
                    app.processEvents()


if __name__ == "__main__":
    unittest.main()
