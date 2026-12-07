"""Offscreen MidnightDashboardWindow dual-tab, mutual-exclusion, and R2/R3/R4/R5 tests."""
import http.server
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psutil

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QProcess, QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication

import core.config_manager as config_manager
import gui.app_window as app_window
from core.strata_runner import DEFAULT_STRATA_CMD, find_strata_cli
from gui.app_window import (
    LlamaServerThread,
    MidnightDashboardWindow,
    StrataServerThread as RealStrataServerThread,
    clear_engine_state as _orig_clear_engine_state,
    write_engine_state as _orig_write_engine_state,
)

_REAL_CHECK_AND_ADOPT = MidnightDashboardWindow.check_and_adopt_running_engine


HOST_GPUS = [
    {"index": 0, "name": "NVIDIA GeForce RTX 5060 Ti", "total_mb": 16311, "total_gb": 15.9},
    {"index": 1, "name": "NVIDIA GeForce RTX 3060", "total_mb": 12288, "total_gb": 12.0},
]


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _process_until(app: QApplication, predicate, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.03)
    app.processEvents()
    return bool(predicate())


class DashboardTabsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.settings_file = self.tmp_path / "settings.json"
        self.state_file = self.tmp_path / ".engine_state.json"
        self.models_dir = self.tmp_path / "shared_models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Populate shared models root with 1 GGUF and 1 Strata pack
        (self.models_dir / "demo-llama.gguf").write_bytes(b"GGUF" + b"\x00" * 1024)
        self.strata_pack = self.models_dir / "demo-strata-pack"
        tok_dir = self.strata_pack / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        (self.strata_pack / "index.txt").write_text("demo pack", encoding="utf-8")
        (self.strata_pack / "dense.bin").write_bytes(b"\x01" * 1024)
        (self.strata_pack / "strata-demo.json").write_text(
            json.dumps({
                "exe": "component:strata",
                "tokenizer": str(tok_dir),
                "arch": "strata",
                "cwd": str(self.tmp_path),
                "model_name": "demo-strata-pack",
                "args": ["--vram-reserve-mib", "1024"],
            }),
            encoding="utf-8",
        )

        initial_cfg = {
            **config_manager.DEFAULT_SETTINGS,
            "custom_models_dir": str(self.models_dir),
            "active_backend": "llama.cpp",
            "start_mode": "model",
            "strata_n_slot": 2,
            "strata_ctx_size": 32768,
            "strata_kv_type": "int8",
            "strata_offline": True,
            "strata_port": _free_local_port(),
        }
        self.settings_file.write_text(json.dumps(initial_cfg, indent=2), encoding="utf-8")

        def isolated_load_settings():
            data = json.loads(self.settings_file.read_text(encoding="utf-8"))
            return {**config_manager.DEFAULT_SETTINGS, **data}

        def isolated_save_settings(cfg):
            self.settings_file.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

        def isolated_write_state(backend, pid, port, model_name, n_slot=1, state_file=self.state_file):
            return _orig_write_engine_state(
                backend=backend,
                pid=pid,
                port=port,
                model_name=model_name,
                n_slot=n_slot,
                state_file=self.state_file,
            )

        def isolated_clear_state(state_file=self.state_file):
            return _orig_clear_engine_state(self.state_file)

        self._patches = [
            patch.object(config_manager, "CONFIG_FILE", self.settings_file),
            patch.object(app_window, "load_settings", side_effect=isolated_load_settings),
            patch.object(app_window, "save_settings", side_effect=isolated_save_settings),
            patch.object(app_window, "ENGINE_STATE_FILE", self.state_file),
            patch.object(MidnightDashboardWindow, "STATE_FILE", self.state_file),
            patch.object(app_window, "write_engine_state", side_effect=isolated_write_state),
            patch.object(app_window, "clear_engine_state", side_effect=isolated_clear_state),
            patch.object(app_window, "get_nvidia_gpus", return_value=HOST_GPUS),
            patch.object(MidnightDashboardWindow, "check_and_adopt_running_engine"),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _create_window(self) -> MidnightDashboardWindow:
        win = MidnightDashboardWindow()
        win.resize(1705, 910)
        win.show()
        _process_until(self.app, lambda: False, timeout_s=0.1)
        return win

    def test_dual_tabs_controls_view_mode_and_nslot_persistence(self):
        win = self._create_window()
        try:
            self.assertEqual(win.backend_tabs.count(), 4)
            tab_labels = [win.backend_tabs.tabText(i).lower() for i in range(win.backend_tabs.count())]
            self.assertIn("llama.cpp", tab_labels[0])
            self.assertIn("strata", tab_labels[1])
            self.assertIn("mcp", tab_labels[2])

            self.assertFalse(hasattr(win, "gpu_buttons"))
            self.assertTrue(win.backend_tabs.isAncestorOf(win.card_mcp))
            tab_mcp_widget = win.backend_tabs.widget(2)
            self.assertTrue(tab_mcp_widget is win.card_mcp or tab_mcp_widget.isAncestorOf(win.card_mcp))
            self.assertFalse(win.col_right_widget.isAncestorOf(win.card_mcp))
            self.assertTrue(win.col_right_widget.isAncestorOf(win.card_log))
            right_widgets = [
                win.col_right_widget.layout().itemAt(i).widget()
                for i in range(win.col_right_widget.layout().count())
                if win.col_right_widget.layout().itemAt(i).widget() is not None
            ]
            self.assertEqual(right_widgets, [win.card_log])

            # Verify all required Strata controls exist
            for attr in (
                "combo_strata_models",
                "btn_strata_choose_dir",
                "spin_strata_nslot",
                "edit_strata_ctx",
                "edit_strata_port",
                "combo_strata_kv",
                "chk_strata_offline",
                "lbl_strata_port",
                "lbl_strata_status",
                "badge_strata",
                "btn_strata_toggle",
                "card_mcp",
                "combo_start_mode",
                "lbl_mcp_status",
                "btn_mcp",
                "txt_mcp_tools",
            ):
                self.assertTrue(hasattr(win, attr), f"Missing widget: {attr}")

            # Verify shared root model isolation in UI combos
            llama_items = [win.combo_models.itemText(i) for i in range(win.combo_models.count())]
            strata_items = [win.combo_strata_models.itemText(i) for i in range(win.combo_strata_models.count())]
            self.assertTrue(any("demo-llama.gguf" in t for t in llama_items))
            self.assertFalse(any("demo-strata-pack" in t for t in llama_items))
            self.assertTrue(any("demo-strata-pack" in t for t in strata_items))
            self.assertFalse(any("demo-llama.gguf" in t for t in strata_items))

            # Switch tabs and verify TelemetryThread keeps running
            self.assertTrue(win.telemetry.isRunning())
            win.backend_tabs.setCurrentIndex(1)
            self.app.processEvents()
            saved = json.loads(self.settings_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["active_backend"], "strata")
            self.assertTrue(win.telemetry.isRunning())

            # Edit spin_strata_nslot -> persists and triggers VRAM audit recalculation
            win.spin_strata_nslot.setValue(4)
            self.app.processEvents()
            saved_after = json.loads(self.settings_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_after["strata_n_slot"], 4)
            audit_text = win.txt_calc_log.toPlainText()
            self.assertIn("並發槽位 (n-slot): 4", audit_text)
            self.assertIn("4 slots", audit_text)

            # Selecting Tab 2 (MCP) must NOT overwrite active_backend and must respect persisted backend in VRAM audit
            win.backend_tabs.setCurrentIndex(2)
            self.app.processEvents()
            saved_tab2 = json.loads(self.settings_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_tab2["active_backend"], "strata")
            self.assertEqual(win.cfg["active_backend"], "strata")
            win.recalculate_vram_audit()
            self.assertIn("4 slots", win.txt_calc_log.toPlainText())

            # Switch back to llama.cpp, then Tab 2 -> active_backend stays llama.cpp and toggle_view_mode hides/shows card_watch (all 3 tabs)
            win.backend_tabs.setCurrentIndex(0)
            self.app.processEvents()
            self.assertEqual(
                json.loads(self.settings_file.read_text(encoding="utf-8"))["active_backend"],
                "llama.cpp",
            )
            win.backend_tabs.setCurrentIndex(2)
            self.app.processEvents()
            self.assertEqual(
                json.loads(self.settings_file.read_text(encoding="utf-8"))["active_backend"],
                "llama.cpp",
            )
            win.recalculate_vram_audit()
            self.assertNotIn("Strata 工額分析", win.txt_calc_log.toPlainText())

            win.toggle_view_mode()
            self.assertFalse(win.card_watch.isVisible())
            win.toggle_view_mode()
            self.assertTrue(win.card_watch.isVisible())
            self.assertEqual(win.backend_tabs.count(), 4)
        finally:
            win.close()
            self.app.processEvents()

    def test_missing_strata_cli_and_empty_model_report_error_without_crash(self):
        win = self._create_window()
        try:
            win.backend_tabs.setCurrentIndex(1)
            self.app.processEvents()

            # Case 1: Invalid/missing strata_cli_path
            win.cfg["strata_cli_path"] = str(self.tmp_path / "missing_strata.cmd")
            with patch("gui.app_window.DEFAULT_STRATA_CMD", self.tmp_path / "missing_strata.cmd", create=True), \
                 patch("core.strata_runner.DEFAULT_STRATA_CMD", self.tmp_path / "missing_strata.cmd"), \
                 patch("core.strata_runner.shutil.which", return_value=None):
                win.btn_strata_toggle.click()
                self.app.processEvents()

            self.assertIsNone(win.strata_thread)
            self.assertTrue(win.btn_strata_toggle.isEnabled())
            self.assertEqual(win.badge_strata.text(), "STRATA: ERROR")
            self.assertIn("❌", win.lbl_strata_status.text())

            # Case 2: No Strata model selected
            win.combo_strata_models.clear()
            win.combo_strata_models.addItem("❌ 找不到 Strata 模型目錄", None)
            win.btn_strata_toggle.click()
            self.app.processEvents()
            self.assertIsNone(win.strata_thread)
            self.assertTrue(win.btn_strata_toggle.isEnabled())
            self.assertEqual(win.badge_strata.text(), "STRATA: ERROR")
        finally:
            win.close()
            self.app.processEvents()

    def test_mutual_exclusion_shared_port_ngrok_and_close_cleanup(self):
        strata_cmd = find_strata_cli(str(DEFAULT_STRATA_CMD))
        if not strata_cmd:
            self.skipTest("strata.cmd is not installed on this host")

        # Dummy HTTP /health server command standing in for llama-server.exe
        dummy_llama_script = self.tmp_path / "dummy_llama_health.py"
        dummy_llama_script.write_text(
            "\n".join([
                "import http.server, sys",
                "port = int(sys.argv[1])",
                "class H(http.server.BaseHTTPRequestHandler):",
                "    def do_GET(self):",
                "        self.send_response(200)",
                "        self.end_headers()",
                "        self.wfile.write(b'{\"status\":\"ok\"}')",
                "    def log_message(self, *a): pass",
                "http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()",
            ]),
            encoding="utf-8",
        )

        def fake_build_llama_command(exe_path, model_path, port=8080, **kwargs):
            return [sys.executable, str(dummy_llama_script), str(port)]

        class MockStrataServerThread(RealStrataServerThread):
            def __init__(self, *args, **kwargs):
                kwargs["engine"] = "mock"
                super().__init__(*args, **kwargs)

        strata_port = _free_local_port()
        opened_urls = []
        ngrok_retargets = []

        win = self._create_window()
        win.cfg["strata_cli_path"] = strata_cmd
        win.edit_strata_port.setText(str(strata_port))
        win.spin_strata_nslot.setValue(3)
        win.chk_strata_offline.setChecked(True)
        self.app.processEvents()

        llama_pid = None
        strata_pid = None
        mcp_pids = set()
        try:
            with patch.object(app_window, "build_llama_command", side_effect=fake_build_llama_command), \
                 patch.object(app_window, "StrataServerThread", MockStrataServerThread), \
                 patch("gui.app_window.webbrowser.open", side_effect=lambda u: opened_urls.append(u)), \
                 patch.object(win.ngrok_manager, "retarget", side_effect=lambda p, **kw: ngrok_retargets.append(p) or {"ok": True, "retargeted": True, "port": p, "command": ["ngrok", "http", str(p), "--host-header=rewrite"], "action": "retarget"}), \
                 patch.object(NgrokTunnelManager_type := type(win.ngrok_manager), "is_running", new_callable=lambda: property(lambda self: True)):
                # 1. Start llama.cpp on tab 0
                win.backend_tabs.setCurrentIndex(0)
                win.btn_toggle.click()
                ready_llama = _process_until(
                    self.app,
                    lambda: "RUNNING" in win.badge_llama.text() and self.state_file.is_file(),
                    timeout_s=15.0,
                )
                self.assertTrue(ready_llama, f"llama.cpp failed to reach RUNNING:\n{win.txt_log.toPlainText()}")
                if win.mcp_process and win.mcp_process.processId() > 0:
                    mcp_pids.add(int(win.mcp_process.processId()))
                llama_state = json.loads(self.state_file.read_text(encoding="utf-8"))
                llama_pid = int(llama_state["pid"])
                self.assertTrue(psutil.pid_exists(llama_pid))
                self.assertEqual(win.active_backend, "llama.cpp")
                self.assertTrue(win.telemetry.isRunning())

                # 2. Switch to Strata tab and launch Strata -> must stop llama.cpp FIRST
                win.backend_tabs.setCurrentIndex(1)
                self.app.processEvents()
                win.btn_strata_toggle.click()

                ready_strata = _process_until(
                    self.app,
                    lambda: "RUNNING" in win.badge_strata.text() and win.active_backend == "strata",
                    timeout_s=25.0,
                )
                self.assertTrue(ready_strata, f"Strata failed to reach RUNNING:\n{win.txt_log.toPlainText()}")
                if win.mcp_process and win.mcp_process.processId() > 0:
                    mcp_pids.add(int(win.mcp_process.processId()))

                # Verify llama.cpp was stopped and cleaned up
                self.assertIsNone(win.server_thread)
                self.assertFalse(psutil.pid_exists(llama_pid), "llama.cpp PID survived switch to Strata")
                self.assertEqual(win.badge_llama.text(), "LLAMA: OFFLINE")

                # Verify R5 shared services point to Strata active port
                self.assertEqual(win.active_port, strata_port)
                self.assertIn(f":{strata_port}", win.btn_open_local.text())
                win.btn_open_local.click()
                self.assertIn(f"http://127.0.0.1:{strata_port}", opened_urls)
                self.assertIn(strata_port, ngrok_retargets)
                self.assertTrue(win.telemetry.isRunning())

                strata_state = json.loads(self.state_file.read_text(encoding="utf-8"))
                self.assertEqual(strata_state["backend"], "strata")
                self.assertEqual(strata_state["port"], strata_port)
                self.assertEqual(strata_state["n_slot"], 3)
                self.assertEqual(strata_state["url"], f"http://127.0.0.1:{strata_port}")
                strata_pid = int(strata_state["pid"])
                strata_tree_pids = [strata_pid] + [p.pid for p in psutil.Process(strata_pid).children(recursive=True)]

                # 3. Switch back to llama.cpp -> must stop Strata tree FIRST
                win.backend_tabs.setCurrentIndex(0)
                self.app.processEvents()
                win.btn_toggle.click()
                ready_llama2 = _process_until(
                    self.app,
                    lambda: "RUNNING" in win.badge_llama.text() and win.active_backend == "llama.cpp",
                    timeout_s=20.0,
                )
                self.assertTrue(ready_llama2, f"llama.cpp failed to restart:\n{win.txt_log.toPlainText()}")
                if win.mcp_process and win.mcp_process.processId() > 0:
                    mcp_pids.add(int(win.mcp_process.processId()))
                self.assertIsNone(win.strata_thread)
                for p in set(strata_tree_pids):
                    self.assertFalse(psutil.pid_exists(p), f"Strata PID {p} survived switch back to llama.cpp")

                llama2_state = json.loads(self.state_file.read_text(encoding="utf-8"))
                llama2_pid = int(llama2_state["pid"])
                llama2_tree_pids = [llama2_pid] + [p.pid for p in psutil.Process(llama2_pid).children(recursive=True)]
        finally:
            # 4. Close dashboard -> must clean up active backend, MCP, telemetry, and .engine_state.json
            win.close()
            self.app.processEvents()

        self.assertFalse(win.telemetry.isRunning())
        self.assertFalse(self.state_file.exists(), ".engine_state.json must be cleared on window close")
        for p in set([pid for pid in (llama_pid,) if pid] + locals().get("llama2_tree_pids", []) + list(mcp_pids)):
            self.assertFalse(psutil.pid_exists(p), f"PID {p} survived window.close()")

    def test_strata_nonzero_exit_after_stdout_eof_reports_strata_error(self):
        fail_cmd = self.tmp_path / "fail_strata.cmd"
        fail_cmd.write_text(
            "@echo off\r\necho starting mock strata...\r\nexit /b 6\r\n",
            encoding="utf-8",
        )
        win = self._create_window()
        win.cfg["strata_cli_path"] = str(fail_cmd)
        win.backend_tabs.setCurrentIndex(1)
        self.app.processEvents()
        try:
            with patch("gui.app_window.find_strata_cli", return_value=str(fail_cmd)):
                win.btn_strata_toggle.click()
                stopped = _process_until(
                    self.app,
                    lambda: win.strata_thread is None and win.badge_strata.text() == "STRATA: ERROR",
                    timeout_s=12.0,
                )

            self.assertTrue(
                stopped,
                f"Expected STRATA: ERROR, got badge={win.badge_strata.text()!r}, status={win.lbl_strata_status.text()!r}",
            )
            self.assertNotEqual(win.badge_strata.text(), "STRATA: OFFLINE")
            self.assertIn("❌", win.lbl_strata_status.text())
            self.assertIn("6", win.lbl_strata_status.text())
            self.assertTrue(win.btn_strata_toggle.isEnabled())
        finally:
            win.close()
            self.app.processEvents()

    def test_check_and_adopt_rejects_unrelated_pid_and_clears_stale_state(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
        try:
            self.state_file.write_text(
                json.dumps({
                    "backend": "strata",
                    "pid": unrelated.pid,
                    "port": 8095,
                    "model_name": "stale-strata-model",
                    "n_slot": 2,
                    "url": "http://127.0.0.1:8095",
                }),
                encoding="utf-8",
            )
            win = self._create_window()
            try:
                # Re-enable real check_and_adopt_running_engine while isolating process_iter from host llama-server
                with patch("gui.app_window.psutil.process_iter", return_value=[]):
                    adopted = _REAL_CHECK_AND_ADOPT(win)

                self.assertFalse(adopted)
                self.assertIsNone(win.running_pid)
                self.assertIsNone(win.active_backend)
                self.assertFalse(self.state_file.exists(), "Stale .engine_state.json must be cleared")
                self.assertEqual(win.badge_strata.text(), "STRATA: OFFLINE")
            finally:
                win.close()
                self.app.processEvents()
        finally:
            if unrelated.poll() is None:
                unrelated.terminate()
                unrelated.wait(timeout=5)

    def test_llama_launch_auto_starts_mcp_and_close_cleans_all(self):
        dummy_llama_script = self.tmp_path / "dummy_llama_mcp_autostart.py"
        dummy_llama_script.write_text(
            "\n".join([
                "import http.server, sys",
                "port = int(sys.argv[1])",
                "class H(http.server.BaseHTTPRequestHandler):",
                "    def do_GET(self):",
                "        self.send_response(200)",
                "        self.end_headers()",
                "        self.wfile.write(b'{\"status\":\"ok\"}')",
                "    def log_message(self, *a): pass",
                "http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()",
            ]),
            encoding="utf-8",
        )

        def fake_build_llama_command(exe_path, model_path, port=8080, **kwargs):
            return [sys.executable, str(dummy_llama_script), str(port)]

        win = self._create_window()
        ensure_calls = []
        orig_ensure = win.ensure_mcp_running

        def spy_ensure(*args, **kwargs):
            res = orig_ensure(*args, **kwargs)
            ensure_calls.append(res)
            return res

        llama_pid = None
        mcp_pid = None
        try:
            with patch.object(app_window, "build_llama_command", side_effect=fake_build_llama_command), \
                 patch.object(win, "ensure_mcp_running", side_effect=spy_ensure):
                self.assertIsNone(win.mcp_process)
                win.backend_tabs.setCurrentIndex(0)
                win.btn_toggle.click()

                ready = _process_until(
                    self.app,
                    lambda: "RUNNING" in win.badge_llama.text() and self.state_file.is_file(),
                    timeout_s=15.0,
                )
                self.assertTrue(ready, f"llama.cpp failed to reach RUNNING:\n{win.txt_log.toPlainText()}")
                self.assertGreaterEqual(len(ensure_calls), 1)
                self.assertIsNotNone(ensure_calls[0])
                self.assertIsNotNone(win.mcp_process)
                self.assertNotEqual(win.mcp_process.state(), QProcess.ProcessState.NotRunning)
                mcp_pid = int(win.mcp_process.processId())
                self.assertGreater(mcp_pid, 0)
                self.assertTrue(psutil.pid_exists(mcp_pid))
                llama_pid = int(json.loads(self.state_file.read_text(encoding="utf-8"))["pid"])
                self.assertTrue(psutil.pid_exists(llama_pid))
        finally:
            win.close()
            self.app.processEvents()

        if mcp_pid:
            self.assertFalse(psutil.pid_exists(mcp_pid), f"MCP PID {mcp_pid} survived window.close()")
        if llama_pid:
            self.assertFalse(psutil.pid_exists(llama_pid), f"llama PID {llama_pid} survived window.close()")

    def test_strata_launch_auto_starts_mcp_and_passes_url_by_offline_flag(self):
        fake_strata_cmd = self.tmp_path / "strata.cmd"
        fake_strata_cmd.write_text("@echo off\r\n", encoding="utf-8")

        captured_calls = []

        class SpyStrataServerThread(QThread):
            log_signal = pyqtSignal(str)
            ready_signal = pyqtSignal(int)
            error_signal = pyqtSignal(str)
            stopped_signal = pyqtSignal()

            def __init__(self, *args, **kwargs):
                super().__init__()
                captured_calls.append({
                    "port": kwargs.get("port"),
                    "offline": kwargs.get("offline"),
                    "mcp_http_url": kwargs.get("mcp_http_url"),
                })
                self.port = int(kwargs.get("port", 8095))
                self.process = None

            def run(self):
                self.ready_signal.emit(self.port)
                self.stopped_signal.emit()

            def stop(self):
                self.wait(1000)

        for offline_flag in (False, True):
            with self.subTest(offline=offline_flag):
                captured_calls.clear()
                win = self._create_window()
                win.cfg["strata_cli_path"] = str(fake_strata_cmd)
                win.edit_strata_port.setText(str(_free_local_port()))
                win.chk_strata_offline.setChecked(offline_flag)
                self.app.processEvents()

                mcp_pid = None
                try:
                    with patch.object(app_window, "find_strata_cli", return_value=str(fake_strata_cmd)), \
                         patch.object(app_window, "StrataServerThread", SpyStrataServerThread):
                        win.backend_tabs.setCurrentIndex(1)
                        win.btn_strata_toggle.click()
                        done = _process_until(self.app, lambda: len(captured_calls) == 1, timeout_s=10.0)
                        self.assertTrue(done)
                        _process_until(self.app, lambda: win.strata_thread is None, timeout_s=5.0)

                        self.assertIsNotNone(win.mcp_process)
                        self.assertNotEqual(win.mcp_process.state(), QProcess.ProcessState.NotRunning)
                        mcp_pid = int(win.mcp_process.processId())
                        self.assertGreater(mcp_pid, 0)
                        self.assertTrue(psutil.pid_exists(mcp_pid))

                        expected_url = None if offline_flag else f"http://127.0.0.1:{win.mcp_port}/mcp"
                        self.assertEqual(captured_calls[0]["offline"], offline_flag)
                        self.assertEqual(captured_calls[0]["mcp_http_url"], expected_url)
                finally:
                    win.close()
                    self.app.processEvents()

                if mcp_pid:
                    self.assertFalse(psutil.pid_exists(mcp_pid), f"MCP PID {mcp_pid} survived window.close()")

    def test_ensure_mcp_running_stopping_race_and_stale_mcp_stopped(self):
        win = self._create_window()
        pid1 = None
        pid2 = None
        try:
            url1 = win.ensure_mcp_running(wait_ready_s=5.0)
            self.assertEqual(url1, f"http://127.0.0.1:{win.mcp_port}/mcp")
            proc1 = win.mcp_process
            self.assertIsNotNone(proc1)
            self.assertNotEqual(proc1.state(), QProcess.ProcessState.NotRunning)
            pid1 = int(proc1.processId())
            self.assertGreater(pid1, 0)
            self.assertTrue(psutil.pid_exists(pid1))

            # Idempotent while already running
            self.assertEqual(win.ensure_mcp_running(wait_ready_s=1.0), url1)
            self.assertIs(win.mcp_process, proc1)

            # Trigger stopping-state race via toggle_mcp(), then immediately call ensure_mcp_running()
            win.toggle_mcp()
            self.assertTrue(win._mcp_stopping)
            url2 = win.ensure_mcp_running(wait_ready_s=5.0)
            self.assertEqual(url2, f"http://127.0.0.1:{win.mcp_port}/mcp")
            self.assertFalse(win._mcp_stopping)

            proc2 = win.mcp_process
            self.assertIsNotNone(proc2)
            self.assertIsNot(proc2, proc1)
            self.assertNotEqual(proc2.state(), QProcess.ProcessState.NotRunning)
            pid2 = int(proc2.processId())
            self.assertGreater(pid2, 0)
            self.assertTrue(_process_until(self.app, lambda: not psutil.pid_exists(pid1), timeout_s=3.0))

            # Stale mcp_stopped() signal from a different QProcess sender must NOT clobber proc2
            stale_proc = QProcess(win)
            stale_proc.finished.connect(win.mcp_stopped)
            stale_proc.finished.emit(0, QProcess.ExitStatus.NormalExit)
            self.app.processEvents()

            self.assertIs(win.mcp_process, proc2)
            self.assertNotEqual(win.mcp_process.state(), QProcess.ProcessState.NotRunning)
            self.assertNotEqual(win.lbl_mcp_status.text(), "● MCP OFFLINE")
            self.assertEqual(win.btn_mcp.text(), "停止 MCP")
        finally:
            win.close()
            self.app.processEvents()

        for pid in (pid1, pid2):
            if pid:
                self.assertFalse(psutil.pid_exists(pid), f"MCP PID {pid} survived window.close()")

    def test_llama_server_thread_polls_health_past_72s_cold_load(self):
        done_event = threading.Event()
        request_count = [0]
        req_lock = threading.Lock()

        class ColdLoadHealthHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                with req_lock:
                    request_count[0] += 1
                    idx = request_count[0]
                if idx <= 120:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"status":"loading model"}')
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ColdLoadHealthHandler)
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        port = int(server.server_address[1])

        fake_now = [1000.0]

        class _FakeTime:
            def __getattr__(self, name):
                return getattr(time, name)

            def monotonic(self):
                return fake_now[0]

            def sleep(self, seconds):
                fake_now[0] += float(seconds)

        class _FakeStdout:
            def readline(self):
                done_event.wait(timeout=5.0)
                return ""

        class _FakeManagedProcess:
            pid = 999991
            stdout = _FakeStdout()
            popen = SimpleNamespace(pid=999991, poll=lambda: 0 if done_event.is_set() else None)

            def poll(self):
                return 0 if done_event.is_set() else None

            def wait(self, timeout=None):
                done_event.wait(timeout=timeout)
                return 0

        ready_ports = []
        thread = LlamaServerThread(
            self.models_dir / "demo-llama.gguf",
            ctx_size=8192,
            port=port,
        )

        def on_ready(p):
            ready_ports.append(p)
            done_event.set()

        thread.ready_signal.connect(on_ready, Qt.ConnectionType.DirectConnection)

        try:
            with patch.object(app_window, "find_llama_server", return_value="llama-server.exe"), \
                 patch.object(app_window, "get_nvidia_gpus", return_value=HOST_GPUS), \
                 patch.object(app_window, "build_llama_command", return_value=["llama-server.exe"]), \
                 patch.object(app_window, "start_managed_llama_server", return_value=_FakeManagedProcess()), \
                 patch.object(app_window, "write_engine_state"), \
                 patch.object(app_window, "terminate_process_tree", side_effect=lambda *a, **kw: done_event.set() or {"ok": True, "remaining_pids": []}), \
                 patch.object(app_window, "time", _FakeTime()):
                thread.run_engine()
                self.app.processEvents()
        finally:
            done_event.set()
            server.shutdown()
            server.server_close()

        self.assertEqual(ready_ports, [port], f"Expected ready_signal after >72s cold load (polls={request_count[0]}, elapsed={fake_now[0] - 1000.0:.1f}s)")
        self.assertTrue(thread._ready_emitted)
        self.assertGreaterEqual(request_count[0], 121)
        self.assertGreater(fake_now[0] - 1000.0, 90.0)

    def test_ensure_mcp_running_aborts_when_closing_or_stopping_during_readiness(self):
        # Case 1: _closing already True -> returns None and spawns nothing
        win = self._create_window()
        try:
            win._closing = True
            self.assertIsNone(win.ensure_mcp_running(wait_ready_s=1.0))
            self.assertIsNone(win.mcp_process)
        finally:
            win.close()
            self.app.processEvents()

        # Cases 2 & 3: Fresh-spawn branch AND reuse branch when _closing/_mcp_stopping
        # flips directly or via re-entrant close()/toggle_mcp() during _wait_mcp_tcp_ready.
        for branch in ("fresh_spawn", "reuse_running"):
            for trigger_name in ("_closing", "_mcp_stopping", "close", "toggle_mcp"):
                with self.subTest(branch=branch, trigger=trigger_name):
                    win = self._create_window()
                    spawned_pids = []
                    tripped = [False]
                    orig_create_conn = socket.create_connection

                    def abort_create_connection(address, *args, **kwargs):
                        if isinstance(address, tuple) and address[0] == "127.0.0.1" and int(address[1]) == int(win.mcp_port):
                            if not tripped[0]:
                                tripped[0] = True
                                if win.mcp_process is not None and win.mcp_process.processId() > 0:
                                    spawned_pids.append(int(win.mcp_process.processId()))
                                if trigger_name == "_closing":
                                    win._closing = True
                                elif trigger_name == "_mcp_stopping":
                                    win._mcp_stopping = True
                                elif trigger_name == "close":
                                    win.close()
                                else:
                                    win.toggle_mcp()
                            raise OSError(f"simulated {trigger_name} during MCP readiness ({branch})")
                        return orig_create_conn(address, *args, **kwargs)

                    try:
                        proc_ref = None
                        if branch == "reuse_running":
                            url0 = win.ensure_mcp_running(wait_ready_s=5.0)
                            self.assertEqual(url0, f"http://127.0.0.1:{win.mcp_port}/mcp")
                            proc_ref = win.mcp_process
                            self.assertIsNotNone(proc_ref)
                            self.assertGreater(int(proc_ref.processId()), 0)

                        with patch("gui.app_window.socket.create_connection", side_effect=abort_create_connection):
                            res = win.ensure_mcp_running(wait_ready_s=2.0)

                        # Must abort, terminate, and clear IMMEDIATELY on return without waiting for QTimer/close()
                        self.assertIsNone(res)
                        self.assertTrue(
                            win.mcp_process is None or win.mcp_process.state() == QProcess.ProcessState.NotRunning,
                            f"mcp_process still running on {branch}/{trigger_name} return",
                        )
                        if proc_ref is not None:
                            self.assertEqual(proc_ref.state(), QProcess.ProcessState.NotRunning)
                        self.assertTrue(spawned_pids, f"Expected readiness probe to observe running MCP PID on {branch}/{trigger_name}")
                        for p in spawned_pids:
                            self.assertFalse(psutil.pid_exists(p), f"MCP PID {p} survived {branch}/{trigger_name} return")
                    finally:
                        win.close()
                        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
