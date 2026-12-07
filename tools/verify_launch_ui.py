"""Offscreen UI and real local MCP verification, without starting a model."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QProcess
from PyQt6.QtGui import QFontDatabase, QFont
from unittest.mock import patch
from gui.app_window import MidnightDashboardWindow, CYBERPUNK_GLOBAL_QSS
from core.server_runner import build_llama_command


async def inspect_mcp(port):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            result = await session.list_tools()
            names = sorted(tool.name for tool in result.tools)
            assert len(names) == 10, names
            denied = await session.call_tool("tool_write_file", {
                "relative_path": "verification_must_not_exist.txt", "content": "denied", "secret_key": ""})
            assert not (ROOT / "verification_must_not_exist.txt").exists()
            assert any("DENIED" in getattr(item, "text", "") for item in denied.content)
            models = await session.call_tool("tool_list_models", {})
            assert not getattr(models, "is_error", getattr(models, "isError", False))
            math_result = await session.call_tool("tool_symbolic_math", {"expression": "x**2-4"})
            assert not getattr(math_result, "is_error", getattr(math_result, "isError", False))
            assert any("-2" in getattr(item, "text", "") for item in math_result.content)
            return names


def main():
    artifact = ROOT / "docs" / "verification" / "gpu_revert_equal_panels_20261116"
    artifact.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    for font in ("segoeui.ttf", "msjh.ttc", "consola.ttf"):
        QFontDatabase.addApplicationFont("C:/Windows/Fonts/" + font)
    app.setFont(QFont("Microsoft JhengHei UI", 9))
    app.setStyleSheet(CYBERPUNK_GLOBAL_QSS)
    # Do not adopt or stop any pre-existing engine, read sensors, or write settings.
    with patch.object(MidnightDashboardWindow, "start_telemetry"), \
         patch.object(MidnightDashboardWindow, "refresh_models"), \
         patch.object(MidnightDashboardWindow, "check_and_adopt_running_engine"), \
         patch("gui.app_window.save_settings"):
        window = MidnightDashboardWindow()
        window.edit_key.setText("REDACTED")
        window.resize(1705, 910)
        window.show()
        try:
            for _ in range(12):
                app.processEvents()
            assert not hasattr(window, "gpu_buttons")
            assert window.backend_tabs.count() == 4
            assert window.backend_tabs.isAncestorOf(window.card_mcp)
            assert not window.col_right_widget.isAncestorOf(window.card_mcp)
            assert window.col_right_widget.isAncestorOf(window.card_log)
            assert window.col_right_widget.layout().count() == 1
            prev_backend = window.cfg.get("active_backend")
            window.backend_tabs.setCurrentIndex(2)
            app.processEvents()
            assert window.cfg.get("active_backend") == prev_backend
            mcp_panel_height = window.card_mcp.height()
            window.backend_tabs.setCurrentIndex(0)
            app.processEvents()
            window.combo_start_mode.setCurrentIndex(1)
            assert not window.btn_toggle.isEnabled()
            assert window.server_thread is None
            window.toggle_mcp()
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                app.processEvents()
                if "10 tools" in window.lbl_mcp_status.text():
                    break
                time.sleep(0.02)
            assert "10 tools" in window.lbl_mcp_status.text(), window.txt_log.toPlainText()
            names = asyncio.run(inspect_mcp(window.mcp_port))
            window.grab().save(str(artifact / "dashboard.png"))
            geometry = {"log_panel_height": window.card_log.height(), "log_height": window.txt_log.height(), "calc_height": window.txt_calc_log.height(),
                        "mcp_panel_height": mcp_panel_height, "watch_panel_height": window.card_watch.height(),
                        "network_panel_height": window.net_box.height(), "backend_tabs_count": window.backend_tabs.count()}
            window.toggle_mcp()
            deadline = time.monotonic() + 6
            while window.mcp_process is not None and window.mcp_process.state() != QProcess.ProcessState.NotRunning and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.02)
            assert window.mcp_process is None or window.mcp_process.state() == QProcess.ProcessState.NotRunning
            window.combo_start_mode.setCurrentIndex(0)
            assert window.btn_toggle.isEnabled()
            # Starting MCP alongside full mode still must not start a model.
            window.toggle_mcp()
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                app.processEvents()
                if "10 tools" in window.lbl_mcp_status.text():
                    break
                time.sleep(0.02)
            assert "10 tools" in window.lbl_mcp_status.text()
            assert window.server_thread is None
            window.close()
            assert window.mcp_process is None or window.mcp_process.state() == QProcess.ProcessState.NotRunning
            command = build_llama_command(str(ROOT / "llama-server.exe"), "not-loaded.gguf", main_gpu=1, tensor_split="4,3")
            # --version parses every launch argument, then exits without loading weights.
            parsed = subprocess.run(command + ["--version"], capture_output=True, text=True, timeout=20)
            assert parsed.returncode == 0, parsed.stderr
            result = dict(tools=names, geometry=geometry, mcp_initialize=True, mcp_list_tools=True,
                          mcp_readonly_call=True, protected_write_denied=True, mcp_stopped=True,
                          close_stops_mcp=True, model_started=False, engine_argument_parse_exit=parsed.returncode,
                          no_mmap_arguments=command[command.index("--load-mode"):command.index("--load-mode") + 2]
                          if "--load-mode" in command else ["--no-mmap"])
            (artifact / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2))
        finally:
            window.close()
            app.processEvents()


if __name__ == "__main__":
    main()
