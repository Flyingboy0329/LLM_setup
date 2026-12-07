"""Tests for CompactionProxyServer (OpenAI + Anthropic + /compact), presets, and llama n-slot/KV."""
from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication

from core.compaction_proxy import CompactionProxyServer
from core.server_runner import build_llama_command, find_llama_server
from core.strata_runner import build_strata_runtime_config, build_strata_update_command
import gui.app_window as app_window


class CompactionProxyTests(unittest.TestCase):
    def test_strata_custom_layer_split_19_and_llama_nslot_kv_flags(self):
        exe = find_llama_server()
        cmd_q4 = build_llama_command(exe, "dummy.gguf", port=18080, ctx_size=8192, parallel_slots=4, kv_type="q4_0")
        self.assertIn("--context-shift", cmd_q4)
        self.assertIn("--ui-mcp-proxy", cmd_q4)
        self.assertEqual(cmd_q4[cmd_q4.index("-np") + 1], "4")
        self.assertEqual(cmd_q4[cmd_q4.index("--cache-type-k") + 1], "q4_0")
        self.assertEqual(cmd_q4[cmd_q4.index("--cache-type-v") + 1], "q4_0")

        cmd_fp16 = build_llama_command(exe, "dummy.gguf", port=18080, ctx_size=8192, parallel_slots=2, kv_type="fp16")
        self.assertEqual(cmd_fp16[cmd_fp16.index("-np") + 1], "2")
        self.assertNotIn("--cache-type-k", cmd_fp16)

        upd_cmd = build_strata_update_command("C:\\Strata\\strata.cmd")
        self.assertEqual(upd_cmd[-2:], ["update", "--yes"])
        chk_cmd = build_strata_update_command("C:\\Strata\\strata.cmd", check_only=True)
        self.assertIn("--check", chk_cmd)

        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td) / "packs" / "demo"
            (pack_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
            (pack_dir / "dense.bin").write_bytes(b"ok")
            (pack_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
            entry = {"name": "demo", "path": str(pack_dir), "kind": "pack", "pack_dir": str(pack_dir)}
            plan = {
                "vram_reserve_mib": 1024,
                "secondary_reserve_mb": 512,
                "strata_gpu_order": [1, 0],
                "strata_gpu_roles": {"0": "main", "1": "helper"},
            }
            rt_path, _ = build_strata_runtime_config(
                entry,
                hardware_plan=plan,
                ctx_size=16384,
                kv_type="k8v4",
                layer_split="19",
                runtime_dir=Path(td) / "rt",
            )
            cfg = json.loads(rt_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["layer_split"], "19")

    def test_compaction_proxy_openai_anthropic_and_manual_compact(self):
        captured = []

        class MockBackend(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append((self.path, data))
                if self.path == "/v1/messages":
                    sys_txt = str(data.get("system") or "")
                    is_sum = "精簡壓縮為結構化記憶摘要" in sys_txt and "[AI 對話記憶壓縮摘要]" not in sys_txt
                    text = "• Anthropic 摘要重點" if is_sum else "Anthropic 最終回覆"
                    out = json.dumps({"id": "msg_1", "type": "message", "role": "assistant", "content": [{"type": "text", "text": text}]}).encode("utf-8")
                else:
                    msgs = data.get("messages") or []
                    is_sum = len(msgs) == 2 and "精簡壓縮為結構化記憶摘要" in str(msgs[0].get("content", ""))
                    text = "• OpenAI 摘要重點" if is_sum else "OpenAI 最終回覆"
                    out = json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        backend = HTTPServer(("127.0.0.1", 0), MockBackend)
        backend_port = backend.server_address[1]
        b_thread = threading.Thread(target=backend.serve_forever, daemon=True)
        b_thread.start()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            proxy_port = s.getsockname()[1]

        logs = []
        proxy = CompactionProxyServer(
            listen_port=proxy_port,
            backend_port=backend_port,
            ctx_size=2048,
            threshold_ratio=0.75,
            keep_recent=4,
            log_callback=logs.append,
        )
        proxy.start()
        try:
            # 1. OpenAI auto-compaction
            long_msgs = [{"role": "system", "content": "You are helpful."}]
            for i in range(10):
                long_msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": ("長對話測試內容 " * 80) + f"#{i}"})
            req = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                data=json.dumps({"model": "test", "messages": long_msgs, "stream": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"], "OpenAI 最終回覆")
            self.assertIn("AI 對話記憶壓縮摘要", captured[-1][1]["messages"][1]["content"])

            # 2. Anthropic /v1/messages auto-compaction
            req_ant = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/messages",
                data=json.dumps({"model": "claude-local", "system": "Base sys", "messages": long_msgs[1:], "stream": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ant, timeout=10) as r:
                self.assertEqual(json.loads(r.read().decode("utf-8"))["content"][0]["text"], "Anthropic 最終回覆")
            self.assertIn("AI 對話記憶壓縮摘要", captured[-1][1]["system"])
            self.assertEqual(len(captured[-1][1]["messages"]), 4)

            # 3. Manual /compact command (SSE stream)
            short_msgs = [
                {"role": "user", "content": "第一句"},
                {"role": "assistant", "content": "收到第一句"},
                {"role": "user", "content": "/compact 保留重點"},
            ]
            req_cmd = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                data=json.dumps({"model": "test", "messages": short_msgs, "stream": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_cmd, timeout=10) as r:
                raw_sse = r.read().decode("utf-8")
                self.assertIn("已完成手動壓縮", raw_sse)
                self.assertIn("data: [DONE]", raw_sse)
                self.assertIn("OpenAI 摘要重點", raw_sse)
        finally:
            proxy.stop()
            backend.shutdown()
            backend.server_close()
            b_thread.join(timeout=2.0)

    def test_strata_presets_and_llama_controls_in_ui(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "settings.json"
            cfg_file.write_text("{}", encoding="utf-8")
            with patch.object(app_window, "load_settings", side_effect=lambda: json.loads(cfg_file.read_text(encoding="utf-8"))), \
                 patch.object(app_window, "save_settings", side_effect=lambda d: cfg_file.write_text(json.dumps(d), encoding="utf-8")):
                win = app_window.MidnightDashboardWindow()
                try:
                    win.apply_strata_preset("solo")
                    self.assertEqual(win.spin_strata_nslot.value(), 1)
                    self.assertEqual(win.combo_strata_kv.currentText(), "int8")
                    self.assertEqual(win.edit_strata_ctx.text(), "32768")

                    win.apply_strata_preset("multi")
                    self.assertEqual(win.spin_strata_nslot.value(), 4)
                    self.assertEqual(win.combo_strata_kv.currentText(), "k8v4")
                    self.assertEqual(win.edit_strata_ctx.text(), "65536")

                    win.spin_llama_nslot.setValue(3)
                    win.combo_llama_kv.setCurrentText("q4_0")
                    saved = json.loads(cfg_file.read_text(encoding="utf-8"))
                    self.assertEqual(saved["llama_n_slot"], 3)
                    self.assertEqual(saved["llama_kv_type"], "q4_0")
                finally:
                    win.close()
                    app.processEvents()


if __name__ == "__main__":
    unittest.main()
