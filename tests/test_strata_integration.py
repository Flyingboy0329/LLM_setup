"""Black-box integration tests for Strata headless CLI, n-slot concurrency, and R5 services."""
import concurrent.futures
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import psutil

import core.tools as core_tools
import network.tunnel as tunnel_mod
import tools.mcp_server as mcp_server_mod
import tools.system_tools as system_tools_mod
from core.process_manager import terminate_process_tree
from core.strata_runner import (
    DEFAULT_STRATA_CMD,
    STRATA_INSTALL_DIR,
    _synthesize_config_from_pack,
    build_strata_runtime_config,
    build_strata_serve_command,
    find_strata_cli,
    start_strata_server,
    validate_strata_environment,
)
from network.tunnel import NgrokTunnelManager, build_ngrok_command


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class StrataIntegrationTests(unittest.TestCase):
    def test_find_strata_cli_never_returns_strata_desktop(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            forbidden = tmp_path / "strata-desktop.exe"
            forbidden.write_text("gui", encoding="utf-8")

            with patch("core.strata_runner.DEFAULT_STRATA_CMD", tmp_path / "missing_strata.cmd"), \
                 patch("core.strata_runner.shutil.which", return_value=str(forbidden)):
                self.assertIsNone(find_strata_cli(str(forbidden)))

            valid_cmd = tmp_path / "strata.cmd"
            valid_cmd.write_text("@echo off\r\n", encoding="utf-8")
            resolved = find_strata_cli(str(valid_cmd))
            self.assertIsNotNone(resolved)
            self.assertNotIn("strata-desktop", resolved.lower())
            self.assertEqual(Path(resolved), valid_cmd.resolve())

    def test_validate_strata_environment_reports_readable_errors_without_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            valid_cmd = tmp_path / "strata.cmd"
            valid_cmd.write_text("@echo off\r\n", encoding="utf-8")
            desktop_exe = tmp_path / "strata-desktop.exe"
            desktop_exe.write_text("gui", encoding="utf-8")
            valid_model_dir = tmp_path / "pack_dir"
            valid_model_dir.mkdir()

            ok, msg = validate_strata_environment(None, {"path": str(valid_model_dir)}, n_slot=2, ctx_size=8192)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

            ok, msg = validate_strata_environment(str(desktop_exe), {"path": str(valid_model_dir)}, n_slot=2, ctx_size=8192)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

            ok, msg = validate_strata_environment(str(tmp_path / "missing.cmd"), {"path": str(valid_model_dir)}, n_slot=2, ctx_size=8192)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

            ok, msg = validate_strata_environment(str(valid_cmd), None, n_slot=2, ctx_size=8192)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

            ok, msg = validate_strata_environment(str(valid_cmd), {"path": str(tmp_path / "no_such_model")}, n_slot=2, ctx_size=8192)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

            ok, msg = validate_strata_environment(
                str(valid_cmd),
                {"path": str(valid_model_dir), "launchable": False, "issue": "Requires pack"},
                n_slot=2,
                ctx_size=8192,
            )
            self.assertFalse(ok)
            self.assertIn("pack", msg.lower())

            ok, msg = validate_strata_environment(str(valid_cmd), {"path": str(valid_model_dir)}, n_slot=0, ctx_size=8192)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

            ok, msg = validate_strata_environment(str(valid_cmd), {"path": str(valid_model_dir)}, n_slot=4, ctx_size=256)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)

            ok, msg = validate_strata_environment(str(valid_cmd), {"path": str(valid_model_dir)}, n_slot=4, ctx_size=8192)
            self.assertTrue(ok)
            self.assertEqual(msg, "OK")

    def test_build_strata_serve_command_is_headless_and_excludes_mcp_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ready_file = tmp_path / "ready.json"
            ready_file.write_text("stale", encoding="utf-8")

            cmd = build_strata_serve_command(
                r"C:\Strata\bin\strata.cmd",
                tmp_path / "strata-runtime.json",
                host="127.0.0.1",
                port=8095,
                n_slot=4,
                offline=True,
                engine="strata",
                ready_file=ready_file,
                shutdown_timeout=5.0,
                output_format="jsonl",
            )
            joined = " ".join(cmd).lower()
            self.assertIn("strata.cmd", joined)
            self.assertIn("serve", cmd)
            self.assertIn("--profile", cmd)
            self.assertEqual(cmd[cmd.index("--parallel") + 1], "4")
            self.assertIn("--offline", cmd)
            self.assertIn("--ready-file", cmd)
            self.assertNotIn("strata-desktop.exe", joined)
            self.assertNotIn("--mcp-config", cmd)
            self.assertFalse(ready_file.exists(), "Pre-existing ready-file must be unlinked for O_EXCL")

    def test_real_strata_mock_nslot_4_concurrent_agents_and_cleanup(self):
        strata_cmd = find_strata_cli(str(DEFAULT_STRATA_CMD))
        if not strata_cmd:
            self.skipTest("strata.cmd is not installed on this host")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tok_dir = tmp_path / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            profile_path = tmp_path / "strata-mock-nslot4.json"
            ready_file = tmp_path / "ready-nslot4.json"

            profile_path.write_text(
                json.dumps({
                    "exe": "component:strata",
                    "tokenizer": str(tok_dir),
                    "arch": "strata",
                    "cwd": str(Path(strata_cmd).parent.parent.parent),
                    "model_name": "mock-nslot4-model",
                    "args": ["--vram-reserve-mib", "1024"],
                }),
                encoding="utf-8",
            )

            port = _free_local_port()
            cmd = build_strata_serve_command(
                strata_cmd,
                profile_path,
                host="127.0.0.1",
                port=port,
                n_slot=4,
                offline=True,
                engine="mock",
                ready_file=ready_file,
                shutdown_timeout=2.0,
                output_format="jsonl",
            )
            managed = start_strata_server(
                cmd,
                port=port,
                model_name="mock-nslot4-model",
                cleanup_paths=[profile_path, ready_file],
            )
            tracked_pids = [managed.pid]
            try:
                deadline = time.monotonic() + 25.0
                ready_data = None
                while time.monotonic() < deadline:
                    if ready_file.is_file():
                        try:
                            ready_data = json.loads(ready_file.read_text(encoding="utf-8"))
                            break
                        except json.JSONDecodeError:
                            pass
                    if managed.poll() is not None:
                        out = managed.stdout.read() if managed.stdout else ""
                        self.fail(f"Mock Strata exited early ({managed.returncode}):\n{out}")
                    time.sleep(0.1)

                self.assertIsNotNone(ready_data, "Timed out waiting for Strata ready-file")
                self.assertEqual(int(ready_data["bound_port"]), port)
                tracked_pids.extend(p.pid for p in psutil.Process(managed.pid).children(recursive=True))

                endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

                def send_agent_request(agent_idx: int):
                    body = json.dumps({
                        "model": "mock-nslot4-model",
                        "messages": [{"role": "user", "content": f"Concurrent agent #{agent_idx}"}],
                        "max_tokens": 128,
                        "stream": False,
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        endpoint,
                        data=body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [pool.submit(send_agent_request, i) for i in range(4)]
                    responses = [f.result(timeout=20) for f in futures]

                self.assertEqual(len(responses), 4)
                for status, payload in responses:
                    self.assertEqual(status, 200)
                    self.assertIsInstance(payload.get("choices"), list)
                    self.assertGreater(len(payload["choices"]), 0)
                    msg_content = payload["choices"][0].get("message", {}).get("content", "")
                    self.assertTrue(len(msg_content) > 0)
            finally:
                stop_res = terminate_process_tree(managed, graceful_timeout_s=2.0)

            self.assertTrue(stop_res["ok"], f"Remaining PIDs: {stop_res}")
            self.assertEqual(stop_res["remaining_pids"], [])
            for p in set(tracked_pids):
                self.assertFalse(psutil.pid_exists(p), f"PID {p} survived cleanup")

    def test_r5_ngrok_tunnel_manager_and_mcp_active_backend_and_models(self):
        cmd_preview = build_ngrok_command(8095, "demo-ai.ngrok-free.app", ngrok_exe="ngrok.exe")
        self.assertEqual(
            cmd_preview,
            ["ngrok.exe", "http", "8095", "--host-header=rewrite", "--url", "demo-ai.ngrok-free.app"],
        )

        # Controlled NgrokTunnelManager start -> retarget -> stop lifecycle
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_ngrok = tmp_path / "ngrok.exe"
            fake_ngrok.write_text("placeholder", encoding="utf-8")

            from core.process_manager import spawn_managed_process as real_spawn

            recorded_cmds = []

            def fake_spawn(cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                # Launch a benign sleeping python process under the real Job Object
                return real_spawn(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    cwd=tmp_path,
                    backend="ngrok",
                    port=kwargs.get("port", 0),
                )

            mgr = NgrokTunnelManager(ngrok_exe=str(fake_ngrok))
            with patch("network.tunnel.spawn_managed_process", side_effect=fake_spawn):
                res_start = mgr.start(8095, domain="demo.ngrok.app", poll_url=False)
                self.assertTrue(res_start["ok"])
                self.assertEqual(mgr.target_port, 8095)
                self.assertIn("--host-header=rewrite", res_start["command"])
                pid1 = mgr.pid
                self.assertIsNotNone(pid1)

                res_retarget = mgr.retarget(8096, domain="demo.ngrok.app", poll_url=False)
                self.assertTrue(res_retarget["ok"])
                self.assertTrue(res_retarget["retargeted"])
                self.assertEqual(mgr.target_port, 8096)
                self.assertIn("--host-header=rewrite", res_retarget["command"])
                self.assertFalse(psutil.pid_exists(pid1), "Old ngrok process must terminate on retarget")
                pid2 = mgr.pid

                stop_res = mgr.stop()
                self.assertTrue(stop_res["ok"])
                self.assertFalse(mgr.is_running)
                self.assertFalse(psutil.pid_exists(pid2))

            self.assertEqual(recorded_cmds[0][1:4], ["http", "8095", "--host-header=rewrite"])
            self.assertEqual(recorded_cmds[1][1:4], ["http", "8096", "--host-header=rewrite"])

            # Verify active backend endpoint & MCP telemetry + shared model listing
            state_file = tmp_path / ".engine_state.json"
            models_dir = tmp_path / "shared_models"
            models_dir.mkdir()
            (models_dir / "qwen-test.gguf").write_bytes(b"GGUF" + b"\x00" * 16)
            pack_dir = models_dir / "strata-pack-demo"
            pack_dir.mkdir()
            (pack_dir / "index.txt").write_text("idx", encoding="utf-8")
            (pack_dir / "dense.bin").write_bytes(b"\x01" * 16)

            state_file.write_text(
                json.dumps({
                    "backend": "strata",
                    "pid": os.getpid(),
                    "port": 8095,
                    "model_name": "strata-pack-demo",
                    "n_slot": 4,
                    "url": "http://127.0.0.1:8095",
                }),
                encoding="utf-8",
            )

            with patch.object(core_tools, "STATE_FILE", state_file), \
                 patch.object(system_tools_mod, "STATE_FILE", state_file), \
                 patch("core.tools.load_settings", return_value={"custom_models_dir": str(models_dir)}), \
                 patch("core.config_manager.load_settings", return_value={"custom_models_dir": str(models_dir)}), \
                 patch("core.hardware.get_nvidia_gpus", return_value=[]):
                c_ep = core_tools.get_active_backend_endpoint()
                s_ep = system_tools_mod.get_active_backend_endpoint()
                mcp_ep = mcp_server_mod.tool_active_backend()
                telemetry = mcp_server_mod.tool_system_telemetry()

                for ep in (c_ep, s_ep, mcp_ep, telemetry["active_backend"]):
                    self.assertTrue(ep["active"])
                    self.assertEqual(ep["backend"], "strata")
                    self.assertEqual(ep["port"], 8095)
                    self.assertEqual(ep["url"], "http://127.0.0.1:8095")
                    self.assertEqual(ep["n_slot"], 4)
                    self.assertEqual(ep["model_name"], "strata-pack-demo")

                mcp_models = mcp_server_mod.tool_list_models()
                self.assertIsInstance(mcp_models, list)
                self.assertTrue(all(isinstance(m, str) for m in mcp_models))
                self.assertIn("qwen-test.gguf", mcp_models)
                self.assertIn("[Strata] strata-pack-demo", mcp_models)

                structured_models = core_tools.list_local_models()
                backends = {(m["name"], m["backend"]) for m in structured_models}
                self.assertIn(("qwen-test.gguf", "llama.cpp"), backends)
                self.assertIn(("strata-pack-demo", "strata"), backends)

                # Dead PID in state file must report inactive
                state_file.write_text(
                    json.dumps({"backend": "strata", "pid": 99999999, "port": 8095}),
                    encoding="utf-8",
                )
                self.assertFalse(core_tools.get_active_backend_endpoint()["active"])
                self.assertFalse(system_tools_mod.get_active_backend_endpoint()["active"])

    def test_optional_local_strata_install_plan_dry_run(self):
        strata_cmd = find_strata_cli(str(DEFAULT_STRATA_CMD))
        if not strata_cmd or not STRATA_INSTALL_DIR.is_dir():
            self.skipTest("No local Strata install directory available")

        profiles = [
            p for p in sorted(STRATA_INSTALL_DIR.glob("strata-*.json"))
            if not p.name.lower().endswith(".shared-settings.json")
        ]
        if not profiles:
            self.skipTest("No strata-*.json profiles found in local Strata install dir")

        proc = subprocess.run(
            ["cmd.exe", "/c", strata_cmd, "serve", "--profile", str(profiles[0]), "--plan", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        plan_json = json.loads(proc.stdout)
        self.assertIsInstance(plan_json, dict)

    def test_build_strata_serve_command_rejects_invalid_nslot_and_port(self):
        for bad_slot in (0, -1, 1025, True, "2"):
            with self.subTest(bad_slot=bad_slot):
                with self.assertRaises(ValueError):
                    build_strata_serve_command(
                        r"C:\Strata\bin\strata.cmd",
                        "profile.json",
                        port=8095,
                        n_slot=bad_slot,  # type: ignore[arg-type]
                    )

        for bad_port in (0, -1, 65536, False, True):
            with self.subTest(bad_port=bad_port):
                with self.assertRaises(ValueError):
                    build_strata_serve_command(
                        r"C:\Strata\bin\strata.cmd",
                        "profile.json",
                        port=bad_port,  # type: ignore[arg-type]
                        n_slot=2,
                    )

    def _create_synthetic_qwen4_layout(self, root: Path, *, include_install_config: bool = True):
        pack_dir = root / "packs" / "qwen4-35b-a3b-ud-q4_k_xl"
        tok_dir = pack_dir / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        (pack_dir / "dense.bin").write_bytes(b"\x01" * 64)
        (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")

        paired_dir = root / "models" / "qwen4-35b-a3b"
        paired_dir.mkdir(parents=True, exist_ok=True)
        trunk_file = paired_dir / "trunk40.gguf"
        ple_file = paired_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
        profile_file = paired_dir / "expert-profile-40x256.bin"
        mmproj_file = paired_dir / "mmproj-BF16.gguf"
        for f in (trunk_file, ple_file, profile_file, mmproj_file):
            f.write_bytes(b"\x02" * 32)
        (paired_dir / "mtp-rt").mkdir(parents=True, exist_ok=True)

        install_dir = root / "install"
        install_dir.mkdir(parents=True, exist_ok=True)
        install_log = install_dir / "strata-qwen4-35b-a3b-ud-q4_k_xl.log"
        if include_install_config:
            install_cfg = {
                "exe": "component:strata-q4-lite",
                "arch": "qwen4exp_q4_lite",
                "cwd": str(root / "control"),
                "tokenizer": str(tok_dir),
                "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                "log": str(install_log),
                "drafting": "off",
                "effort": "high",
                "thinking": "on",
                "shape_title": "Qwen Qwen4-35B-A3B",
                "qwen4_mtp": str(paired_dir / "mtp-rt"),
                "qwen4_mtp_mode": "auto",
                "qwen4_mtp_spec": 3,
                "vision": {
                    "exe": "strata-vision.exe",
                    "mmproj": str(mmproj_file),
                    "model": str(trunk_file),
                    "gpu": False,
                    "max_tokens": 300,
                    "threads": 10,
                },
                "args": [
                    "--pack", str(pack_dir),
                    "--native", str(trunk_file),
                    "--native-dense-gguf", str(trunk_file),
                    "--ple-gguf", str(ple_file),
                    "--expert-profile", str(profile_file),
                    "--expert-cache", "auto",
                    "--prefill", "4096",
                    "--vram-reserve-mib", "512",
                    "--kv", "int8",
                    "--vision",
                    "--spec", "2",
                    "--max-context", "65536",
                    "--kv-resident", "32768",
                ],
            }
            (install_dir / "strata-qwen4-35b-a3b-ud-q4_k_xl.json").write_text(
                json.dumps(install_cfg, indent=2),
                encoding="utf-8",
            )
        model_entry = {
            "name": "qwen4-35b-a3b-ud-q4_k_xl",
            "path": str(pack_dir),
            "pack_dir": str(pack_dir),
            "kind": "pack",
        }
        return model_entry, pack_dir, install_dir, install_log

    def test_synthesize_config_from_pack_preserves_flags_vision_and_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_entry, pack_dir, install_dir, install_log = self._create_synthetic_qwen4_layout(
                tmp_path, include_install_config=True
            )
            with patch("core.strata_runner.STRATA_INSTALL_DIR", install_dir):
                cfg = _synthesize_config_from_pack(model_entry, pack_dir)

            args = cfg["args"]
            self.assertEqual(args[args.index("--prefill") + 1], "4096")
            self.assertEqual(args[args.index("--spec") + 1], "2")
            self.assertEqual(args[args.index("--kv-resident") + 1], "32768")
            self.assertIsInstance(cfg.get("vision"), dict)
            self.assertIn("--vision", args)
            self.assertEqual(cfg.get("log"), str(install_log))
            self.assertEqual(cfg.get("qwen4_mtp_spec"), 3)

            # Without install_fallback: --prefill and --spec defaults still applied, no real install log touched
            empty_install = tmp_path / "empty_install"
            empty_install.mkdir()
            with patch("core.strata_runner.STRATA_INSTALL_DIR", empty_install):
                cfg_no_fallback = _synthesize_config_from_pack(model_entry, pack_dir)
            args_nf = cfg_no_fallback["args"]
            self.assertEqual(args_nf[args_nf.index("--prefill") + 1], "4096")
            self.assertEqual(args_nf[args_nf.index("--spec") + 1], "2")
            self.assertNotIn("log", cfg_no_fallback)

    def test_build_strata_runtime_config_qwen4_65536_k8v4_and_isolated_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runtime_dir = tmp_path / "runtime"
            model_entry, _, install_dir, _ = self._create_synthetic_qwen4_layout(
                tmp_path, include_install_config=True
            )
            hw_plan = {
                "vram_reserve_mib": 512,
                "strata_gpu_roles": {"0": "main", "1": "helper"},
                "strata_gpu_order": [1, 0],
            }
            with patch("core.strata_runner.STRATA_INSTALL_DIR", install_dir):
                rt_path, is_temp = build_strata_runtime_config(
                    model_entry,
                    hardware_plan=hw_plan,
                    ctx_size=65536,
                    kv_type="k8v4",
                    offline=True,
                    runtime_dir=runtime_dir,
                )

            self.assertTrue(is_temp)
            self.assertEqual(rt_path.parent, runtime_dir)
            cfg = json.loads(rt_path.read_text(encoding="utf-8"))
            args = cfg["args"]
            self.assertEqual(args[args.index("--prefill") + 1], "4096")
            self.assertIn("--spec", args)
            self.assertEqual(args[args.index("--kv-resident") + 1], "32768")
            self.assertIsInstance(cfg.get("vision"), dict)
            self.assertIn("--vision", args)
            self.assertGreaterEqual(int(args[args.index("--vram-reserve-mib") + 1]), 1024)
            self.assertEqual(args[args.index("--max-context") + 1], "65536")
            self.assertEqual(args[args.index("--kv") + 1], "k8v4")
            self.assertIn("log", cfg)
            self.assertEqual(Path(cfg["log"]).parent, runtime_dir)
            self.assertTrue(Path(cfg["log"]).parent.is_dir())

    def test_build_strata_runtime_config_strips_kv_resident_below_65536(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runtime_dir = tmp_path / "runtime"
            model_entry, _, install_dir, _ = self._create_synthetic_qwen4_layout(
                tmp_path, include_install_config=True
            )
            hw_plan = {"vram_reserve_mib": 1024}
            with patch("core.strata_runner.STRATA_INSTALL_DIR", install_dir):
                rt_path, _ = build_strata_runtime_config(
                    model_entry,
                    hardware_plan=hw_plan,
                    ctx_size=32768,
                    kv_type="k8v4",
                    offline=True,
                    runtime_dir=runtime_dir,
                )

            cfg = json.loads(rt_path.read_text(encoding="utf-8"))
            args = cfg["args"]
            self.assertNotIn("--kv-resident", args)
            self.assertFalse(any(str(a).startswith("--kv-resident=") for a in args))
            self.assertEqual(args[args.index("--max-context") + 1], "32768")

    def test_synthesized_qwen4_profile_plan_json_has_no_vision_warning(self):
        strata_cmd = find_strata_cli(str(DEFAULT_STRATA_CMD))
        qwen4_pack = Path.home() / "AppData" / "Local" / "Strata" / "Strata-data" / "packs" / "qwen4-35b-a3b-ud-q4_k_xl"
        if not strata_cmd or not qwen4_pack.is_dir():
            self.skipTest("strata.cmd or qwen4-35b-a3b-ud-q4_k_xl pack is not installed on this host")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rt_path, _ = build_strata_runtime_config(
                {
                    "name": "qwen4-35b-a3b-ud-q4_k_xl",
                    "path": str(qwen4_pack),
                    "pack_dir": str(qwen4_pack),
                    "kind": "pack",
                },
                hardware_plan={
                    "vram_reserve_mib": 1024,
                    "strata_gpu_roles": {"0": "main", "1": "helper"},
                    "strata_gpu_order": [1, 0],
                },
                ctx_size=65536,
                kv_type="k8v4",
                offline=True,
                runtime_dir=tmp_path,
            )
            rt_cfg = json.loads(rt_path.read_text(encoding="utf-8"))
            self.assertEqual(Path(rt_cfg["log"]).parent, tmp_path)

            proc = subprocess.run(
                ["cmd.exe", "/c", strata_cmd, "serve", "--profile", str(rt_path), "--parallel", "4", "--plan", "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload.get("ok"), payload)

            inner_plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
            notes = list(inner_plan.get("notes") or []) + list(payload.get("notes") or [])
            notes_text = " ".join(str(n) for n in notes)
            self.assertNotIn("no --vision in its args", notes_text)
            self.assertNotIn("no --vision in its args", proc.stdout)
            self.assertNotIn("no --vision in its args", proc.stderr)


if __name__ == "__main__":
    unittest.main()
