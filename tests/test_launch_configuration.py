import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core.server_runner import WORKSPACE_DIR, build_llama_command, find_llama_server


def gpu(index, mb, kind="dedicated"):
    return dict(index=index, total_mb=mb, total_gb=mb / 1024, memory_type=kind)


class LaunchConfigurationTests(unittest.TestCase):
    def test_old_and_new_engines_disable_mmap(self):
        for help_text, expected in (("--no-mmap", ["--no-mmap"]),
                                    ("--load-mode MODE", ["--load-mode", "none"])):
            with patch("core.server_runner.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=help_text, stderr="")):
                command = build_llama_command("engine", "test.gguf", main_gpu=1, tensor_split="4,3")
            self.assertEqual(command[command.index("--main-gpu") + 1], "1")
            self.assertEqual(command[command.index("--tensor-split") + 1], "4,3")
            for flag in expected:
                self.assertIn(flag, command)

    def test_unknown_engine_fails_instead_of_using_mmap(self):
        with patch("core.server_runner.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
            with self.assertRaises(RuntimeError):
                build_llama_command("engine", "test.gguf")

    def test_find_llama_server_resolves_workspace_exe(self):
        exe_path = find_llama_server()
        self.assertIsNotNone(exe_path)
        expected = (WORKSPACE_DIR / "llama-server.exe").resolve()
        self.assertEqual(Path(exe_path).resolve(), expected)
        self.assertTrue(expected.is_file())

    def test_llama_server_cuda13_5_version_and_post_copy_parity(self):
        exe_path = find_llama_server()
        self.assertIsNotNone(exe_path)

        proc = subprocess.run(
            [exe_path, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        version_out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, version_out)
        self.assertIn("build 12633", version_out)

        for stale_name in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
            self.assertFalse((WORKSPACE_DIR / stale_name).exists(), f"Stale CUDA 12 DLL still present: {stale_name}")
        self.assertEqual(list(WORKSPACE_DIR.glob("*_12.dll")), [])

        for cuda13_dll in ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"):
            self.assertTrue((WORKSPACE_DIR / cuda13_dll).is_file(), f"Missing CUDA 13.5 DLL: {cuda13_dll}")

        cuda13_src_dir = Path(r"C:\Users\pan\Desktop\Cuda13.5")
        if cuda13_src_dir.is_dir():
            non_zip_src = [p for p in cuda13_src_dir.iterdir() if p.is_file() and p.suffix.lower() != ".zip"]
            self.assertEqual(len(non_zip_src), 56)
            for src in non_zip_src:
                dst = WORKSPACE_DIR / src.name
                self.assertTrue(dst.is_file(), f"Missing copied file from Cuda13.5: {src.name}")
                self.assertEqual(dst.stat().st_size, src.stat().st_size, f"Size mismatch for {src.name}")

    def test_build_llama_command_parses_cleanly_with_version(self):
        exe_path = find_llama_server()
        self.assertIsNotNone(exe_path)

        cmd = build_llama_command(
            exe_path,
            "dummy.gguf",
            port=8080,
            ctx_size=32768,
            n_gpu_layers=99,
            main_gpu=0,
            parallel_slots=1,
            enable_quant_kv=True,
            tensor_split="15287,11776",
            split_mode="layer",
        )
        self.assertEqual(cmd[cmd.index("--load-mode") + 1], "none")
        self.assertEqual(cmd[cmd.index("--tensor-split") + 1], "15287,11776")
        self.assertEqual(cmd[cmd.index("--main-gpu") + 1], "0")
        self.assertIn("--mcp-servers-config", cmd)

        proc = subprocess.run(
            cmd + ["--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        version_out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, version_out)
        self.assertIn("build 12633", version_out)
