"""Controlled process-tree cleanup and real headless mock Strata lifecycle tests."""
import concurrent.futures
import json
import socket
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

import psutil

from core.process_manager import (
    get_committed_ram_bytes,
    get_process_tree_commit_bytes,
    spawn_managed_process,
    terminate_process_tree,
)
from core.strata_runner import (
    DEFAULT_STRATA_CMD,
    build_strata_serve_command,
    find_strata_cli,
    start_strata_server,
)


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ProcessCleanupTests(unittest.TestCase):
    def test_multilevel_tree_cleanup_releases_pids_files_and_committed_ram(self):
        alloc_bytes = 96 * 1024 * 1024
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            grandchild_script = tmp_path / "grandchild.py"
            child_script = tmp_path / "child.py"
            ready_marker = tmp_path / "grandchild_ready.txt"
            child_marker = tmp_path / "child_ready.txt"
            temp_runtime_a = tmp_path / "runtime_profile.json"
            temp_runtime_b = tmp_path / "ready.json"
            temp_runtime_a.write_text("{}", encoding="utf-8")
            temp_runtime_b.write_text("{}", encoding="utf-8")

            grandchild_script.write_text(
                "\n".join([
                    "import os, pathlib, time",
                    f"size = {alloc_bytes}",
                    "buf = bytearray(size)",
                    "for i in range(0, size, 4096):",
                    "    buf[i] = 1",
                    f"pathlib.Path({str(ready_marker)!r}).write_text(str(os.getpid()), encoding='utf-8')",
                    "while True:",
                    "    time.sleep(0.2)",
                ]),
                encoding="utf-8",
            )
            child_script.write_text(
                "\n".join([
                    "import os, pathlib, subprocess, sys",
                    f"pathlib.Path({str(child_marker)!r}).write_text(str(os.getpid()), encoding='utf-8')",
                    f"p = subprocess.Popen([sys.executable, {str(grandchild_script)!r}])",
                    "p.wait()",
                ]),
                encoding="utf-8",
            )

            pre_sys_commit = get_committed_ram_bytes()
            cmd = ["cmd.exe", "/c", sys.executable, str(child_script)]
            managed = spawn_managed_process(
                cmd,
                cwd=tmp_path,
                cleanup_paths=[temp_runtime_a, temp_runtime_b],
                backend="test-tree",
            )
            try:
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    if ready_marker.is_file() and child_marker.is_file():
                        break
                    if managed.poll() is not None:
                        out = managed.stdout.read() if managed.stdout else ""
                        self.fail(f"Controlled tree exited unexpectedly: {out}")
                    time.sleep(0.05)

                self.assertTrue(ready_marker.is_file(), "Grandchild process did not signal ready")
                child_pid = int(child_marker.read_text(encoding="utf-8").strip())
                grandchild_pid = int(ready_marker.read_text(encoding="utf-8").strip())

                descendants = [p.pid for p in psutil.Process(managed.pid).children(recursive=True)]
                self.assertIn(child_pid, descendants)
                self.assertIn(grandchild_pid, descendants)
                all_pids = [managed.pid] + descendants

                tree_commit = get_process_tree_commit_bytes(managed.pid)
                self.assertGreaterEqual(tree_commit, 80 * 1024 * 1024)

                active_sys_commit = get_committed_ram_bytes()
                self.assertGreaterEqual(
                    active_sys_commit - pre_sys_commit,
                    64 * 1024 * 1024,
                    "Expected system Committed RAM to reflect 96 MiB grandchild allocation",
                )
            finally:
                res = terminate_process_tree(managed, graceful_timeout_s=0.5)

            self.assertTrue(res["ok"], f"Remaining PIDs after cleanup: {res}")
            self.assertEqual(res["remaining_pids"], [])
            for p in all_pids:
                self.assertFalse(psutil.pid_exists(p), f"PID {p} survived terminate_process_tree")

            self.assertEqual(get_process_tree_commit_bytes(managed.pid), 0)
            self.assertFalse(temp_runtime_a.exists())
            self.assertFalse(temp_runtime_b.exists())

            # Allow OS brief moment to reclaim commit charge, then verify drop
            reclaim_deadline = time.monotonic() + 3.0
            post_sys_commit = get_committed_ram_bytes()
            while (active_sys_commit - post_sys_commit) < 64 * 1024 * 1024 and time.monotonic() < reclaim_deadline:
                time.sleep(0.1)
                post_sys_commit = get_committed_ram_bytes()

            self.assertGreaterEqual(
                active_sys_commit - post_sys_commit,
                64 * 1024 * 1024,
                f"Committed RAM did not drop after tree kill (pre={pre_sys_commit}, active={active_sys_commit}, post={post_sys_commit})",
            )

            # Idempotent second call must succeed cleanly
            res_again = terminate_process_tree(managed, graceful_timeout_s=0.2)
            self.assertTrue(res_again["ok"])
            self.assertEqual(res_again["remaining_pids"], [])

    def test_real_strata_mock_serve_lifecycle_and_zero_residual_tree(self):
        strata_cmd = find_strata_cli(str(DEFAULT_STRATA_CMD))
        if not strata_cmd:
            self.skipTest("strata.cmd is not installed on this host")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tok_dir = tmp_path / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)

            profile_path = tmp_path / "strata-mock-profile.json"
            ready_file = tmp_path / "strata-ready.json"
            profile_data = {
                "exe": "component:strata",
                "tokenizer": str(tok_dir),
                "arch": "strata",
                "cwd": str(Path(strata_cmd).parent.parent.parent),
                "model_name": "mock-test-model",
                "args": ["--vram-reserve-mib", "1024"],
            }
            profile_path.write_text(json.dumps(profile_data), encoding="utf-8")

            port = _free_local_port()
            cmd = build_strata_serve_command(
                strata_cmd,
                profile_path,
                host="127.0.0.1",
                port=port,
                n_slot=2,
                offline=True,
                engine="mock",
                ready_file=ready_file,
                shutdown_timeout=2.0,
                output_format="jsonl",
            )
            self.assertNotIn("strata-desktop.exe", " ".join(cmd).lower())

            managed = start_strata_server(
                cmd,
                port=port,
                model_name="mock-test-model",
                cleanup_paths=[profile_path, ready_file],
            )
            tracked_pids = [managed.pid]
            try:
                deadline = time.monotonic() + 25.0
                ready_payload = None
                while time.monotonic() < deadline:
                    if ready_file.is_file():
                        try:
                            ready_payload = json.loads(ready_file.read_text(encoding="utf-8"))
                            break
                        except json.JSONDecodeError:
                            pass
                    if managed.poll() is not None:
                        out = managed.stdout.read() if managed.stdout else ""
                        self.fail(f"strata.cmd serve --engine mock exited prematurely ({managed.returncode}):\n{out}")
                    time.sleep(0.1)

                self.assertIsNotNone(ready_payload, "Timed out waiting for Strata mock ready-file")
                self.assertEqual(int(ready_payload["bound_port"]), port)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health.get("status"), "ok")

                descendants = psutil.Process(managed.pid).children(recursive=True)
                tracked_pids.extend(p.pid for p in descendants)
                proc_names = []
                for p in [psutil.Process(managed.pid), *descendants]:
                    try:
                        proc_names.append(p.name().lower())
                    except psutil.Error:
                        pass

                self.assertTrue(
                    all("strata-desktop" not in name for name in proc_names),
                    f"Forbidden strata-desktop process detected in tree: {proc_names}",
                )
                self.assertGreater(get_process_tree_commit_bytes(managed.pid), 0)
            finally:
                stop_res = terminate_process_tree(managed, graceful_timeout_s=2.0)

            self.assertTrue(stop_res["ok"], f"Strata tree left survivors: {stop_res}")
            self.assertEqual(stop_res["remaining_pids"], [])
            for p in set(tracked_pids):
                self.assertFalse(psutil.pid_exists(p), f"Strata descendant PID {p} still alive after stop")

            self.assertEqual(get_process_tree_commit_bytes(managed.pid), 0)
            self.assertFalse(profile_path.exists())
            self.assertFalse(ready_file.exists())

    def test_spawn_nonexistent_executable_and_concurrent_terminate_idempotency(self):
        with self.assertRaises(OSError):
            spawn_managed_process(["nonexistent_binary_xyz_98765.exe"])

        managed = spawn_managed_process(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            backend="concurrent-cleanup-test",
        )
        pid = managed.pid
        try:
            self.assertTrue(psutil.pid_exists(pid))
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futures = [
                    pool.submit(terminate_process_tree, managed, graceful_timeout_s=0.1)
                    for _ in range(4)
                ]
                results = [f.result(timeout=10) for f in futures]

            for res in results:
                self.assertTrue(res["ok"], f"Concurrent cleanup reported failure: {res}")
                self.assertEqual(res["remaining_pids"], [])
            self.assertIsNone(managed.job_handle)
            self.assertFalse(psutil.pid_exists(pid))
        finally:
            terminate_process_tree(managed, graceful_timeout_s=0.1)


if __name__ == "__main__":
    unittest.main()
