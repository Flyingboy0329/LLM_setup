from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)

    CREATE_SUSPENDED = 0x00000004
    CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    BELOW_NORMAL_PRIORITY_CLASS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JobObjectExtendedLimitInformation = 9
    _TH32CS_SNAPPROCESS = 0x00000002
    _TH32CS_SNAPTHREAD = 0x00000004
    _THREAD_SUSPEND_RESUME = 0x0002
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_VM_READ = 0x0010
    _PROCESS_QUERY_INFORMATION = 0x0400
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _SYNCHRONIZE = 0x00100000
    _STILL_ACTIVE = 259
    _INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _ThreadEntry32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    class _ProcessEntry32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class _PerformanceInformation(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("CommitTotal", ctypes.c_size_t),
            ("CommitLimit", ctypes.c_size_t),
            ("CommitPeak", ctypes.c_size_t),
            ("PhysicalTotal", ctypes.c_size_t),
            ("PhysicalAvailable", ctypes.c_size_t),
            ("SystemCache", ctypes.c_size_t),
            ("KernelTotal", ctypes.c_size_t),
            ("KernelPaged", ctypes.c_size_t),
            ("KernelNonpaged", ctypes.c_size_t),
            ("PageSize", ctypes.c_size_t),
            ("HandleCount", wintypes.DWORD),
            ("ProcessCount", wintypes.DWORD),
            ("ThreadCount", wintypes.DWORD),
        ]

    class _ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _k32.SetInformationJobObject.restype = wintypes.BOOL
    _k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.TerminateJobObject.restype = wintypes.BOOL
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.CloseHandle.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)

    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _k32.Thread32First.restype = wintypes.BOOL
    _k32.Thread32First.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ThreadEntry32))
    _k32.Thread32Next.restype = wintypes.BOOL
    _k32.Thread32Next.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ThreadEntry32))
    _k32.Process32FirstW.restype = wintypes.BOOL
    _k32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W))
    _k32.Process32NextW.restype = wintypes.BOOL
    _k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W))

    _k32.OpenThread.restype = wintypes.HANDLE
    _k32.OpenThread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.ResumeThread.restype = wintypes.DWORD
    _k32.ResumeThread.argtypes = (wintypes.HANDLE,)

    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.TerminateProcess.restype = wintypes.BOOL
    _k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.GetExitCodeProcess.restype = wintypes.BOOL
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))

    _psapi.GetPerformanceInfo.restype = wintypes.BOOL
    _psapi.GetPerformanceInfo.argtypes = (ctypes.POINTER(_PerformanceInformation), wintypes.DWORD)
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    _psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCountersEx), wintypes.DWORD)


@dataclass
class ManagedProcess:
    popen: subprocess.Popen
    pid: int
    job_handle: Optional[int] = None
    backend: str = ""
    port: int = 0
    model_name: str = ""
    cleanup_paths: List[Path] = field(default_factory=list)
    create_time: Optional[float] = None
    no_window: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    @property
    def stdout(self):
        return self.popen.stdout

    @property
    def stderr(self):
        return self.popen.stderr

    @property
    def returncode(self) -> Optional[int]:
        return self.popen.returncode

    def poll(self) -> Optional[int]:
        return self.popen.poll()

    def wait(self, timeout: Optional[float] = None) -> int:
        return self.popen.wait(timeout=timeout)

    def close_job_handle(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            jh = getattr(self, "job_handle", None)
            if not jh:
                return
            self.job_handle = None
            if sys.platform == "win32":
                try:
                    _k32.CloseHandle(wintypes.HANDLE(jh))
                except Exception:
                    pass

    def __del__(self) -> None:
        try:
            self.close_job_handle()
        except Exception:
            pass


def _create_kill_on_close_job() -> Optional[int]:
    if sys.platform != "win32":
        return None
    job = _k32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _ExtendedLimits()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _k32.SetInformationJobObject(
        job,
        _JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    ):
        _k32.CloseHandle(job)
        return None
    return int(job)


def _resume_process_threads(pid: int) -> int:
    if sys.platform != "win32" or pid <= 0:
        return 0
    snap = _k32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if not snap or snap == _INVALID_HANDLE_VALUE:
        return 0
    resumed = 0
    try:
        entry = _ThreadEntry32()
        entry.dwSize = ctypes.sizeof(_ThreadEntry32)
        ok = _k32.Thread32First(snap, ctypes.byref(entry))
        while ok:
            if int(entry.th32OwnerProcessID) == pid:
                th = _k32.OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if th:
                    try:
                        if _k32.ResumeThread(th) != 0xFFFFFFFF:
                            resumed += 1
                    finally:
                        _k32.CloseHandle(th)
            ok = _k32.Thread32Next(snap, ctypes.byref(entry))
    finally:
        _k32.CloseHandle(snap)
    return resumed


def _close_pipes(popen: Optional[subprocess.Popen]) -> None:
    if popen is None:
        return
    for stream in (getattr(popen, "stdin", None), getattr(popen, "stdout", None), getattr(popen, "stderr", None)):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def spawn_managed_process(
    cmd: Sequence[str | os.PathLike[str]],
    *,
    cwd: Optional[str | Path] = None,
    env: Optional[Dict[str, str]] = None,
    below_normal_priority: bool = True,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.STDOUT,
    text: bool = True,
    encoding: str = "utf-8",
    errors: str = "replace",
    bufsize: Optional[int] = None,
    cleanup_paths: Optional[Iterable[str | Path]] = None,
    backend: str = "",
    port: int = 0,
    model_name: str = "",
) -> ManagedProcess:
    cmd_list = [str(part) for part in cmd]
    cleanup_list = [Path(p) for p in (cleanup_paths or ())]
    cwd_str = str(cwd) if cwd is not None else None
    effective_bufsize = (1 if text else -1) if bufsize is None else bufsize

    popen_kwargs: Dict[str, Any] = {
        "cwd": cwd_str,
        "env": env,
        "stdout": stdout,
        "stderr": stderr,
        "text": text,
        "bufsize": effective_bufsize,
    }
    if text:
        popen_kwargs["encoding"] = encoding
        popen_kwargs["errors"] = errors

    if sys.platform == "win32":
        creationflags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED
        if below_normal_priority:
            creationflags |= BELOW_NORMAL_PRIORITY_CLASS
        popen_kwargs["creationflags"] = creationflags

        job_handle = _create_kill_on_close_job()
        if not job_handle:
            err = ctypes.get_last_error()
            raise OSError(err, f"CreateJobObjectW failed (winerror={err})")

        popen: Optional[subprocess.Popen] = None
        try:
            popen = subprocess.Popen(cmd_list, **popen_kwargs)
            proc_handle = int(getattr(popen, "_handle", 0))
            if not proc_handle:
                raise OSError("Spawned process handle is unavailable for Job Object assignment")
            if not _k32.AssignProcessToJobObject(wintypes.HANDLE(job_handle), wintypes.HANDLE(proc_handle)):
                err = ctypes.get_last_error()
                raise OSError(err, f"AssignProcessToJobObject failed (winerror={err})")
            resumed = _resume_process_threads(int(popen.pid))
            if resumed <= 0:
                raise OSError(f"Failed to resume suspended process threads for PID {popen.pid}")
        except BaseException:
            if popen is not None:
                try:
                    popen.kill()
                except Exception:
                    pass
                try:
                    popen.wait(timeout=3)
                except Exception:
                    pass
                _close_pipes(popen)
            try:
                _k32.CloseHandle(wintypes.HANDLE(job_handle))
            except Exception:
                pass
            raise

        return ManagedProcess(
            popen=popen,
            pid=int(popen.pid),
            job_handle=job_handle,
            backend=backend,
            port=int(port),
            model_name=model_name,
            cleanup_paths=cleanup_list,
            create_time=_get_pid_create_time(int(popen.pid)),
            no_window=True,
        )

    popen_kwargs["start_new_session"] = True
    popen = subprocess.Popen(cmd_list, **popen_kwargs)
    return ManagedProcess(
        popen=popen,
        pid=int(popen.pid),
        job_handle=None,
        backend=backend,
        port=int(port),
        model_name=model_name,
        cleanup_paths=cleanup_list,
        create_time=_get_pid_create_time(int(popen.pid)),
        no_window=False,
    )


def _snapshot_win32_parent_map() -> Dict[int, List[int]]:
    children_map: Dict[int, List[int]] = {}
    if sys.platform != "win32":
        return children_map
    snap = _k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snap or snap == _INVALID_HANDLE_VALUE:
        return children_map
    try:
        entry = _ProcessEntry32W()
        entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
        ok = _k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            pid = int(entry.th32ProcessID)
            ppid = int(entry.th32ParentProcessID)
            if pid > 0 and pid != ppid:
                children_map.setdefault(ppid, []).append(pid)
            ok = _k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _k32.CloseHandle(snap)
    return children_map


def _collect_tree_pids(root_pid: int) -> List[int]:
    """Return descendant PIDs of root_pid in bottom-up order (deepest children first)."""
    if root_pid <= 0:
        return []
    ordered: List[int] = []
    seen: Set[int] = {root_pid}

    if psutil is not None:
        try:
            proc = psutil.Process(root_pid)
            for child in proc.children(recursive=True):
                if child.pid not in seen:
                    seen.add(child.pid)
                    ordered.append(child.pid)
            ordered.reverse()
            return ordered
        except Exception:
            pass

    if sys.platform == "win32":
        cmap = _snapshot_win32_parent_map()
        queue = [root_pid]
        bfs: List[int] = []
        while queue:
            cur = queue.pop(0)
            for child_pid in cmap.get(cur, ()):
                if child_pid not in seen:
                    seen.add(child_pid)
                    bfs.append(child_pid)
                    queue.append(child_pid)
        bfs.reverse()
        return bfs

    return ordered


def _get_pid_create_time(pid: int) -> Optional[float]:
    if pid <= 0 or psutil is None:
        return None
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return None
        return float(proc.create_time())
    except Exception:
        return None


def _is_same_process(pid: int, expected_create_time: Optional[float]) -> bool:
    if pid <= 0:
        return False
    if expected_create_time is not None and psutil is not None:
        cur_ct = _get_pid_create_time(pid)
        if cur_ct is None:
            return False
        return abs(cur_ct - expected_create_time) <= 1.0
    return _is_pid_alive(pid)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            if not proc.is_running():
                return False
            return proc.status() != psutil.STATUS_ZOMBIE
        except Exception:
            return False

    if sys.platform == "win32":
        handle = _k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if _k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return int(code.value) == _STILL_ACTIVE
            return False
        finally:
            _k32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _kill_pid(pid: int) -> None:
    if pid <= 0:
        return
    if psutil is not None:
        try:
            psutil.Process(pid).kill()
        except Exception:
            pass
    if sys.platform == "win32":
        handle = _k32.OpenProcess(_PROCESS_TERMINATE, False, pid)
        if handle:
            try:
                _k32.TerminateProcess(handle, 1)
            finally:
                _k32.CloseHandle(handle)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _taskkill_tree(pid: int) -> None:
    if sys.platform != "win32" or pid <= 0:
        return
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            timeout=5,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception:
        pass


def _terminate_and_close_job(managed: Optional[ManagedProcess]) -> None:
    if managed is None:
        return
    with managed._lock:
        job_handle = managed.job_handle
        if not job_handle:
            return
        managed.job_handle = None
        if sys.platform == "win32":
            try:
                _k32.TerminateJobObject(wintypes.HANDLE(job_handle), 1)
            except Exception:
                pass
            try:
                _k32.CloseHandle(wintypes.HANDLE(job_handle))
            except Exception:
                pass


def terminate_process_tree(
    managed: Optional[ManagedProcess],
    *,
    pid: Optional[int] = None,
    graceful_timeout_s: float = 4.0,
) -> Dict[str, Any]:
    """Terminate an entire managed process tree, clean pipes & temp files, and verify 0 survivors."""
    popen = managed.popen if managed is not None else None
    root_pid = int(managed.pid) if managed is not None else (int(pid) if pid else 0)
    cleanup_paths = list(managed.cleanup_paths) if managed is not None else []

    if root_pid <= 0:
        _terminate_and_close_job(managed)
        _close_pipes(popen)
        for p in cleanup_paths:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass
        return {"ok": True, "terminated_pids": [], "remaining_pids": []}

    # 1. Snapshot descendant PIDs and create_time before signaling (prevents PID reuse mis-kills)
    pid_create_times: Dict[int, Optional[float]] = {}
    if managed is not None and managed.create_time is not None:
        pid_create_times[root_pid] = managed.create_time
    else:
        pid_create_times[root_pid] = _get_pid_create_time(root_pid)

    root_still_same = _is_same_process(root_pid, pid_create_times.get(root_pid))
    initial_descendants = _collect_tree_pids(root_pid) if root_still_same else []
    for p in initial_descendants:
        if p not in pid_create_times:
            pid_create_times[p] = _get_pid_create_time(p)
    tracked_pids: Set[int] = set(initial_descendants) | {root_pid}

    # 2. Graceful phase (skip dead CTRL_BREAK_EVENT wait for CREATE_NO_WINDOW processes)
    if graceful_timeout_s > 0 and (root_still_same or (popen is not None and popen.poll() is None)):
        signal_sent = False
        if sys.platform == "win32":
            if managed is not None and managed.no_window:
                if popen is not None and popen.poll() is None:
                    try:
                        popen.terminate()
                    except Exception:
                        pass
                signal_sent = False
            else:
                try:
                    os.kill(root_pid, signal.CTRL_BREAK_EVENT)
                    signal_sent = True
                except (OSError, ValueError, SystemError):
                    signal_sent = False
                    if popen is not None and popen.poll() is None:
                        try:
                            popen.terminate()
                        except Exception:
                            pass
        else:
            try:
                os.killpg(root_pid, signal.SIGTERM)
                signal_sent = True
            except OSError:
                if popen is not None and popen.poll() is None:
                    try:
                        popen.terminate()
                        signal_sent = True
                    except Exception:
                        pass

        wait_budget = float(graceful_timeout_s) if signal_sent else min(float(graceful_timeout_s), 0.15)
        deadline = time.monotonic() + wait_budget
        while time.monotonic() < deadline:
            if popen is not None:
                if popen.poll() is not None:
                    break
            elif not _is_same_process(root_pid, pid_create_times.get(root_pid)):
                break
            time.sleep(0.05)

    # 3. Hard tree kill phase (ALWAYS runs, even if root cmd.exe already exited)
    current_descendants = (
        _collect_tree_pids(root_pid)
        if _is_same_process(root_pid, pid_create_times.get(root_pid))
        else []
    )
    for p in current_descendants:
        if p not in pid_create_times:
            pid_create_times[p] = _get_pid_create_time(p)
    tracked_pids.update(current_descendants)

    _terminate_and_close_job(managed)

    # Kill descendants bottom-up, then root (verifying create_time to prevent PID reuse mis-kills)
    for child_pid in current_descendants:
        if _is_same_process(child_pid, pid_create_times.get(child_pid)):
            _kill_pid(child_pid)
    for child_pid in initial_descendants:
        if _is_same_process(child_pid, pid_create_times.get(child_pid)):
            _kill_pid(child_pid)
    if _is_same_process(root_pid, pid_create_times.get(root_pid)):
        _kill_pid(root_pid)

    # Final Windows taskkill safety net for root & any surviving child PIDs
    if sys.platform == "win32":
        if _is_same_process(root_pid, pid_create_times.get(root_pid)):
            _taskkill_tree(root_pid)
        for p in list(tracked_pids):
            if p != root_pid and _is_same_process(p, pid_create_times.get(p)):
                _taskkill_tree(p)

    # 4. Wait for Popen & close pipes
    if popen is not None:
        try:
            popen.wait(timeout=3)
        except Exception:
            pass
        _close_pipes(popen)

    # 5. Clean up temporary runtime files
    for p in cleanup_paths:
        try:
            Path(p).unlink(missing_ok=True)
        except OSError:
            pass

    # 6. Verify zero survivors (briefly allow OS handle teardown; re-check create_time before any re-kill)
    verify_deadline = time.monotonic() + 0.6
    remaining = [p for p in tracked_pids if _is_same_process(p, pid_create_times.get(p))]
    while remaining and time.monotonic() < verify_deadline:
        for p in remaining:
            if _is_same_process(p, pid_create_times.get(p)):
                _kill_pid(p)
        time.sleep(0.05)
        remaining = [p for p in tracked_pids if _is_same_process(p, pid_create_times.get(p))]

    remaining_sorted = sorted(remaining)
    terminated_sorted = sorted(tracked_pids - set(remaining))
    return {
        "ok": len(remaining_sorted) == 0,
        "terminated_pids": terminated_sorted,
        "remaining_pids": remaining_sorted,
    }


def get_committed_ram_bytes() -> int:
    """Return system-wide Windows Committed RAM (CommitTotal * PageSize) in bytes."""
    if sys.platform == "win32":
        info = _PerformanceInformation()
        info.cb = ctypes.sizeof(_PerformanceInformation)
        if _psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
            return int(info.CommitTotal) * int(info.PageSize)
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().used)
        except Exception:
            return 0
    return 0


def _get_single_process_commit_bytes(pid: int) -> int:
    if pid <= 0:
        return 0
    if sys.platform == "win32":
        for access in (_PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_VM_READ, _PROCESS_QUERY_LIMITED_INFORMATION):
            handle = _k32.OpenProcess(access, False, pid)
            if handle:
                try:
                    counters = _ProcessMemoryCountersEx()
                    counters.cb = ctypes.sizeof(_ProcessMemoryCountersEx)
                    if _psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                        return int(counters.PrivateUsage)
                finally:
                    _k32.CloseHandle(handle)
    if psutil is not None:
        try:
            mi = psutil.Process(pid).memory_info()
            return int(getattr(mi, "private", getattr(mi, "vms", 0)))
        except Exception:
            return 0
    return 0


def get_process_tree_commit_bytes(pid: int) -> int:
    """Return total PrivateUsage (committed bytes) across pid and all live descendants."""
    if pid <= 0 or not _is_pid_alive(pid):
        return 0
    pids = [pid] + [p for p in _collect_tree_pids(pid) if _is_pid_alive(p)]
    total = 0
    for p in dict.fromkeys(pids):
        total += _get_single_process_commit_bytes(p)
    return total
