"""Zero-console launcher for AI Director Studio 2.0 with UAC CPU-temp prompt."""

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

STUDIO_DIR = Path(__file__).resolve().parent
RELEASE_EXE = STUDIO_DIR / "src-tauri" / "target" / "release" / "ai-director-studio.exe"


def is_admin() -> bool:
    if sys.platform != "win32":
        return True
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return True


def _pythonw_exe() -> str:
    py = Path(sys.executable)
    pyw = py.with_name("pythonw.exe")
    return str(pyw) if pyw.exists() else (shutil.which("pythonw") or sys.executable)


def prompt_uac_if_needed() -> None:
    if sys.platform != "win32" or "--no-uac-prompt" in sys.argv or is_admin():
        return
    MB_YESNO = 0x00000004
    MB_ICONQUESTION = 0x00000020
    IDYES = 6
    msg = (
        "偵測到目前未以系統管理員身分啟動。\n"
        "CPU Package 溫度感測器 (LibreHardwareMonitor) 需要管理員權限才能讀取。\n\n"
        "是否以系統管理員身分重新啟動？（選「否」將以一般模式開啟）"
    )
    reply = ctypes.windll.user32.MessageBoxW(None, msg, "CPU 溫度感測器權限確認", MB_YESNO | MB_ICONQUESTION)
    if reply == IDYES:
        params = subprocess.list2cmdline([str(Path(__file__).resolve()), *sys.argv[1:]])
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", _pythonw_exe(), params, str(STUDIO_DIR), 0)
        if rc > 32:
            sys.exit(0)


def main() -> int:
    prompt_uac_if_needed()

    if not RELEASE_EXE.exists():
        ctypes.windll.user32.MessageBoxW(
            None,
            f"找不到執行檔：\n{RELEASE_EXE}\n\n請先在 studio_tauri 執行 npm run tauri build -- --no-bundle",
            "AI Director Studio 2.0",
            0x10,
        )
        return 1

    CREATE_NO_WINDOW = 0x08000000
    subprocess.Popen([str(RELEASE_EXE)], cwd=str(STUDIO_DIR), creationflags=CREATE_NO_WINDOW)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
