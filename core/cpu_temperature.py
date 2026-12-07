"""In-process, CPU-only LibreHardwareMonitor provider (Windows/netfx)."""
import ctypes
import math
from pathlib import Path
import sys
import time


def package_value(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and 0 < value <= 150 else None
    except (ValueError, TypeError, OverflowError):
        return None


def sensor_directory():
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return root / "hardware_monitor"


class DllCpuPackage:
    """Single-worker ownership: open, update and close on the same thread."""
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else sensor_directory()
        self.computer = None

    def open(self):
        if self.computer is not None:
            return
        from pythonnet import load
        load("netfx")
        import clr
        directory = str(self.directory.resolve())
        if directory not in sys.path:
            sys.path.insert(0, directory)
        clr.AddReference(str(self.directory.resolve() / "LibreHardwareMonitorLib.dll"))
        from LibreHardwareMonitor.Hardware import Computer
        self.computer = Computer()
        self.computer.IsCpuEnabled = True
        try:
            self.computer.Open()
        except BaseException:
            self.close()
            raise

    def read(self):
        if self.computer is None:
            raise RuntimeError("CPU Computer is closed")
        values = []
        for hardware in self.computer.Hardware:
            if (str(hardware.HardwareType) != "Cpu"
                    or str(hardware.Identifier) != "/intelcpu/0"
                    or str(hardware.Name) != "13th Gen Intel Core i5-13600K"):
                continue
            hardware.Update()
            for sensor in hardware.Sensors:
                if (str(sensor.SensorType) == "Temperature"
                        and str(sensor.Name) == "CPU Package"
                        and str(sensor.Identifier) == "/intelcpu/0/temperature/16"):
                    value = package_value(sensor.Value)
                    if value is not None:
                        values.append(value)
        return values[0] if len(values) == 1 else None

    def close(self):
        computer, self.computer = self.computer, None
        if computer is not None:
            computer.Close()


class CpuPackageSensor:
    """Lazy DLL initialization; failures are unavailable and retry after 30s."""
    def __init__(self, directory=None):
        self.reader = DllCpuPackage(directory)
        self.retry_at = 0.0
        self.status = "DLL: not initialized"

    def read(self):
        if time.monotonic() < self.retry_at:
            return None
        try:
            if not ctypes.windll.shell32.IsUserAnAdmin():
                raise PermissionError("PawnIO CPU access requires Administrator on this installation")
            self.reader.open()
            value = self.reader.read()
            if value is None:
                raise RuntimeError("CPU Package sensor unavailable")
            self.status = "DLL: LibreHardwareMonitorLib /intelcpu/0/temperature/16"
            return value
        except Exception as exc:
            self.status = f"DLL: {type(exc).__name__}: {exc}"
            self.retry_at = time.monotonic() + 30.0
            self.close()
            return None

    def close(self):
        try:
            self.reader.close()
        except Exception as exc:
            self.status += f"; close: {type(exc).__name__}: {exc}"
