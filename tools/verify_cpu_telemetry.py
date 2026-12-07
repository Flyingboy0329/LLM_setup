"""Real production telemetry smoke test, without model/window initialization."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
import gui.app_window as monitor
from tools.probe_cpu_package import monitor_processes, emit
import tools.probe_cpu_package as output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cpu_dll_integrated_telemetry.jsonl"))
    args = parser.parse_args()
    output.LOG_PATH = args.output
    args.output.write_text("", encoding="utf-8")
    main_thread = threading.get_ident()
    providers = []
    reads = []
    production_provider = monitor.CpuPackageSensor
    class ObservedProvider(production_provider):
        def __init__(self):
            super().__init__()
            providers.append(self)
        def read(self):
            reads.append(threading.get_ident())
            return super().read()
    monitor.CpuPackageSensor = ObservedProvider
    app = QApplication([])
    widget = monitor.ThermoMeter(device_type="cpu")
    telemetry = monitor.TelemetryThread()
    samples = []
    last_logged = [0.0]
    def receive(*values):
        widget.set_temp(values[1])
        samples.append(values)
        if time.monotonic()-last_logged[0] >= 1:
            last_logged[0] = time.monotonic()
            emit("sample", cpu_widget=widget.temp_val,
                 source=monitor.read_cpu_package_temperature.status,
                 gpu0=values[4:7], gpu1=values[7:10], ram=values[2:4],
                 monitors=monitor_processes())
    telemetry.telemetry_signal.connect(receive)
    emit("environment", admin=bool(ctypes.windll.shell32.IsUserAnAdmin()), monitors=monitor_processes())
    telemetry.start()
    QTimer.singleShot(14000, app.quit)
    try:
        app.exec()
    finally:
        telemetry.stop()
    success = bool(samples and reads and all(s[1] is not None for s in samples)
                   and all(t != main_thread for t in reads)
                   and all(p.reader.computer is None for p in providers)
                   and not monitor_processes())
    emit("closed", success=success, emitted=len(samples), cpu_polls=len(reads),
         background_only=all(t != main_thread for t in reads),
         released=all(p.reader.computer is None for p in providers),
         telemetry_running=telemetry.isRunning(), monitors=monitor_processes())
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
