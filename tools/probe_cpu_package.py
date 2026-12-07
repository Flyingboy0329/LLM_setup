"""Standalone real-hardware probe; never starts a model or monitor process."""
import argparse
import ctypes
import json
import math
from pathlib import Path
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone

LOG_PATH = None


def emit(event, **fields):
    line = json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event,
                          **fields), ensure_ascii=True)
    print(line, flush=True)
    if LOG_PATH is not None:
        with LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.cpu_temperature import DllCpuPackage as _DllCpuPackage, package_value, sensor_directory


class DllCpuPackage(_DllCpuPackage):
    def inventory(self):
        return [dict(name=str(h.Name), identifier=str(h.Identifier),
                     type=str(h.HardwareType), sensors=[dict(
                         name=str(s.Name), identifier=str(s.Identifier),
                         type=str(s.SensorType), value=str(s.Value)) for s in h.Sensors
                         if str(s.Name) == "CPU Package"])
                for h in self.computer.Hardware]



class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def http_package():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open("http://127.0.0.1:8085/data.json", timeout=0.6) as response:
        data = json.loads(response.read(2 * 1024 * 1024))
    values = []
    def walk(node, cpu=False):
        if "HardwareId" in node:
            cpu = (node.get("HardwareId") == "/intelcpu/0"
                   and node.get("Text") == "13th Gen Intel Core i5-13600K")
        if (cpu and node.get("SensorId") == "/intelcpu/0/temperature/16"
                and node.get("Text") == "CPU Package" and node.get("Type") == "Temperature"):
            match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*\N{DEGREE SIGN}C\s*", node.get("Value", ""))
            if match:
                values.append(package_value(match.group(1)))
        for child in node.get("Children", []):
            walk(child, cpu)
    if data.get("Text") == "Sensor":
        walk(data)
    return values[0] if len(values) == 1 else None


def monitor_processes():
    import psutil
    return [p.info for p in psutil.process_iter(["pid", "name"])
            if (p.info["name"] or "").lower() == "librehardwaremonitor.exe"]


def main():
    global LOG_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll-dir", default=str(sensor_directory()))
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.interval < 0.2:
        parser.error("samples >= 1 and interval >= 0.2 required")
    LOG_PATH = args.output
    if LOG_PATH is not None:
        LOG_PATH.write_text("", encoding="utf-8")
    emit("environment", python=sys.version, admin=bool(ctypes.windll.shell32.IsUserAnAdmin()),
         dll_dir=args.dll_dir, monitors=monitor_processes())
    reader = DllCpuPackage(args.dll_dir)
    success = True
    try:
        started = time.monotonic()
        reader.open()
        emit("opened", elapsed=time.monotonic()-started)
        from System import Environment
        from LibreHardwareMonitor.PawnIo import PawnIo
        emit("runtime", dotnet=str(Environment.Version), pawnio_installed=bool(PawnIo.IsInstalled),
             pawnio_version=str(PawnIo.Version))
        for index in range(args.samples):
            try:
                started = time.monotonic()
                value = reader.read()
                elapsed = time.monotonic()-started
                try:
                    http = http_package()
                    http_error = None
                except Exception as exc:
                    http, http_error = None, str(exc)
                emit("sample", index=index, dll=value, http=http, http_error=http_error,
                     delta=None if value is None or http is None else value-http,
                     dll_read_seconds=elapsed, monitors=monitor_processes())
                success = success and value is not None
                if index == 0:
                    emit("inventory", hardware=reader.inventory())
            except Exception as exc:
                success = False
                emit("read_error", error=repr(exc))
            if index+1 < args.samples:
                time.sleep(args.interval)
    except Exception as exc:
        success = False
        emit("open_error", error=repr(exc))
    finally:
        try:
            reader.close()
            emit("closed", released=reader.computer is None)
        except Exception as exc:
            success = False
            emit("close_error", error=repr(exc))
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
