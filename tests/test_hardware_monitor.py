"""Isolate monitoring definitions to avoid starting application integrations."""
import ast
import math
import os
import sys
import re
import json
import urllib.request
import time
from pathlib import Path
import types
import unittest
from unittest.mock import patch, Mock
from core.cpu_temperature import CpuPackageSensor

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication, QWidget
from PyQt6.QtGui import QColor
from PyQt6.QtGui import QPainter, QPen, QFont
from PyQt6.QtCore import QRectF, Qt, QThread, pyqtSignal

source = Path(__file__).resolve().parents[1] / "gui" / "app_window.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
names = {"valid_temperature", "temperature_color", "ram_status_color",
         "read_cpu_package_temperature", "read_gpu_temperature", "ThermoMeter",
         "get_gpu_telemetry_fallback", "STATUS_COLORS", "TEMPERATURE_LIMITS",
         "CPU_PACKAGE_HTTP_URL", "CPU_PACKAGE_POLL_SECONDS", "LocalSensorNoRedirect",
         "parse_lhm_cpu_package", "read_lhm_cpu_package_http", "TelemetryThread"}
nodes = [node for node in tree.body if getattr(node, "name", None) in names
         or isinstance(node, ast.Assign) and any(
             isinstance(target, ast.Name) and target.id in names for target in node.targets)]
monitor = types.ModuleType("monitor")
monitor.__dict__.update(math=math, QWidget=QWidget, QColor=QColor,
                        sys=sys, re=re, json=json, urllib=urllib,
                        time=time, QThread=QThread, pyqtSignal=pyqtSignal,
                        CpuPackageSensor=CpuPackageSensor,
                        QPainter=QPainter, QPen=QPen, QFont=QFont, QRectF=QRectF, Qt=Qt,
                        psutil=types.SimpleNamespace(), pynvml=types.SimpleNamespace())
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), monitor.__dict__)


class HardwareMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_all_temperature_boundaries(self):
        cases = {
            "cpu": [(75, 0), (76, 1), (85, 1), (86, 2), (94, 2), (95, 3)],
            "gpu0": [(60, 0), (61, 1), (75, 1), (76, 2), (82, 2), (83, 3)],
            "gpu1": [(65, 0), (66, 1), (78, 1), (79, 2), (84, 2), (85, 3)],
        }
        for device, values in cases.items():
            widget = monitor.ThermoMeter(device_type=device)
            for temperature, index in values:
                with self.subTest(device=device, temperature=temperature):
                    widget.set_temp(temperature)
                    self.assertEqual(widget.get_color(widget.temp_val).name(),
                                     monitor.STATUS_COLORS[index].lower())

    def test_ram_boundaries(self):
        for percent, index in [(0, 0), (69.9, 0), (70, 1), (84.9, 1),
                               (85, 2), (94.9, 2), (95, 3), (100, 3)]:
            with self.subTest(percent=percent):
                self.assertEqual(monitor.ram_status_color(percent), monitor.STATUS_COLORS[index])

    def test_invalid_readings_clear_old_temperature(self):
        widget = monitor.ThermoMeter(device_type="gpu0")
        self.assertIsNone(widget.temp_val)
        for invalid in (None, 0, -1, float("nan"), float("inf"), "N/A", 151):
            widget.set_temp(80)
            widget.set_temp(invalid)
            self.assertIsNone(widget.temp_val)
            self.assertEqual(widget.get_color(widget.temp_val).name(), "#8c9bae")

    def test_real_cpu_package_only(self):
        entry = lambda label, value: types.SimpleNamespace(label=label, current=value)
        with patch.object(monitor, "sys", types.SimpleNamespace(platform="linux")), \
             patch.object(monitor.psutil, "sensors_temperatures", create=True,
                          return_value={"coretemp": [entry("Package id 0", 66), entry("Core 0", 90)]}):
            self.assertEqual(monitor.read_cpu_package_temperature(), 66)

    def test_missing_or_failed_cpu_sensor(self):
        with patch.object(monitor, "sys", types.SimpleNamespace(platform="linux")):
            for result in ({}, {"cpu": [types.SimpleNamespace(label="Package", current=0)]}):
                with patch.object(monitor.psutil, "sensors_temperatures", create=True, return_value=result):
                    self.assertIsNone(monitor.read_cpu_package_temperature())
            with patch.object(monitor.psutil, "sensors_temperatures", create=True, side_effect=RuntimeError):
                self.assertIsNone(monitor.read_cpu_package_temperature())

    def test_http_failure_clears_and_recovers(self):
        with patch.object(monitor, "sys", types.SimpleNamespace(platform="win32")), \
             patch.object(monitor, "read_lhm_cpu_package_http", side_effect=[65, TimeoutError(), None, 66]):
            self.assertEqual(monitor.read_cpu_package_temperature(), 65)
            self.assertIsNone(monitor.read_cpu_package_temperature())
            self.assertIsNone(monitor.read_cpu_package_temperature())
            self.assertEqual(monitor.read_cpu_package_temperature(), 66)

    def test_dll_priority_and_http_fallback(self):
        provider = Mock(status="DLL package")
        provider.read.side_effect = [65, None, None]
        with patch.object(monitor, "sys", types.SimpleNamespace(platform="win32")), \
             patch.object(monitor, "read_lhm_cpu_package_http", side_effect=[66, TimeoutError()]) as http:
            self.assertEqual(monitor.read_cpu_package_temperature(provider), 65)
            http.assert_not_called()
            self.assertEqual(monitor.read_cpu_package_temperature(provider), 66)
            self.assertIsNone(monitor.read_cpu_package_temperature(provider))

    def test_http_sensor_identity_and_units(self):
        def data(**changes):
            sensor = dict(Text="CPU Package", Type="Temperature",
                          SensorId="/intelcpu/0/temperature/16", Value="45.0 \N{DEGREE SIGN}C")
            sensor.update(changes)
            return dict(Text="Sensor", Children=[dict(
                Text="13th Gen Intel Core i5-13600K", HardwareId="/intelcpu/0",
                ImageURL="images_icon/cpu.png", Children=[sensor])])
        self.assertEqual(monitor.parse_lhm_cpu_package(data()), 45)
        for changes in (dict(Text="CPU Core Max"), dict(Type="Power"),
                        dict(SensorId="/intelcpu/0/power/0"), dict(Value="45.0 W"),
                        dict(Value="45%"), dict(Value="0.0 \N{DEGREE SIGN}C"),
                        dict(Value="NaN \N{DEGREE SIGN}C"), dict(Value=None)):
            with self.subTest(changes=changes):
                self.assertIsNone(monitor.parse_lhm_cpu_package(data(**changes)))
        wrong_cpu = data()
        wrong_cpu["Children"][0]["HardwareId"] = "/lpc/nct6798d/0"
        self.assertIsNone(monitor.parse_lhm_cpu_package(wrong_cpu))
        self.assertIsNone(monitor.parse_lhm_cpu_package({"error": "not LHM"}))

    def test_http_redirect_is_refused(self):
        self.assertIsNone(monitor.LocalSensorNoRedirect().redirect_request(
            None, None, 302, "Found", {}, "http://example.com"))

    def test_cpu_poll_interval_and_failure_during_telemetry(self):
        thread = monitor.TelemetryThread()
        clock = [0.0]
        received = []
        def sleep(seconds):
            clock[0] += seconds
            if clock[0] >= 3.5:
                thread.running = False
        thread.telemetry_signal.connect(lambda *args: received.append(args))
        memory = types.SimpleNamespace(percent=70, used=10, total=20)
        fake_psutil = types.SimpleNamespace(cpu_percent=lambda **kw: 25,
                                           virtual_memory=lambda: memory,
                                           disk_usage=lambda drive: (_ for _ in ()).throw(OSError()))
        with patch.object(monitor, "time", types.SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep)), \
             patch.object(monitor, "psutil", fake_psutil), \
             patch.object(monitor, "read_gpu_telemetry", create=True,
                          return_value=[(90, "9/10G", 45), (80, "8/10G", 40)]), \
             patch.object(monitor, "read_cpu_package_temperature", side_effect=[60, None, 61]) as read:
            thread.run()
            self.assertEqual(read.call_count, 3)
        self.assertGreater(len(received), 15)
        temperatures = [row[1] for row in received]
        self.assertEqual(temperatures[0], 60)
        self.assertIn(None, temperatures)
        self.assertEqual(temperatures[-1], 61)
        self.assertTrue(all(row[4] == 90 and row[6] == 45 and row[2] == 70 for row in received))

    def test_failed_gpu_temperature(self):
        with patch.object(monitor.pynvml, "nvmlDeviceGetTemperature", create=True, side_effect=RuntimeError), \
             patch.object(monitor.pynvml, "NVML_TEMPERATURE_GPU", 0, create=True):
            self.assertIsNone(monitor.read_gpu_temperature(object()))

    def test_temperature_paints_with_and_without_sensor(self):
        widget = monitor.ThermoMeter(device_type="cpu")
        for value in (None, 65, 0):
            widget.set_temp(value)
            self.assertFalse(widget.grab().isNull())


if __name__ == "__main__":
    unittest.main()
