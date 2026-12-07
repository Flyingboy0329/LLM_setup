"""Controlled unit tests; these do not certify hardware access."""
import types
import unittest
from unittest.mock import Mock
from unittest.mock import patch

from tools.probe_cpu_package import DllCpuPackage, package_value
from core.cpu_temperature import CpuPackageSensor


def sensor(name="CPU Package", kind="Temperature", identifier="/intelcpu/0/temperature/16", value=65):
    return types.SimpleNamespace(Name=name, SensorType=kind, Identifier=identifier, Value=value)


def computer(*sensors):
    hw = types.SimpleNamespace(Name="13th Gen Intel Core i5-13600K", Identifier="/intelcpu/0",
                               HardwareType="Cpu", Sensors=list(sensors), Update=Mock())
    return types.SimpleNamespace(Hardware=[hw], Close=Mock())


class DllCpuPackageTests(unittest.TestCase):
    def test_only_real_package_identity_qualifies(self):
        reader = DllCpuPackage(".")
        reader.computer = computer(sensor(), sensor(kind="Power", identifier="/intelcpu/0/power/0", value=90))
        self.assertEqual(reader.read(), 65)
        reader.computer.Hardware[0].Update.assert_called_once()
        for wrong in (sensor(name="CPU Core Max"), sensor(kind="Power"),
                      sensor(identifier="/lpc/temperature/16"), sensor(value=None)):
            reader.computer = computer(wrong)
            self.assertIsNone(reader.read())
        reader.computer = computer(sensor())
        reader.computer.Hardware[0].HardwareType = "Motherboard"
        self.assertIsNone(reader.read())

    def test_failure_never_reuses_old_temperature(self):
        reader = DllCpuPackage(".")
        current = sensor()
        reader.computer = computer(current)
        self.assertEqual(reader.read(), 65)
        current.Value = None
        self.assertIsNone(reader.read())
        reader.computer.Hardware[0].Update.side_effect = OSError("device unavailable")
        with self.assertRaises(OSError):
            reader.read()

    def test_close_is_idempotent_and_read_after_close_fails(self):
        reader = DllCpuPackage(".")
        instance = computer(sensor())
        reader.computer = instance
        reader.close()
        reader.close()
        instance.Close.assert_called_once()
        self.assertIsNone(reader.computer)
        with self.assertRaises(RuntimeError):
            reader.read()

    def test_zero_invalid_and_nonfinite(self):
        for value in (None, 0, -1, float("nan"), float("inf"), "65 C", 151):
            self.assertIsNone(package_value(value))

    def test_provider_retries_and_releases_after_failure(self):
        provider = CpuPackageSensor(".")
        provider.reader = Mock()
        provider.reader.read.side_effect = [65, OSError("device lost"), 66]
        with patch("core.cpu_temperature.ctypes.windll.shell32.IsUserAnAdmin", return_value=True), \
             patch("core.cpu_temperature.time.monotonic", return_value=10):
            self.assertEqual(provider.read(), 65)
            self.assertIsNone(provider.read())
            provider.reader.close.assert_called_once()
            self.assertIsNone(provider.read())
            self.assertEqual(provider.reader.read.call_count, 2)
        with patch("core.cpu_temperature.ctypes.windll.shell32.IsUserAnAdmin", return_value=True), \
             patch("core.cpu_temperature.time.monotonic", return_value=41):
            self.assertEqual(provider.read(), 66)

    def test_nonadmin_does_not_attempt_driver_initialization(self):
        provider = CpuPackageSensor(".")
        provider.reader = Mock()
        with patch("core.cpu_temperature.ctypes.windll.shell32.IsUserAnAdmin", return_value=False):
            self.assertIsNone(provider.read())
        provider.reader.open.assert_not_called()
        self.assertIn("Administrator", provider.status)


if __name__ == "__main__":
    unittest.main()
