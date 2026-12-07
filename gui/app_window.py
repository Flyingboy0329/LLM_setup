import sys, os
from pathlib import Path

# 動態解析工作目錄：相容 PyInstaller 單檔、目錄模式與原始碼
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent

if getattr(sys, "frozen", False):
    APP_ROOT = Path(sys.executable).resolve().parent
else:
    APP_ROOT = Path(__file__).resolve().parent.parent

import sys
import os
import time
import socket
import subprocess
import ctypes
import json
import uuid
import psutil
import urllib.request
from urllib.parse import urlparse
import webbrowser
import gc
import math
import re
from pathlib import Path
from datetime import datetime
from typing import Optional

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QTextEdit, QProgressBar,
    QFrame, QFileDialog, QComboBox, QCheckBox, QTabWidget, QSpinBox,
    QMessageBox, QStackedWidget, QButtonGroup, QListWidget, QListWidgetItem,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QRectF, QPointF, QTimer, QProcess
from PyQt6.QtGui import (
    QFont, QPainter, QColor, QPen, QBrush, QConicalGradient, 
    QLinearGradient, QIcon, QPixmap, QPolygonF, QTextCursor, QTextBlock
)

try:
    myappid = 'llmsetup.aidirectorstudio.v1'
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
except Exception:
    pass

NVML_AVAILABLE = False
try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "Models"

sys.path.insert(0, str(PROJECT_ROOT))
from core.hardware import (
    get_nvidia_gpus,
    calculate_hardware_plan,
    get_recommended_context_size,
    estimate_vram_audit,
    partition_blackwell_gpus,
)
from core.model_scanner import (
    resolve_models_root,
    scan_llama_models,
    scan_strata_models,
    scan_basalt_models,
)
from core.process_manager import ManagedProcess, terminate_process_tree
from core.llama_updater import (
    download_and_extract_llama_release,
    fetch_latest_llama_cuda_release,
    get_local_llama_version,
)
from core.server_runner import (
    find_llama_server,
    build_llama_command,
    start_managed_llama_server,
)
from core.strata_runner import (
    find_strata_cli,
    validate_strata_environment,
    build_strata_runtime_config,
    build_strata_serve_command,
    build_strata_update_command,
    start_strata_server,
)
from core.basalt_runner import (
    find_basalt_cli,
    validate_basalt_environment,
    build_basalt_serve_command,
    start_basalt_server,
)
from gui.home_page import HomePageWidget
from gui.models_page import ModelsCenterWidget
from gui.schedule_page import SchedulePageWidget
from core.config_manager import load_settings, save_settings
from core.compaction_proxy import CompactionProxyServer
from core.context_inspector import (
    build_context_options,
    detect_gguf_ple_ngram_tensors,
    detect_llama_max_context,
    detect_strata_max_context,
    format_context_label,
)
from core.cpu_temperature import CpuPackageSensor
from network.tunnel import NgrokTunnelManager

ENGINE_STATE_FILE = APP_ROOT / ".engine_state.json"


def write_engine_state(
    backend: str,
    pid: int,
    port: int,
    model_name: str,
    n_slot: int = 1,
    state_file: Path = ENGINE_STATE_FILE,
) -> None:
    try:
        payload = {
            "backend": str(backend),
            "pid": int(pid),
            "port": int(port),
            "model_name": str(model_name),
            "n_slot": max(1, int(n_slot)),
            "url": f"http://127.0.0.1:{int(port)}",
        }
        tmp_path = state_file.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(state_file)
    except Exception:
        pass


def clear_engine_state(state_file: Path = ENGINE_STATE_FILE) -> None:
    try:
        if state_file.exists():
            state_file.unlink()
    except Exception:
        pass

def find_available_port(start_port: int = 8080, max_attempts: int = 20) -> int:
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port

STATUS_COLORS = ("#10B981", "#FBBF24", "#F97316", "#EF4444")
TEMPERATURE_LIMITS = {"cpu": (75, 85, 94), "gpu0": (60, 75, 82), "gpu1": (65, 78, 84)}


def valid_temperature(value):
    """Reject missing, non-finite and physically invalid hardware readings."""
    try:
        value = float(value)
        return value if math.isfinite(value) and 0 < value <= 150 else None
    except (TypeError, ValueError, OverflowError):
        return None


def temperature_color(device_type, value):
    value = valid_temperature(value)
    if value is None:
        return "#8C9BAE"
    return STATUS_COLORS[sum(value > limit for limit in TEMPERATURE_LIMITS[device_type])]


def ram_status_color(percent):
    return STATUS_COLORS[sum(percent >= limit for limit in (70, 85, 95))]


# Verified on this installation: LHM 0.9.6, HTTP.sys registration owned by LHM.
# Fixed loopback endpoint: no proxies or redirects to other hosts are allowed.
CPU_PACKAGE_HTTP_URL = "http://127.0.0.1:8085/data.json"
CPU_PACKAGE_POLL_SECONDS = 1.5


class LocalSensorNoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def parse_lhm_cpu_package(data):
    """Accept only the verified 13600K package temperature in the LHM tree."""
    if not isinstance(data, dict) or data.get("Text") != "Sensor":
        return None

    def walk(node, cpu=False):
        if not isinstance(node, dict):
            return
        if "HardwareId" in node:
            cpu = (node.get("HardwareId") == "/intelcpu/0"
                   and node.get("Text") == "13th Gen Intel Core i5-13600K"
                   and node.get("ImageURL") == "images_icon/cpu.png")
        if (cpu and node.get("Text") == "CPU Package"
                and node.get("Type") == "Temperature"
                and node.get("SensorId") == "/intelcpu/0/temperature/16"):
            value = node.get("Value")
            if isinstance(value, str):
                match = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*\N{DEGREE SIGN}C\s*", value)
                if match:
                    temperature = valid_temperature(match.group(1))
                    if temperature is not None:
                        yield temperature
        children = node.get("Children", [])
        if isinstance(children, list):
            for child in children:
                yield from walk(child, cpu)

    values = list(walk(data))
    return values[0] if len(values) == 1 else None


def read_lhm_cpu_package_http():
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), LocalSensorNoRedirect())
    request = urllib.request.Request(CPU_PACKAGE_HTTP_URL, headers={"Cache-Control": "no-cache"})
    with opener.open(request, timeout=0.6) as response:
        if response.geturl() != CPU_PACKAGE_HTTP_URL:
            return None
        body = response.read(2 * 1024 * 1024 + 1)
        if len(body) > 2 * 1024 * 1024:
            return None
        return parse_lhm_cpu_package(json.loads(body))


def read_cpu_package_temperature(dll_reader=None):
    """Actual CPU package sensor; missing provider is explicitly unavailable."""
    read_cpu_package_temperature.status = "CPU Package: N/A（未取得真實感測器）"
    if sys.platform != "win32":
        try:
            for chip, entries in psutil.sensors_temperatures().items():
                if chip.lower() not in ("coretemp", "k10temp"):
                    continue
                values = [valid_temperature(e.current) for e in entries
                          if "package" in e.label.lower()]
                values = [v for v in values if v is not None]
                if values:
                    read_cpu_package_temperature.status = f"CPU Package: psutil/{chip}"
                    return max(values)
        except Exception:
            pass
        return None

    dll_status = ""
    if dll_reader is not None:
        value = dll_reader.read()
        dll_status = dll_reader.status
        if value is not None:
            read_cpu_package_temperature.status = f"CPU Package: {dll_status}"
            return value

    try:
        value = read_lhm_cpu_package_http()
        if value is not None:
            read_cpu_package_temperature.status = (
                f"CPU Package: LibreHardwareMonitor {CPU_PACKAGE_HTTP_URL} "
                "/intelcpu/0/temperature/16")
            return value
        read_cpu_package_temperature.status += "；HTTP 無有效 CPU Package 感測值"
    except Exception as exc:
        read_cpu_package_temperature.status += f"；HTTP: {type(exc).__name__}"
    if dll_status:
        read_cpu_package_temperature.status += f"?{dll_status}"
    return None


def read_gpu_temperature(handle):
    try:
        return valid_temperature(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
    except Exception:
        return None


def gpu_memory(used, total):
    try:
        used, total = float(used), float(total)
        if not (math.isfinite(used) and math.isfinite(total)
                and 0 <= used <= total and 0 < total < 2**60):
            return None
        return used / total * 100, f"{used / 1024**3:.1f}/{total / 1024**3:.1f}G"
    except (TypeError, ValueError, OverflowError):
        return None


def gpu_text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def get_gpu_telemetry_fallback():
    """Return UUID-keyed samples; invalid fields never remove or shift a device."""
    import csv
    import io
    data = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        for row in csv.reader(io.StringIO(out)):
            if len(row) != 5:
                continue
            uuid, name, used, total, temp = [v.strip() for v in row]
            if not uuid.startswith("GPU-"):
                continue
            try:
                memory = gpu_memory(float(used) * 1024**2, float(total) * 1024**2)
            except (ValueError, OverflowError):
                memory = None
            data[uuid] = dict(name=name, memory=memory,
                              temperature=valid_temperature(temp))
    except Exception:
        pass
    return data


def read_gpu_telemetry():
    data = {}
    if NVML_AVAILABLE:
        try:
            count = pynvml.nvmlDeviceGetCount()
        except Exception:
            count = 0
        for index in range(count):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                uuid = gpu_text(pynvml.nvmlDeviceGetUUID(handle))
                name = gpu_text(pynvml.nvmlDeviceGetName(handle))
            except Exception:
                continue
            memory = None
            try:
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                memory = gpu_memory(info.used, info.total)
            except Exception:
                pass
            data[uuid] = dict(name=name, memory=memory, temperature=read_gpu_temperature(handle))

    def matches(model):
        return [u for u, d in data.items() if model in d["name"]]

    if any(len(matches(model)) != 1 for model in ("RTX 5060 Ti", "RTX 3060")) or any(
            d["memory"] is None or d["temperature"] is None for d in data.values()):
        for uuid, fallback in get_gpu_telemetry_fallback().items():
            if uuid not in data:
                data[uuid] = fallback
            else:
                for field in ("memory", "temperature"):
                    if data[uuid][field] is None:
                        data[uuid][field] = fallback[field]

    slots = []
    for model in ("RTX 5060 Ti", "RTX 3060"):
        # Exact model match avoids confusing RTX 3060 Ti with RTX 3060.
        candidates = [d for d in data.values()
                      if d["name"].removeprefix("NVIDIA ").removeprefix("GeForce ").strip() == model]
        if len(candidates) != 1:
            slots.append((0.0, "N/A", None))
            continue
        d = candidates[0]
        pct, text = d["memory"] or (0.0, "N/A")
        slots.append((pct, text, d["temperature"]))
    return slots


def create_app_icon():
    pixmap = QPixmap(128, 128)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    rect = QRectF(4, 4, 120, 120)
    bg_grad = QLinearGradient(0, 0, 128, 128)
    bg_grad.setColorAt(0.0, QColor("#121424"))
    bg_grad.setColorAt(1.0, QColor("#090A12"))
    painter.setPen(QPen(QColor("#7928CA"), 3))
    painter.setBrush(QBrush(bg_grad))
    painter.drawRoundedRect(rect, 24, 24)

    bolt = QPolygonF([
        QPointF(68, 18), QPointF(38, 66), QPointF(60, 66),
        QPointF(54, 110), QPointF(92, 54), QPointF(70, 54)
    ])
    bolt_grad = QLinearGradient(38, 18, 92, 110)
    bolt_grad.setColorAt(0.0, QColor("#00F5D4"))
    bolt_grad.setColorAt(0.6, QColor("#FF007F"))
    bolt_grad.setColorAt(1.0, QColor("#7928CA"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(bolt_grad))
    painter.drawPolygon(bolt)
    painter.end()
    return QIcon(pixmap)

def enable_windows_dark_titlebar(hwnd):
    try:
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        val = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass

class RingMeter(QWidget):
    def __init__(self, title="CPU", unit="%", start_color="#00F5D4", end_color="#7928CA", size=115):
        super().__init__()
        self.title = title
        self.unit = unit
        self.start_color = QColor(start_color)
        self.end_color = QColor(end_color)
        self.percent = 0
        self.value_text = "0%"
        self.setFixedSize(size, size)

    def set_data(self, percent, value_text=""):
        self.percent = max(0, min(100, percent))
        self.value_text = value_text if value_text else f"{int(self.percent)}%"
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        thickness = 8
        margin = thickness / 2.0 + 3
        rect = QRectF(margin, margin, w - margin*2, h - margin*2)

        bg_pen = QPen(QColor("#1A1D2E"), thickness)
        bg_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(bg_pen)
        painter.drawArc(rect, 0, 360 * 16)

        if self.percent > 0:
            grad = QConicalGradient(rect.center(), -90)
            grad.setColorAt(0.0, self.start_color)
            grad.setColorAt(0.5, self.end_color)
            grad.setColorAt(1.0, self.start_color)
            prog_pen = QPen(QBrush(grad), thickness)
            prog_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(prog_pen)
            span_angle = int(- (self.percent / 100.0) * 360 * 16)
            painter.drawArc(rect, 90 * 16, span_angle)

        painter.setPen(QColor("#8C9BAE"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(QRectF(0, h * 0.18, w, 16), Qt.AlignmentFlag.AlignCenter, self.title)

        painter.setPen(QColor("#F0F6FC"))
        painter.setFont(QFont("Consolas", 12, QFont.Weight.Bold))
        painter.drawText(QRectF(0, h * 0.36, w, 22), Qt.AlignmentFlag.AlignCenter, ("N/A" if self.value_text == "N/A" else f"{int(self.percent)}%"))

        painter.setPen(QColor("#56D6C2"))
        painter.setFont(QFont("Segoe UI", 7))
        painter.drawText(QRectF(0, h * 0.60, w, 16), Qt.AlignmentFlag.AlignCenter, self.value_text)
        painter.end()

class RamTankMeter(QWidget):
    def __init__(self, title="RAM TANK", width=130, height=115):
        super().__init__()
        self.title = title
        self.setFixedSize(width, height)
        self.percent = 0
        self.val_str = "0 / 0 GB"

    def set_data(self, percent, val_str):
        self.percent = max(0, min(100, percent))
        self.val_str = val_str
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        tank_rect = QRectF(6, 6, w - 12, h - 12)
        painter.setPen(QPen(QColor("#232742"), 2))
        painter.setBrush(QColor("#0A0B14"))
        painter.drawRoundedRect(tank_rect, 7, 7)

        fill_h = (self.percent / 100.0) * (tank_rect.height() - 4)
        if fill_h > 0:
            water_rect = QRectF(tank_rect.left() + 2, tank_rect.bottom() - fill_h - 2, tank_rect.width() - 4, fill_h)
            grad = QLinearGradient(water_rect.bottomLeft(), water_rect.topLeft())
            grad.setColorAt(0.0, QColor("#0077B6"))
            grad.setColorAt(1.0, QColor("#00F5D4"))

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(grad))
            painter.drawRoundedRect(water_rect, 5, 5)

        painter.setPen(QColor("#F0F6FC"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(QRectF(6, 12, w - 12, 16), Qt.AlignmentFlag.AlignCenter, self.title)

        status_text = f"{int(self.percent)}%"
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("Consolas", 13, QFont.Weight.Bold))
        painter.drawText(QRectF(6, 40, w - 12, 22), Qt.AlignmentFlag.AlignCenter, status_text)

        painter.setPen(QColor("#E2E8F0"))
        painter.setFont(QFont("Consolas", 8))
        painter.drawText(QRectF(6, 70, w - 12, 16), Qt.AlignmentFlag.AlignCenter, self.val_str)
        painter.end()

class ThermoMeter(QWidget):
    def __init__(self, width=34, height=115, device_type="cpu"):
        super().__init__()
        self.setFixedSize(width, height)
        if device_type not in TEMPERATURE_LIMITS:
            raise ValueError(f"Unknown temperature device: {device_type}")
        self.device_type = device_type
        self.temp_val = None

    def set_temp(self, temp):
        self.temp_val = valid_temperature(temp)
        self.update()

    def get_color(self, t):
        return QColor(temperature_color(self.device_type, t))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        tube_w = 7
        tube_x = (w - tube_w) / 2
        tube_h = h - 28
        tube_rect = QRectF(tube_x, 8, tube_w, tube_h)
        bulb_rect = QRectF((w - 16) / 2, h - 24, 16, 16)

        painter.setPen(QPen(QColor("#232742"), 1.5))
        painter.setBrush(QColor("#0A0B14"))
        painter.drawRoundedRect(tube_rect, 4, 4)
        painter.drawEllipse(bulb_rect)

        ratio = 0 if self.temp_val is None else max(0.05, min(1.0, (self.temp_val - 25) / 70.0))
        fill_h = ratio * (tube_h - 4)
        col = self.get_color(self.temp_val)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        painter.drawEllipse(QRectF(bulb_rect.left() + 2, bulb_rect.top() + 2, bulb_rect.width() - 4, bulb_rect.height() - 4))
        if fill_h > 0:
            painter.drawRect(QRectF(tube_x + 1.5, tube_rect.bottom() - fill_h - 2, tube_w - 3, fill_h))

        painter.setPen(col)
        painter.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        text = "N/A" if self.temp_val is None else f"{int(self.temp_val)}\N{DEGREE SIGN}C"
        painter.drawText(QRectF(0, h - 10, w, 11), Qt.AlignmentFlag.AlignCenter, text)
        painter.end()

class DiskTile(QFrame):
    def __init__(self, drive_letter="C:"):
        super().__init__()
        self.drive_letter = drive_letter
        self.setObjectName("DiskTile")
        l = QVBoxLayout(self)
        l.setContentsMargins(6, 6, 6, 6)
        l.setSpacing(3)

        top_h = QHBoxLayout()
        self.lbl_name = QLabel(f"磁碟 ({drive_letter})")
        self.lbl_name.setStyleSheet("font-size: 11px; font-weight: bold; color: #E2E8F0;")
        top_h.addWidget(self.lbl_name)
        top_h.addStretch()
        l.addLayout(top_h)

        self.bar = QProgressBar()
        self.bar.setFixedHeight(6)
        self.bar.setTextVisible(False)
        self.bar.setStyleSheet("QProgressBar { background: #1A1D2E; border: none; border-radius: 3px; } QProgressBar::chunk { background: #00B4D8; border-radius: 3px; }")
        l.addWidget(self.bar)

        self.lbl_info = QLabel("讀取中...")
        self.lbl_info.setStyleSheet("font-family: 'Segoe UI'; font-size: 9px; color: #8C9BAE;")
        l.addWidget(self.lbl_info)

    def update_disk(self, total_gb, free_gb, percent):
        self.bar.setValue(int(percent))
        self.lbl_info.setText(f"剩 {int(free_gb)} GB / {int(total_gb)} GB")

CYBERPUNK_GLOBAL_QSS = """
QMainWindow, QWidget#CentralWidget {
    background-color: #0B0C16;
}
QWidget {
    color: #F0F6FC;
    font-family: "Segoe UI", "Microsoft JhengHei UI", sans-serif;
}
QFrame#DashboardCard {
    background-color: #121424;
    border: 1px solid #1F233D;
    border-radius: 14px;
}
QFrame#HeaderCard {
    background-color: #0E101E;
    border-bottom: 1px solid #1C2035;
}
QFrame#DiskTile {
    background-color: #0E101A;
    border: 1px solid #1C2035;
    border-radius: 6px;
}
QLineEdit, QTextEdit, QComboBox {
    background-color: #090A12;
    border: 1px solid #232742;
    border-radius: 8px;
    padding: 6px 10px;
    color: #00F5D4;
    font-size: 12px;
}
QComboBox {
    padding: 6px 12px;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 12px;
    border: none;
    background: transparent;
}
QComboBox::drop-down:hover {
    background: transparent;
}
QComboBox::down-arrow {
    image: none;
    width: 0px;
    height: 0px;
    border: none;
}
QComboBox QAbstractItemView {
    background-color: #0D0F1D;
    color: #00F5D4;
    border: 1px solid #7928CA;
    selection-background-color: #1F2442;
    selection-color: #FFFFFF;
    outline: none;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
    border: 1px solid #7928CA;
    background-color: #0D0E1A;
}
QPushButton#PillBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF007F, stop:1 #7928CA);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    padding: 9px 24px;
    font-weight: bold;
    font-size: 12px;
}
QPushButton#PillBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF3399, stop:1 #9945FF);
}
QPushButton#SubPillBtn {
    background-color: #1C2038;
    color: #00F5D4;
    border: 1px solid #2D3359;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: bold;
    font-size: 11px;
}
QPushButton#SubPillBtn:hover {
    background-color: #2D3359;
    color: #FFFFFF;
}
QPushButton#CompactBtn {
    background-color: #161A2E;
    color: #00F5D4;
    border: 1px solid #00F5D4;
    border-radius: 8px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: bold;
}
QPushButton#CompactBtn:hover {
    background-color: #00F5D4;
    color: #0B0C16;
}
QPushButton#LinkBtn {
    background-color: #0F172A;
    color: #38BDF8;
    border: 1px solid #0284C7;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 11px;
    font-weight: bold;
}
QPushButton#LinkBtn:hover {
    background-color: #0369A1;
    color: #FFFFFF;
}
QPushButton#MoreBtn {
    background-color: transparent;
    color: #00F5D4;
    border: none;
    font-size: 10px;
    font-weight: bold;
    padding: 2px 4px;
}
QPushButton#MoreBtn:hover {
    color: #FF007F;
    text-decoration: underline;
}
QLabel#PillBadge {
    background-color: #1B1E36;
    color: #A0ABC0;
    border: 1px solid #2A2F54;
    border-radius: 10px;
    padding: 4px 12px;
    font-size: 10px;
    font-weight: bold;
}
QTextEdit#TerminalLog {
    background-color: #08090F;
    border: 1px solid #1C2035;
    border-radius: 10px;
    color: #E2E8F0;
    font-family: "Consolas", monospace;
    font-size: 11px;
    padding: 10px;
}
QTextEdit#CalcLog {
    background-color: #07080E;
    border: 1px solid #1A1F36;
    border-radius: 10px;
    color: #00F5D4;
    font-family: "Consolas", monospace;
    font-size: 11px;
    line-height: 140%;
    padding: 10px;
}
QSpinBox {
    background-color: #090A12;
    border: 1px solid #232742;
    border-radius: 8px;
    padding: 5px 26px 5px 10px;
    color: #00F5D4;
    font-size: 12px;
    font-weight: bold;
}
QSpinBox:focus {
    border: 1px solid #7928CA;
    background-color: #0D0E1A;
}
QSpinBox::up-button, QSpinBox::down-button {
    subcontrol-origin: border;
    width: 22px;
    border: none;
    border-left: 1px solid #232742;
    background-color: #111424;
}
QSpinBox::up-button {
    subcontrol-position: top right;
    border-top-right-radius: 8px;
    border-bottom: 1px solid #232742;
}
QSpinBox::down-button {
    subcontrol-position: bottom right;
    border-bottom-right-radius: 8px;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #232948;
}
QSpinBox::up-button:pressed, QSpinBox::down-button:pressed {
    background-color: #7928CA;
}
QSpinBox::up-arrow {
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid #00F5D4;
}
QSpinBox::down-arrow {
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #00F5D4;
}
QTabWidget#BackendTabs::pane {
    border: none;
    background: transparent;
}
QTabWidget#BackendTabs > QTabBar::tab {
    background-color: #0D0F1D;
    color: #8C9BAE;
    border: 1px solid #1F233D;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 5px 16px;
    margin-right: 4px;
    font-size: 11px;
    font-weight: bold;
}
QTabWidget#BackendTabs > QTabBar::tab:selected {
    background-color: #1A1E36;
    color: #00F5D4;
    border: 1px solid #7928CA;
    border-bottom: 2px solid #00F5D4;
}
QFrame#SidebarFrame {
    background-color: #090A12;
    border-right: 1px solid #1C2035;
}
QPushButton#SidebarNavBtn {
    background-color: transparent;
    color: #8C9BAE;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 9px 12px;
    text-align: left;
    font-size: 12px;
    font-weight: bold;
}
QPushButton#SidebarNavBtn:hover {
    background-color: #131628;
    color: #E2E8F0;
}
QPushButton#SidebarNavBtn:checked {
    background-color: #171B30;
    color: #00F5D4;
    border: 1px solid #7928CA;
}
QTabWidget#BackendTabs > QTabBar::tab:hover:!selected {
    color: #E2E8F0;
    background-color: #14172B;
}
"""

class TelemetryThread(QThread):
    telemetry_signal = pyqtSignal(float, object, float, str, float, str, object, float, str, object, list)

    def __init__(self):
        super().__init__()
        self.running = True

    def run(self):
        cpu_temp = None
        next_cpu_read = 0.0
        cpu_reader = CpuPackageSensor() if sys.platform == "win32" else None
        try:
            while self.running:
                try:
                    cpu_pct = psutil.cpu_percent(interval=None)
                    if time.monotonic() >= next_cpu_read:
                        cpu_temp = read_cpu_package_temperature(cpu_reader)
                        next_cpu_read = time.monotonic() + CPU_PACKAGE_POLL_SECONDS
                    mem = psutil.virtual_memory()
                    ram_pct = mem.percent
                    ram_val = f"{mem.used/(1024**3):.1f}/{mem.total/(1024**3):.1f}G"

                    (g0_pct, g0_val, g0_temp), (g1_pct, g1_val, g1_temp) = read_gpu_telemetry()

                    disks = []
                    for d in ["C:\\", "D:\\", "E:\\"]:
                        try:
                            u = psutil.disk_usage(d)
                            disks.append((d[0], u.total/(1024**3), u.free/(1024**3), u.percent))
                        except Exception:
                            pass

                    self.telemetry_signal.emit(cpu_pct, cpu_temp, ram_pct, ram_val, g0_pct, g0_val, g0_temp, g1_pct, g1_val, g1_temp, disks)
                except Exception:
                    pass
                time.sleep(0.2)
        finally:
            if cpu_reader is not None:
                cpu_reader.close()

    def stop(self):
        self.running = False
        self.wait()

class LlamaServerThread(QThread):
    log_signal = pyqtSignal(str)
    ready_signal = pyqtSignal(int)
    stopped_signal = pyqtSignal()

    def __init__(self, model_path: Path, ctx_size: int, port: int, enable_reasoning: bool = False, primary_reserve_mb: int = 1024, secondary_reserve_mb: int = 512, n_slot: int = 1, kv_type: str = "q8_0", override_tensor: str = ""):
        super().__init__()
        self.model_path = model_path
        self.ctx_size = ctx_size
        self.port = port
        self.enable_reasoning = enable_reasoning
        self.primary_reserve_mb = max(1024, int(primary_reserve_mb))
        self.secondary_reserve_mb = max(0, min(512, int(secondary_reserve_mb)))
        self.n_slot = max(1, min(64, int(n_slot)))
        self.kv_type = str(kv_type or "q8_0").strip().lower()
        self.override_tensor = str(override_tensor or "").strip()
        self.managed_process: Optional[ManagedProcess] = None
        self.process = None
        self._stop_requested = False
        self._ready_emitted = False

    def run(self):
        try:
            self.run_engine()
        except Exception as exc:
            self.log_signal.emit(f"❌ 引擎啟動失敗：{exc}")
        finally:
            if self.managed_process is not None:
                terminate_process_tree(self.managed_process, graceful_timeout_s=0.5)
                self.managed_process = None
                self.process = None
            clear_engine_state()
            self.stopped_signal.emit()

    def run_engine(self):
        exe_path = find_llama_server()
        if not exe_path:
            for p in [BASE_DIR / 'llama-server.exe', Path.cwd() / 'llama-server.exe', Path('llama-server.exe').resolve()]:
                if p.exists():
                    exe_path = str(p)
                    break
        if not exe_path:
            exe_path = str(BASE_DIR / 'llama-server.exe')

        gpus = get_nvidia_gpus()
        plan = calculate_hardware_plan(
            gpus,
            custom_ctx=self.ctx_size,
            primary_reserve_mb=self.primary_reserve_mb,
            secondary_reserve_mb=self.secondary_reserve_mb,
        )

        cmd = build_llama_command(
            exe_path=exe_path,
            model_path=str(self.model_path),
            port=self.port,
            ctx_size=self.ctx_size,
            n_gpu_layers=plan["ngl"],
            parallel_slots=self.n_slot,
            enable_quant_kv=(self.kv_type != "fp16"),
            kv_type=self.kv_type,
            main_gpu=plan["main_gpu"],
            tensor_split=plan["tensor_split"],
            split_mode="layer",
            override_tensor=self.override_tensor,
        )

        self.log_signal.emit(f"GPU 配置：{plan['desc']}；mmap 已停用")

        try:
            self.managed_process = start_managed_llama_server(
                cmd,
                port=self.port,
                model_name=self.model_path.name,
                below_normal_priority=False,
            )
            self.process = self.managed_process.popen

            write_engine_state(
                backend="llama.cpp",
                pid=self.managed_process.pid,
                port=self.port,
                model_name=self.model_path.name,
                n_slot=self.n_slot,
            )

            if sys.platform == "win32":
                self.log_signal.emit("🛡️ [IE 防呆] 引擎已綁定 Job Object 並調降為背景優先級，保障前台 FPS。")

            import threading
            def poll_health():
                url = f"http://127.0.0.1:{self.port}/health"
                deadline = time.monotonic() + 240.0
                while time.monotonic() < deadline:
                    if self._stop_requested or self.managed_process is None:
                        break
                    time.sleep(0.8)
                    if self._stop_requested or self.managed_process is None or self.managed_process.poll() is not None:
                        break
                    try:
                        req = urllib.request.Request(url)
                        with urllib.request.urlopen(req, timeout=1.0) as resp:
                            if resp.status == 200:
                                if self._stop_requested:
                                    return
                                self._ready_emitted = True
                                self.ready_signal.emit(self.port)
                                break
                    except Exception:
                        pass

            th = threading.Thread(target=poll_health, daemon=True)
            th.start()

            if self.managed_process.stdout is not None:
                try:
                    for line in iter(self.managed_process.stdout.readline, ''):
                        if line:
                            self.log_signal.emit(line.strip())
                        if self._stop_requested or self.managed_process is None or self.managed_process.poll() is not None:
                            break
                except (ValueError, OSError):
                    pass

            rc = None
            if self.managed_process is not None:
                if not self._stop_requested:
                    try:
                        rc = self.managed_process.wait(timeout=3)
                    except Exception:
                        rc = self.managed_process.poll()
                else:
                    rc = self.managed_process.poll()
            if not self._stop_requested and rc not in (0, None):
                self.log_signal.emit(f"❌ llama-server 提前結束 (exit={rc})")

        except Exception as e:
            self.log_signal.emit(f"❌ 引擎異常終止: {e}")

    def stop(self):
        self._stop_requested = True
        if self.managed_process is not None:
            terminate_process_tree(self.managed_process, graceful_timeout_s=2.0)
        elif self.process and self.process.poll() is None:
            terminate_process_tree(None, pid=self.process.pid, graceful_timeout_s=2.0)
        self.wait()


class StrataServerThread(QThread):
    log_signal = pyqtSignal(str)
    ready_signal = pyqtSignal(int)
    error_signal = pyqtSignal(str)
    stopped_signal = pyqtSignal()

    def __init__(
        self,
        strata_cmd: str,
        model_entry: dict,
        ctx_size: int,
        port: int,
        n_slot: int,
        kv_type: str = "int8",
        offline: bool = False,
        mcp_http_url: str | None = None,
        allowed_hosts: list[str] | None = None,
        primary_reserve_mb: int = 1024,
        secondary_reserve_mb: int = 512,
        layer_split: str | None = None,
        engine: str = "strata",
    ):
        super().__init__()
        self.strata_cmd = strata_cmd
        self.model_entry = dict(model_entry) if isinstance(model_entry, dict) else {}
        self.ctx_size = int(ctx_size)
        self.port = int(port)
        self.n_slot = int(n_slot)
        self.kv_type = str(kv_type or "int8")
        self.offline = bool(offline)
        self.mcp_http_url = mcp_http_url
        self.allowed_hosts = list(allowed_hosts) if allowed_hosts else None
        self.primary_reserve_mb = max(1024, int(primary_reserve_mb))
        self.secondary_reserve_mb = max(0, min(512, int(secondary_reserve_mb)))
        self.layer_split = str(layer_split).strip() if layer_split is not None and str(layer_split).strip() else None
        self.engine = str(engine or "strata")
        self.managed_process: Optional[ManagedProcess] = None
        self.process = None
        self.runtime_config_path: Optional[Path] = None
        self.ready_file_path: Optional[Path] = None
        self._stop_requested = False
        self._ready_emitted = False

    def run(self):
        try:
            self.run_engine()
        except Exception as exc:
            msg = f"❌ [Strata] 無頭後端啟動失敗：{exc}"
            self.log_signal.emit(msg)
            self.error_signal.emit(str(exc))
        finally:
            if self.managed_process is not None:
                terminate_process_tree(self.managed_process, graceful_timeout_s=1.0)
                self.managed_process = None
                self.process = None
            for p in (self.runtime_config_path, self.ready_file_path):
                if p is not None:
                    try:
                        Path(p).unlink(missing_ok=True)
                    except OSError:
                        pass
            clear_engine_state()
            self.stopped_signal.emit()

    def run_engine(self):
        ok, reason = validate_strata_environment(
            self.strata_cmd,
            self.model_entry,
            n_slot=self.n_slot,
            ctx_size=self.ctx_size,
        )
        if not ok:
            self.log_signal.emit(f"❌ [Strata] 啟動檢查失敗：{reason}")
            self.error_signal.emit(reason)
            return

        gpus = get_nvidia_gpus()
        plan = calculate_hardware_plan(
            gpus,
            custom_ctx=self.ctx_size,
            primary_reserve_mb=self.primary_reserve_mb,
            secondary_reserve_mb=self.secondary_reserve_mb,
        )

        try:
            runtime_path, _ = build_strata_runtime_config(
                self.model_entry,
                hardware_plan=plan,
                ctx_size=self.ctx_size,
                kv_type=self.kv_type,
                n_slot=self.n_slot,
                layer_split=self.layer_split,
                mcp_http_url=None if self.offline else self.mcp_http_url,
                allowed_hosts=self.allowed_hosts,
                offline=self.offline,
            )
            self.runtime_config_path = runtime_path
        except Exception as exc:
            msg = f"Strata 設定合成失敗：{exc}"
            self.log_signal.emit(f"❌ [Strata] {msg}")
            self.error_signal.emit(msg)
            return

        self.ready_file_path = runtime_path.parent / f"strata-ready-{uuid.uuid4().hex[:12]}.json"
        self.ready_file_path.unlink(missing_ok=True)

        cmd = build_strata_serve_command(
            self.strata_cmd,
            runtime_path,
            host="127.0.0.1",
            port=self.port,
            n_slot=self.n_slot,
            offline=self.offline,
            engine=self.engine,
            ready_file=self.ready_file_path,
            shutdown_timeout=5.0,
            output_format="human",
        )

        model_name = str(self.model_entry.get("name") or self.model_entry.get("id") or "strata-model")
        self.log_signal.emit(
            f"🚀 [Strata] 啟動無頭 CLI (strata.cmd serve) | 模型: {model_name} | n-slot: {self.n_slot} | KV: {self.kv_type} | Port: {self.port}"
        )
        self.log_signal.emit(f"🛡️ [R3 VRAM 規劃] {plan['desc']}")

        self.managed_process = start_strata_server(
            cmd,
            port=self.port,
            model_name=model_name,
            cleanup_paths=[self.runtime_config_path, self.ready_file_path],
            below_normal_priority=False,
        )
        self.process = self.managed_process.popen

        write_engine_state(
            backend="strata",
            pid=self.managed_process.pid,
            port=self.port,
            model_name=model_name,
            n_slot=self.n_slot,
        )

        import threading

        def poll_ready():
            health_url = f"http://127.0.0.1:{self.port}/health"
            deadline = time.monotonic() + 240.0
            while time.monotonic() < deadline:
                if self._stop_requested or self.managed_process is None or self.managed_process.poll() is not None:
                    break
                if self.ready_file_path and self.ready_file_path.exists():
                    try:
                        rdata = json.loads(self.ready_file_path.read_text(encoding="utf-8"))
                        bound_port = int(rdata.get("bound_port") or self.port)
                    except Exception:
                        bound_port = self.port
                    if self._stop_requested:
                        return
                    if not self._ready_emitted:
                        self._ready_emitted = True
                        write_engine_state(
                            backend="strata",
                            pid=self.managed_process.pid,
                            port=bound_port,
                            model_name=model_name,
                            n_slot=self.n_slot,
                        )
                        self.ready_signal.emit(bound_port)
                    break
                try:
                    req = urllib.request.Request(health_url)
                    with urllib.request.urlopen(req, timeout=1.0) as resp:
                        if resp.status == 200:
                            if self._stop_requested:
                                return
                            if not self._ready_emitted:
                                self._ready_emitted = True
                                self.ready_signal.emit(self.port)
                            break
                except Exception:
                    pass
                time.sleep(0.4)

        th = threading.Thread(target=poll_ready, daemon=True)
        th.start()

        if self.managed_process.stdout is not None:
            try:
                for line in iter(self.managed_process.stdout.readline, ''):
                    if line:
                        self.log_signal.emit(f"[Strata] {line.strip()}")
                    if self._stop_requested or self.managed_process is None or self.managed_process.poll() is not None:
                        break
            except (ValueError, OSError):
                pass

        rc = None
        if self.managed_process is not None:
            if not self._stop_requested:
                try:
                    rc = self.managed_process.wait(timeout=3)
                except Exception:
                    rc = self.managed_process.poll()
            else:
                rc = self.managed_process.poll()
        if not self._stop_requested and (rc not in (0, None) or not self._ready_emitted):
            err_msg = (
                f"Strata 啟動失敗或提前結束 (exit={rc})"
                if rc not in (0, None)
                else "Strata 尚未就緒即提前結束"
            )
            self.log_signal.emit(f"❌ [Strata] {err_msg}")
            self.error_signal.emit(err_msg)

    def stop(self):
        self._stop_requested = True
        if self.managed_process is not None:
            terminate_process_tree(self.managed_process, graceful_timeout_s=2.0)
        elif self.process and self.process.poll() is None:
            terminate_process_tree(None, pid=self.process.pid, graceful_timeout_s=2.0)
        self.wait()


class BasaltServerThread(QThread):
    log_signal = pyqtSignal(str)
    ready_signal = pyqtSignal(int)
    error_signal = pyqtSignal(str)
    stopped_signal = pyqtSignal()

    def __init__(
        self,
        basalt_cmd: str,
        model_entry: dict,
        port: int,
        blackwell_gpu_indices: list[int],
    ):
        super().__init__()
        self.basalt_cmd = basalt_cmd
        self.model_entry = dict(model_entry) if isinstance(model_entry, dict) else {}
        self.port = int(port)
        self.blackwell_gpu_indices = list(blackwell_gpu_indices)
        self.managed_process: Optional[ManagedProcess] = None
        self.process = None
        self._stop_requested = False
        self._ready_emitted = False

    def run(self):
        try:
            self.run_engine()
        except Exception as exc:
            msg = f"Basalt 啟動失敗：{exc}"
            self.log_signal.emit(f"❌ [Basalt] {msg}")
            self.error_signal.emit(msg)
        finally:
            if self.managed_process is not None:
                terminate_process_tree(self.managed_process, graceful_timeout_s=1.0)
                self.managed_process = None
                self.process = None
            clear_engine_state()
            self.stopped_signal.emit()

    def run_engine(self):
        model_name = str(self.model_entry.get("name") or "basalt-model")
        cmd = build_basalt_serve_command(
            self.basalt_cmd,
            self.model_entry,
            host="127.0.0.1",
            port=self.port,
            gpu_indices=self.blackwell_gpu_indices,
        )
        self.log_signal.emit(
            f"🚀 [Basalt] 啟動 Blackwell 專用引擎 | 模型: {model_name} | 僅使用 GPU: {self.blackwell_gpu_indices} | Port: {self.port}"
        )
        self.managed_process = start_basalt_server(
            cmd,
            port=self.port,
            model_name=model_name,
            blackwell_gpu_indices=self.blackwell_gpu_indices,
            below_normal_priority=False,
        )
        self.process = self.managed_process.popen
        write_engine_state(
            backend="basalt",
            pid=self.managed_process.pid,
            port=self.port,
            model_name=model_name,
            n_slot=1,
        )

        import threading

        def poll_ready():
            health_url = f"http://127.0.0.1:{self.port}/health"
            models_url = f"http://127.0.0.1:{self.port}/v1/models"
            deadline = time.monotonic() + 240.0
            while time.monotonic() < deadline:
                if self._stop_requested or self.managed_process is None or self.managed_process.poll() is not None:
                    break
                for url in (health_url, models_url):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url), timeout=1.0) as resp:
                            if resp.status == 200:
                                if not self._stop_requested and not self._ready_emitted:
                                    self._ready_emitted = True
                                    self.ready_signal.emit(self.port)
                                return
                    except Exception:
                        pass
                time.sleep(0.5)

        threading.Thread(target=poll_ready, daemon=True).start()

        if self.process is not None and self.process.stdout is not None:
            for line in iter(self.process.stdout.readline, ""):
                if self._stop_requested:
                    break
                cleaned = line.rstrip("\r\n")
                if cleaned:
                    self.log_signal.emit(f"[Basalt] {cleaned}")

        rc = None
        if self.managed_process is not None:
            if not self._stop_requested:
                try:
                    rc = self.managed_process.popen.wait(timeout=3.0)
                except Exception:
                    rc = self.managed_process.poll()
            else:
                rc = self.managed_process.poll()
        if not self._stop_requested and (rc not in (0, None) or not self._ready_emitted):
            err_msg = f"Basalt 啟動失敗或提前結束 (exit={rc})" if rc not in (0, None) else "Basalt 尚未就緒即提前結束"
            self.log_signal.emit(f"❌ [Basalt] {err_msg}")
            self.error_signal.emit(err_msg)

    def stop(self):
        self._stop_requested = True
        if self.managed_process is not None:
            terminate_process_tree(self.managed_process, graceful_timeout_s=2.0)
        elif self.process and self.process.poll() is None:
            terminate_process_tree(None, pid=self.process.pid, graceful_timeout_s=2.0)
        self.wait()


class StopBackendWorker(QThread):
    completed_signal = pyqtSignal(str)

    def __init__(self, thread_to_stop=None, managed_process=None, orphan_pid: int | None = None, reason: str = ""):
        super().__init__()
        self.thread_to_stop = thread_to_stop
        self.managed_process = managed_process
        self.orphan_pid = orphan_pid
        self.reason = reason

    def run(self):
        try:
            if self.thread_to_stop is not None and self.thread_to_stop.isRunning():
                self.thread_to_stop.stop()
            elif self.managed_process is not None:
                terminate_process_tree(self.managed_process, graceful_timeout_s=2.0)
            elif self.orphan_pid:
                terminate_process_tree(None, pid=self.orphan_pid, graceful_timeout_s=1.5)
        finally:
            clear_engine_state()
            gc.collect()
            self.completed_signal.emit(self.reason)


class LlamaUpdateWorker(QThread):
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, target_dir: Path):
        super().__init__()
        self.target_dir = target_dir

    def run(self):
        try:
            exe_path = self.target_dir / "llama-server.exe"
            cur_ver = get_local_llama_version(exe_path)
            self.log_signal.emit(f"🔍 [llama.cpp] 目前本機版本：{cur_ver}")
            rel = fetch_latest_llama_cuda_release("cuda-13.5-x64")
            tag = rel["tag"]
            if tag.lstrip("b") in cur_ver:
                self.finished_signal.emit(True, f"✅ [llama.cpp] 本機已是最新版本 ({tag})！")
                return
            self.log_signal.emit(f"🆕 [llama.cpp] 發現新版 {tag} ({rel['asset_name']})，開始下載更新...")
            ok, msg = download_and_extract_llama_release(
                rel["url"],
                self.target_dir,
                progress_cb=lambda m: self.log_signal.emit(f"[llama.cpp Update] {m}"),
            )
            new_ver = get_local_llama_version(exe_path)
            self.finished_signal.emit(ok, f"✅ [llama.cpp] 更新完成 ({new_ver})！{msg}")
        except Exception as exc:
            self.finished_signal.emit(False, f"❌ [llama.cpp] 更新失敗：{exc}")


class StrataUpdateWorker(QThread):
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(int)

    def __init__(self, strata_cmd: str):
        super().__init__()
        self.strata_cmd = strata_cmd

    def run(self):
        rc = -1
        try:
            cmd = build_strata_update_command(self.strata_cmd, check_only=False)
            kwargs = {}
            if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **kwargs,
            )
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ""):
                    cleaned = line.rstrip("\r\n")
                    if cleaned:
                        self.log_signal.emit(f"[Strata Update] {cleaned}")
            rc = proc.wait()
        except Exception as exc:
            self.log_signal.emit(f"❌ [Strata Update] 執行失敗：{exc}")
            rc = -1
        self.finished_signal.emit(rc)


class HuggingFaceSearchWorker(QThread):
    results_signal = pyqtSignal(list, str)

    def __init__(self, query: str, limit: int = 15):
        super().__init__()
        self.query = query.strip()
        self.limit = int(limit)

    def run(self):
        try:
            from urllib.parse import quote
            q = quote(self.query or "gguf")
            url = f"https://huggingface.co/api/models?search={q}&limit={self.limit}&sort=downloads&direction=-1"
            req = urllib.request.Request(url, headers={"User-Agent": "LLM_Setup_Tool/1.1.5"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            items = []
            for row in (data if isinstance(data, list) else []):
                if not isinstance(row, dict):
                    continue
                items.append({
                    "id": str(row.get("id") or row.get("modelId") or ""),
                    "downloads": int(row.get("downloads") or 0),
                    "likes": int(row.get("likes") or 0),
                    "pipeline_tag": str(row.get("pipeline_tag") or "text-generation"),
                })
            self.results_signal.emit(items, "")
        except Exception as exc:
            self.results_signal.emit([], str(exc))


class NgrokWorker(QThread):
    finished_signal = pyqtSignal(dict)

    def __init__(self, manager: NgrokTunnelManager, action: str, port: int = 8080, domain: str = ""):
        super().__init__()
        self.manager = manager
        self.action = action
        self.port = int(port)
        self.domain = domain

    def run(self):
        if self.action == "stop":
            res = self.manager.stop()
            res["action"] = "stop"
        elif self.action == "retarget":
            res = self.manager.retarget(self.port, domain=self.domain, timeout_secs=10)
            res["action"] = "retarget"
        else:
            res = self.manager.start(self.port, domain=self.domain, timeout_secs=12)
            res["action"] = "start"
        self.finished_signal.emit(res)

class ContextComboBox(QComboBox):
    """Dropdown selector capped dynamically by the model's declared max context (up to 1M)."""

    def __init__(self, default_ctx: int = 8192, parent=None):
        super().__init__(parent)
        self._default_ctx = int(default_ctx)
        self._max_ctx = 1_048_576
        self.setMinimumWidth(122)
        self.set_max_context(self._max_ctx, preferred_ctx=self._default_ctx)

    def set_max_context(self, max_ctx: int, preferred_ctx: Optional[int] = None) -> None:
        prev = preferred_ctx if preferred_ctx is not None else self.current_tokens(self._default_ctx)
        self._max_ctx = max(4096, min(1_048_576, int(max_ctx or 131072)))
        options = build_context_options(self._max_ctx)

        self.blockSignals(True)
        try:
            self.clear()
            for val in options:
                self.addItem(format_context_label(val), val)
            self.setToolTip(f"模型宣稱最大上下文：{format_context_label(self._max_ctx)}（上限 1M）")
            self._select_nearest(prev)
        finally:
            self.blockSignals(False)

    def _select_nearest(self, target: int) -> None:
        if self.count() == 0:
            return
        best_idx = 0
        for i in range(self.count()):
            val = int(self.itemData(i) or 0)
            if val == target:
                self.setCurrentIndex(i)
                return
            if val <= target:
                best_idx = i
        self.setCurrentIndex(best_idx)

    def current_tokens(self, fallback: Optional[int] = None) -> int:
        data = self.currentData()
        if isinstance(data, int) and data > 0:
            return data
        return fallback if fallback is not None else self._default_ctx

    def text(self) -> str:
        return str(self.current_tokens())

    def setText(self, value: str) -> None:
        raw = str(value).strip()
        if raw.isdigit():
            target = int(raw)
            self.blockSignals(True)
            try:
                self._select_nearest(target)
            finally:
                self.blockSignals(False)


class MidnightDashboardWindow(QMainWindow):
    def get_llama_server_path(self):
        candidates = [
            APP_ROOT / "llama-server.exe",
            Path.cwd() / "llama-server.exe",
            Path("llama-server.exe").resolve()
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return str(APP_ROOT / "llama-server.exe")

    def __init__(self):
        super().__init__()
        self.setWindowTitle("LLM_SetUp Tool [AI Director Studio v1.1.5]")
        self.resize(1260, 920)
        self.setMinimumSize(440, 340)
        self.setWindowIcon(create_app_icon())

        self.server_thread = None
        self.strata_thread = None
        self.basalt_thread = None
        self.managed_process = None
        self.running_pid = None
        self.active_backend = None
        self.mcp_process = None
        self._mcp_stopping: bool = False
        self._closing: bool = False
        self.mcp_port = 8765
        self.active_port = 8080
        self.compaction_proxy: Optional[CompactionProxyServer] = None
        self._pending_proxy_spec: Optional[tuple[int, int, int]] = None
        self.cfg = load_settings()
        self.ngrok_manager = NgrokTunnelManager()
        self._stop_worker = None
        self._ngrok_worker = None
        self._strata_update_worker = None
        self._llama_update_worker = None
        self._hf_worker = None

        self.is_compact_mode = False
        self.is_calc_frozen = False

        self.current_models_dir = resolve_models_root(self.cfg, DEFAULT_MODELS_DIR)
        if self.current_models_dir == DEFAULT_MODELS_DIR and not self.current_models_dir.exists():
            self.current_models_dir.mkdir(parents=True, exist_ok=True)

        self.init_ui()
        self.start_telemetry()
        self.refresh_models()
        if self.cfg.get("start_mode", "model") != "mcp":
            self.check_and_adopt_running_engine()
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QTimer.singleShot(350, self._auto_start_mcp_on_boot)

    def _auto_start_mcp_on_boot(self):
        if self._closing:
            return
        self.ensure_mcp_running(wait_ready_s=2.0)

    def showEvent(self, event):
        super().showEvent(event)
        enable_windows_dark_titlebar(int(self.winId()))

    def make_card(self):
        card = QFrame()
        card.setObjectName("DashboardCard")
        return card

    def init_ui(self):
        central = QWidget()
        central.setObjectName("CentralWidget")
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 頂部導航
        header = QFrame()
        header.setObjectName("HeaderCard")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(28, 14, 28, 14)

        # 🛡️ 掛載至 self.title_widget 以供懸浮模式動態隱藏
        self.title_widget = QWidget()
        t_box = QHBoxLayout(self.title_widget)
        t_box.setContentsMargins(0, 0, 0, 0)
        logo = QLabel("⚡ LLM_SetUp tool")
        logo.setStyleSheet("font-size: 17px; font-weight: 900; color: #FFFFFF; letter-spacing: 1px;")
        ver = QLabel("v1.1.5 ARTIFACT")
        ver.setStyleSheet("background-color: #231938; color: #C084FC; border: 1px solid #7E22CE; border-radius: 6px; padding: 3px 8px; font-size: 10px; font-weight: bold;")
        t_box.addWidget(logo)
        t_box.addSpacing(10)
        t_box.addWidget(ver)
        h_layout.addWidget(self.title_widget)

        h_layout.addStretch()

        self.btn_toggle_view = QPushButton("📌 簡約視窗")
        self.btn_toggle_view.setObjectName("CompactBtn")
        self.btn_toggle_view.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_view.clicked.connect(self.toggle_view_mode)
        h_layout.addWidget(self.btn_toggle_view)
        h_layout.addSpacing(14)

        self.badge_llama = QLabel("LLAMA: OFFLINE")
        self.badge_llama.setObjectName("PillBadge")
        self.badge_strata = QLabel("STRATA: OFFLINE")
        self.badge_strata.setObjectName("PillBadge")
        self.badge_basalt = QLabel("BASALT: OFFLINE")
        self.badge_basalt.setObjectName("PillBadge")
        self.badge_guard = QLabel("GUARD: IDLE")
        self.badge_guard.setObjectName("PillBadge")
        h_layout.addWidget(self.badge_llama)
        h_layout.addSpacing(8)
        h_layout.addWidget(self.badge_strata)
        h_layout.addSpacing(8)
        h_layout.addWidget(self.badge_basalt)
        h_layout.addSpacing(8)
        h_layout.addWidget(self.badge_guard)
        main_layout.addWidget(header)

        # 核心區域：左側導覽 Bar + 右側 5 頁 QStackedWidget
        shell_row = QHBoxLayout()
        shell_row.setContentsMargins(0, 0, 0, 0)
        shell_row.setSpacing(0)

        self.sidebar_frame = QFrame()
        self.sidebar_frame.setObjectName("SidebarFrame")
        self.sidebar_frame.setFixedWidth(148)
        sb_layout = QVBoxLayout(self.sidebar_frame)
        sb_layout.setContentsMargins(10, 14, 10, 14)
        sb_layout.setSpacing(6)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons = []
        nav_specs = [
            ("🏠  主頁", 0),
            ("📦  模型 (HF)", 1),
            ("▶  執行", 2),
            ("⏰  定時任務", 3),
            ("⚙️  設定", 4),
        ]
        for label, idx in nav_specs:
            btn = QPushButton(label)
            btn.setObjectName("SidebarNavBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, page_idx=idx: self.switch_main_page(page_idx))
            self.nav_group.addButton(btn, idx)
            self.nav_buttons.append(btn)
            sb_layout.addWidget(btn)
        sb_layout.addStretch()

        shell_row.addWidget(self.sidebar_frame)

        self.page_stack = QStackedWidget()
        shell_row.addWidget(self.page_stack, stretch=1)

        # Page 0: 主頁
        self.page_home = self._build_home_page()
        self.page_stack.addWidget(self.page_home)

        # Page 1: 模型 (連接 HuggingFace)
        self.page_models = self._build_models_page()
        self.page_stack.addWidget(self.page_models)

        # Page 2: 執行 (現有完整控制台)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(16, 12, 18, 10)
        body_layout.setSpacing(10)

        self.upper_box = QHBoxLayout()
        self.upper_box.setSpacing(14)

        # 1. 左欄：硬體核心監控 (黃金寬度 366px：儀表與磁碟文字皆不裁切、無多餘死白)
        self.col_left_widget = QWidget()
        self.col_left_widget.setFixedWidth(366)
        col_left = QVBoxLayout(self.col_left_widget)
        col_left.setContentsMargins(0, 0, 0, 0)
        col_left.setSpacing(10)

        card_ram = self.make_card()
        ram_l = QVBoxLayout(card_ram)
        ram_l.setContentsMargins(16, 10, 16, 12)
        lbl_ram_title = QLabel()
        lbl_ram_title.setText(
            "<div style='line-height: 100%; margin: 0px; padding: 0px;'>"
            "<span style='font-size: 12px; font-weight: bold; color: #E2E8F0; letter-spacing: 0.5px;'>SYSTEM CORE & MEMORY</span><br>"
            "<span style='font-size: 10px; color: #717B9E; line-height: 130%;'>中央處理器負載與實體記憶體水缸蓄量</span>"
            "</div>"
        )
        ram_l.addWidget(lbl_ram_title)
        ram_l.addSpacing(8)

        core_box = QHBoxLayout()
        core_box.setContentsMargins(8, 0, 8, 0)
        self.ring_cpu = RingMeter(title="CPU LOAD", start_color="#00F5D4", end_color="#7928CA", size=108)
        self.thermo_cpu = ThermoMeter(width=32, height=108, device_type="cpu")
        self.tank_ram = RamTankMeter(title="RAM TANK", width=124, height=108)
        core_box.addWidget(self.ring_cpu)
        core_box.addSpacing(4)
        core_box.addWidget(self.thermo_cpu)
        core_box.addStretch()
        core_box.addWidget(self.tank_ram)
        ram_l.addLayout(core_box)
        col_left.addWidget(card_ram)

        self.card_disk = self.make_card()
        disk_l = QVBoxLayout(self.card_disk)
        disk_l.setContentsMargins(14, 8, 14, 8)
        disk_l.setSpacing(4)
        disk_head = QHBoxLayout()
        lbl_disk_title = QLabel("LOCAL STORAGE POOL")
        lbl_disk_title.setStyleSheet("font-size: 11px; font-weight: bold; color: #E2E8F0; letter-spacing: 0.5px;")
        btn_more = QPushButton("更多...")
        btn_more.setObjectName("MoreBtn")
        disk_head.addWidget(lbl_disk_title)
        disk_head.addStretch()
        disk_head.addWidget(btn_more)
        disk_l.addLayout(disk_head)

        self.disk_tiles_box = QHBoxLayout()
        self.disk_tiles_box.setSpacing(6)
        self.disk_c = DiskTile("C:")
        self.disk_d = DiskTile("D:")
        self.disk_e = DiskTile("E:")
        self.disk_tiles_box.addWidget(self.disk_c)
        self.disk_tiles_box.addWidget(self.disk_d)
        self.disk_tiles_box.addWidget(self.disk_e)
        disk_l.addLayout(self.disk_tiles_box)
        col_left.addWidget(self.card_disk)

        card_gpus = self.make_card()
        gpu_l = QVBoxLayout(card_gpus)
        gpu_l.setContentsMargins(14, 10, 14, 12)
        lbl_gpu_title = QLabel()
        lbl_gpu_title.setText(
            "<div style='line-height: 100%; margin: 0px; padding: 0px;'>"
            "<span style='font-size: 12px; font-weight: bold; color: #E2E8F0; letter-spacing: 0.5px;'>GPU ACCELERATION</span><br>"
            "<span style='font-size: 10px; color: #717B9E; line-height: 130%;'>硬體加速核心顯存佔用與即時溫度監控</span>"
            "</div>"
        )
        gpu_l.addWidget(lbl_gpu_title)
        gpu_l.addSpacing(8)

        gpu_meter_box = QHBoxLayout()
        gpu_meter_box.setContentsMargins(6, 0, 6, 0)
        self.ring_gpu0 = RingMeter(title="RTX 5060 Ti", start_color="#00F5D4", end_color="#0077B6", size=106)
        self.thermo_gpu0 = ThermoMeter(width=30, height=106, device_type="gpu0")
        self.ring_gpu1 = RingMeter(title="RTX 3060", start_color="#C084FC", end_color="#FF007F", size=106)
        self.thermo_gpu1 = ThermoMeter(width=30, height=106, device_type="gpu1")

        gpu_meter_box.addWidget(self.ring_gpu0)
        gpu_meter_box.addSpacing(2)
        gpu_meter_box.addWidget(self.thermo_gpu0)
        gpu_meter_box.addStretch()
        gpu_meter_box.addWidget(self.ring_gpu1)
        gpu_meter_box.addSpacing(2)
        gpu_meter_box.addWidget(self.thermo_gpu1)
        gpu_l.addLayout(gpu_meter_box)
        col_left.addWidget(card_gpus)

        self.upper_box.addWidget(self.col_left_widget, stretch=0)

        # 2. 中欄：顯存耗損計算
        self.col_mid_widget = QWidget()
        col_mid = QVBoxLayout(self.col_mid_widget)
        col_mid.setContentsMargins(0, 0, 0, 0)
        card_hub = self.make_card()
        hub_l = QVBoxLayout(card_hub)
        hub_l.setContentsMargins(20, 16, 20, 16)
        hub_l.setSpacing(10)

        head_calc = QHBoxLayout()
        lbl_hub_title = QLabel("VRAM CONSUMPTION ANALYZER")
        lbl_hub_title.setStyleSheet("color: #E2E8F0; font-size: 13px; font-weight: bold; letter-spacing: 0.5px;")
        self.lbl_calc_status = QLabel("● AUTO AUDITING")
        self.lbl_calc_status.setStyleSheet("color: #00F5D4; font-size: 10px; font-weight: bold;")
        head_calc.addWidget(lbl_hub_title)
        head_calc.addStretch()
        head_calc.addWidget(self.lbl_calc_status)

        title_box_c = QWidget()
        tbc_l = QVBoxLayout(title_box_c)
        tbc_l.setContentsMargins(0, 0, 0, 0)
        tbc_l.addLayout(head_calc)
        lbl_c_sub = QLabel("模型權重、量化條件與 KV Cache 顯存動態試算過程")
        lbl_c_sub.setStyleSheet("color: #717B9E; font-size: 11px; line-height: 140%;")
        tbc_l.addWidget(lbl_c_sub)
        hub_l.addWidget(title_box_c)

        self.txt_calc_log = QTextEdit()
        self.txt_calc_log.setObjectName("CalcLog")
        self.txt_calc_log.setReadOnly(True)
        hub_l.addWidget(self.txt_calc_log, stretch=1)

        net_box = QFrame()
        self.net_box = net_box
        net_box.setStyleSheet("QFrame { background-color: #090A12; border: 1px solid #1E2338; border-radius: 10px; padding: 10px; }")
        nb_l = QVBoxLayout(net_box)
        nb_l.setSpacing(8)

        nb_head = QHBoxLayout()
        nb_title = QLabel("⚡ 網路穿透與安全憑證配置 (即時自動保存)")
        nb_title.setStyleSheet("color: #00F5D4; font-size: 11px; font-weight: bold; letter-spacing: 0.5px;")
        self.lbl_ngrok_status = QLabel("● ngrok OFFLINE")
        self.lbl_ngrok_status.setStyleSheet("color: #717B9E; font-size: 10px; font-weight: bold;")
        self.chk_compaction_proxy = QCheckBox("🧠 AI 壓縮代理")
        self.chk_compaction_proxy.setChecked(bool(self.cfg.get("enable_compaction_proxy", True)))
        self.chk_compaction_proxy.setStyleSheet("QCheckBox { color: #C084FC; font-weight: bold; font-size: 10px; }")
        self.chk_compaction_proxy.setToolTip("在 Localhost 前端與推論引擎間掛載透明 AI 摘要壓縮代理 (觸發門檻 75% Context)")
        self.chk_compaction_proxy.stateChanged.connect(self.on_compaction_proxy_changed)
        nb_head.addWidget(nb_title)
        nb_head.addStretch()
        nb_head.addWidget(self.chk_compaction_proxy)
        nb_head.addSpacing(8)
        nb_head.addWidget(self.lbl_ngrok_status)
        nb_l.addLayout(nb_head)

        row_net = QHBoxLayout()
        self.btn_open_local = QPushButton("🌐 Localhost :8080")
        self.btn_open_local.setObjectName("LinkBtn")
        self.btn_open_local.clicked.connect(self.open_current_localhost)
        
        self.edit_ngrok = QLineEdit()
        self.edit_ngrok.setPlaceholderText("輸入專屬 ngrok 網域 (例如: my-ai.ngrok-free.app)...")
        self.edit_ngrok.setText(self.cfg.get("ngrok_domain", ""))
        self.edit_ngrok.textChanged.connect(self.on_ngrok_changed)

        self.btn_ngrok = QPushButton("🌐 啟動 ngrok")
        self.btn_ngrok.setObjectName("SubPillBtn")
        self.btn_ngrok.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ngrok.clicked.connect(self.toggle_ngrok)

        row_net.addWidget(self.btn_open_local)
        row_net.addWidget(self.edit_ngrok, stretch=1)
        row_net.addWidget(self.btn_ngrok)
        nb_l.addLayout(row_net)

        row_key = QHBoxLayout()
        lbl_k = QLabel("🔑 管理員金鑰:")
        lbl_k.setStyleSheet("color: #A0ABC0; font-size: 11px; font-weight: bold;")
        
        self.edit_key = QLineEdit()
        self.edit_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_key.setText(self.cfg.get("admin_secret_key", ""))
        self.edit_key.textChanged.connect(self.on_key_changed)
        self.edit_key.setStyleSheet("QLineEdit { background: #0D0F1A; border: 1px solid #232742; border-radius: 6px; color: #FF007F; font-family: Consolas, monospace; font-weight: bold; padding: 5px 8px; } QLineEdit:focus { border: 1px solid #FF007F; }")

        self.btn_toggle_eye = QPushButton("👁️ 顯示")
        self.btn_toggle_eye.setObjectName("SubPillBtn")
        self.btn_toggle_eye.setFixedWidth(70)
        self.btn_toggle_eye.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_eye.clicked.connect(self.toggle_key_visibility)

        self.btn_copy_key = QPushButton("📋 複製")
        self.btn_copy_key.setObjectName("SubPillBtn")
        self.btn_copy_key.setFixedWidth(65)
        self.btn_copy_key.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_key.clicked.connect(self.copy_key_to_clipboard)

        row_key.addWidget(lbl_k)
        row_key.addWidget(self.edit_key, stretch=1)
        row_key.addWidget(self.btn_toggle_eye)
        row_key.addWidget(self.btn_copy_key)
        nb_l.addLayout(row_key)

        hub_l.addWidget(net_box)
        col_mid.addWidget(card_hub)
        self.upper_box.addWidget(self.col_mid_widget, stretch=4)

        # 3. 右欄：即時日誌終端
        self.col_right_widget = QWidget()
        col_right = QVBoxLayout(self.col_right_widget)
        col_right.setContentsMargins(0, 0, 0, 0)
        card_log = self.make_card()
        cl_l = QVBoxLayout(card_log)
        cl_l.setContentsMargins(18, 14, 18, 16)

        log_head = QHBoxLayout()
        lbl_cl = QLabel("EVENT STREAM LOG")
        lbl_cl.setStyleSheet("color: #E2E8F0; font-size: 13px; font-weight: bold; letter-spacing: 0.5px;")
        lbl_live = QLabel("● STREAMING")
        lbl_live.setStyleSheet("color: #00F5D4; font-size: 10px; font-weight: bold;")
        log_head.addWidget(lbl_cl)
        log_head.addStretch()
        log_head.addWidget(lbl_live)

        title_box_l = QWidget()
        tbl_l = QVBoxLayout(title_box_l)
        tbl_l.setContentsMargins(0, 0, 0, 0)
        tbl_l.addLayout(log_head)
        lbl_log_sub = QLabel("神經分析節點、推論日誌與 Device 注入事件串流")
        lbl_log_sub.setStyleSheet("color: #717B9E; font-size: 11px; line-height: 140%;")
        tbl_l.addWidget(lbl_log_sub)
        cl_l.addWidget(title_box_l)
        cl_l.addSpacing(3)

        self.txt_log = QTextEdit()
        self.txt_log.setObjectName("TerminalLog")
        self.txt_log.setReadOnly(True)
        cl_l.addWidget(self.txt_log)
        self.txt_log.document().setMaximumBlockCount(1500)
        self.card_log = card_log
        col_right.addWidget(card_log, 1)

        self.upper_box.addWidget(self.col_right_widget, stretch=3)
        body_layout.addLayout(self.upper_box, stretch=1)

        # 4. 下方雙後端管線條 (llama.cpp / Strata)
        self.card_watch = self.make_card()
        cw_outer = QVBoxLayout(self.card_watch)
        cw_outer.setContentsMargins(14, 8, 14, 10)
        cw_outer.setSpacing(4)

        self.backend_tabs = QTabWidget()
        self.backend_tabs.setObjectName("BackendTabs")

        # --- Tab 0: llama.cpp ---
        tab_llama = QWidget()
        cw_outer_llama = QVBoxLayout(tab_llama)
        cw_outer_llama.setContentsMargins(6, 6, 6, 4)
        cw_outer_llama.setSpacing(6)

        cw_l = QHBoxLayout()
        cw_l.setSpacing(10)

        title_box_w = QLabel()
        title_box_w.setText(
            "<div style='line-height: 125%; margin: 0px; padding: 0px;'>"
            "<span style='font-size: 13px; font-weight: bold; color: #E2E8F0; letter-spacing: 0.5px;'>WATCH FOLDER PIPELINE</span><br>"
            "<span style='font-size: 11px; font-weight: bold; color: #00F5D4;'>掛載自選模型倉庫 ➔</span>"
            "</div>"
        )
        cw_l.addWidget(title_box_w)

        self.combo_models = QComboBox()
        self.combo_models.setMinimumWidth(300)
        self.combo_models.currentIndexChanged.connect(self._save_last_model)
        self.combo_models.currentIndexChanged.connect(self.on_model_selected)
        cw_l.addWidget(self.combo_models, stretch=3)

        btn_choose_dir = QPushButton("選擇模型目錄")
        btn_choose_dir.setObjectName("SubPillBtn")
        btn_choose_dir.clicked.connect(self.choose_models_folder)
        self.btn_choose_dir = btn_choose_dir
        cw_l.addWidget(btn_choose_dir)

        self.btn_llama_update = QPushButton("🔄 檢查更新")
        self.btn_llama_update.setObjectName("SubPillBtn")
        self.btn_llama_update.setToolTip("從 ggml-org/llama.cpp GitHub Releases 檢查並更新本機 CUDA 13 版引擎")
        self.btn_llama_update.clicked.connect(self.update_llama_cli)
        cw_l.addWidget(self.btn_llama_update)

        self.btn_toggle = QPushButton("🚀 啟動模型")
        self.btn_toggle.setObjectName("PillBtn")
        self.btn_toggle.clicked.connect(self.toggle_engine)
        cw_l.addWidget(self.btn_toggle)
        cw_outer_llama.addLayout(cw_l)

        cw_l2 = QHBoxLayout()
        cw_l2.setSpacing(10)

        lbl_lslot = QLabel("n-slot:")
        lbl_lslot.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        cw_l2.addWidget(lbl_lslot)

        self.spin_llama_nslot = QSpinBox()
        self.spin_llama_nslot.setRange(1, 64)
        self.spin_llama_nslot.setFixedWidth(88)
        self.spin_llama_nslot.setValue(max(1, min(64, int(self.cfg.get("llama_n_slot", 1) or 1))))
        self.spin_llama_nslot.valueChanged.connect(self.on_llama_params_changed)
        cw_l2.addWidget(self.spin_llama_nslot)

        lbl_lkv = QLabel("KV Cache:")
        lbl_lkv.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        cw_l2.addWidget(lbl_lkv)

        self.combo_llama_kv = QComboBox()
        self.combo_llama_kv.setFixedWidth(92)
        self.combo_llama_kv.addItems(["q8_0", "fp16", "q4_0"])
        lkv_saved = str(self.cfg.get("llama_kv_type", "q8_0")).lower()
        lkv_idx = self.combo_llama_kv.findText(lkv_saved)
        if lkv_idx >= 0:
            self.combo_llama_kv.setCurrentIndex(lkv_idx)
        self.combo_llama_kv.currentIndexChanged.connect(self.on_llama_params_changed)
        cw_l2.addWidget(self.combo_llama_kv)

        lbl_ctx_tag = QLabel("Context (總Token):")
        lbl_ctx_tag.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        cw_l2.addWidget(lbl_ctx_tag)

        self.edit_ctx = ContextComboBox(default_ctx=8192)
        self.edit_ctx.currentIndexChanged.connect(self.recalculate_vram_audit)
        cw_l2.addWidget(self.edit_ctx)

        self.lbl_rec_ctx = QLabel("推薦大小: 8192")
        self.lbl_rec_ctx.setStyleSheet("color: #FBBF24; font-weight: bold; font-size: 11px;")
        cw_l2.addWidget(self.lbl_rec_ctx)

        self.chk_reasoning = QCheckBox("🧠 深度思考")
        self.chk_reasoning.hide()
        self.chk_reasoning.setChecked(False)
        self.chk_reasoning.setStyleSheet("QCheckBox { color: #00F5D4; font-weight: bold; font-size: 11px; }")
        cw_l2.addWidget(self.chk_reasoning)

        self._detected_ple_expr: str = ""
        self.chk_ple_offload = QCheckBox("⚡ PLE/N-gram 放 RAM (-ot)")
        self.chk_ple_offload.hide()
        self.chk_ple_offload.setChecked(False)
        self.chk_ple_offload.setStyleSheet("QCheckBox { color: #00F5D4; font-weight: bold; font-size: 11px; }")
        cw_l2.addWidget(self.chk_ple_offload)

        cw_l2.addStretch()
        cw_outer_llama.addLayout(cw_l2)

        self.backend_tabs.addTab(tab_llama, "llama.cpp (GGUF)")

        # --- Tab 1: Strata ---
        tab_strata = QWidget()
        st_outer = QVBoxLayout(tab_strata)
        st_outer.setContentsMargins(6, 6, 6, 4)
        st_outer.setSpacing(6)

        st_row1 = QHBoxLayout()
        st_row1.setSpacing(10)

        title_box_strata = QLabel()
        title_box_strata.setText(
            "<div style='line-height: 125%; margin: 0px; padding: 0px;'>"
            "<span style='font-size: 13px; font-weight: bold; color: #E2E8F0; letter-spacing: 0.5px;'>STRATA HEADLESS CLI</span><br>"
            "<span style='font-size: 11px; font-weight: bold; color: #C084FC;'>共用模型庫 · 無頭併發 ➔</span>"
            "</div>"
        )
        st_row1.addWidget(title_box_strata)

        self.combo_strata_models = QComboBox()
        self.combo_strata_models.setMinimumWidth(300)
        self.combo_strata_models.currentIndexChanged.connect(self.on_strata_model_selected)
        st_row1.addWidget(self.combo_strata_models, stretch=3)

        self.btn_strata_choose_dir = QPushButton("選擇模型目錄")
        self.btn_strata_choose_dir.setObjectName("SubPillBtn")
        self.btn_strata_choose_dir.clicked.connect(self.choose_models_folder)
        st_row1.addWidget(self.btn_strata_choose_dir)

        self.btn_strata_update = QPushButton("🔄 檢查更新")
        self.btn_strata_update.setObjectName("SubPillBtn")
        self.btn_strata_update.setToolTip("從 Niko 官方源執行 strata.cmd update --yes 更新本機 Strata")
        self.btn_strata_update.clicked.connect(self.update_strata_cli)
        st_row1.addWidget(self.btn_strata_update)

        self.lbl_strata_status = QLabel("● STRATA OFFLINE")
        self.lbl_strata_status.setStyleSheet("color: #8C9BAE; font-size: 11px; font-weight: bold;")
        st_row1.addWidget(self.lbl_strata_status)

        self.btn_strata_toggle = QPushButton("🚀 啟動 Strata")
        self.btn_strata_toggle.setObjectName("PillBtn")
        self.btn_strata_toggle.clicked.connect(self.toggle_strata_engine)
        st_row1.addWidget(self.btn_strata_toggle)
        st_outer.addLayout(st_row1)

        st_row2 = QHBoxLayout()
        st_row2.setSpacing(10)

        lbl_nslot = QLabel("n-slot (並發):")
        lbl_nslot.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        st_row2.addWidget(lbl_nslot)

        self.spin_strata_nslot = QSpinBox()
        self.spin_strata_nslot.setRange(1, 1024)
        self.spin_strata_nslot.setFixedWidth(88)
        self.spin_strata_nslot.setValue(max(1, min(1024, int(self.cfg.get("strata_n_slot", 2) or 2))))
        self.spin_strata_nslot.valueChanged.connect(self.on_strata_params_changed)
        st_row2.addWidget(self.spin_strata_nslot)

        lbl_sctx = QLabel("Context:")
        lbl_sctx.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        st_row2.addWidget(lbl_sctx)

        self.edit_strata_ctx = ContextComboBox(default_ctx=int(self.cfg.get("strata_ctx_size", 32768) or 32768))
        self.edit_strata_ctx.currentIndexChanged.connect(self.on_strata_params_changed)
        st_row2.addWidget(self.edit_strata_ctx)

        lbl_sport = QLabel("Port:")
        lbl_sport.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        st_row2.addWidget(lbl_sport)

        self.edit_strata_port = QLineEdit(str(self.cfg.get("strata_port", 8095)))
        self.edit_strata_port.setFixedWidth(68)
        self.edit_strata_port.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.edit_strata_port.editingFinished.connect(self.on_strata_params_changed)
        st_row2.addWidget(self.edit_strata_port)

        lbl_skv = QLabel("KV Cache:")
        lbl_skv.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        st_row2.addWidget(lbl_skv)

        self.combo_strata_kv = QComboBox()
        self.combo_strata_kv.setFixedWidth(92)
        self.combo_strata_kv.addItems(["int8", "fp16", "fp8", "k8v4", "q4_0"])
        kv_saved = str(self.cfg.get("strata_kv_type", "int8")).lower()
        kv_idx = self.combo_strata_kv.findText(kv_saved)
        if kv_idx >= 0:
            self.combo_strata_kv.setCurrentIndex(kv_idx)
        self.combo_strata_kv.currentIndexChanged.connect(self.on_strata_params_changed)
        st_row2.addWidget(self.combo_strata_kv)

        self.chk_strata_offline = QCheckBox("離線 (--offline)")
        self.chk_strata_offline.setChecked(bool(self.cfg.get("strata_offline", False)))
        self.chk_strata_offline.setStyleSheet("QCheckBox { color: #00F5D4; font-weight: bold; font-size: 11px; }")
        self.chk_strata_offline.stateChanged.connect(self.on_strata_params_changed)
        st_row2.addWidget(self.chk_strata_offline)

        lbl_split = QLabel("Layer Split:")
        lbl_split.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        st_row2.addWidget(lbl_split)

        self.edit_strata_layer_split = QLineEdit(str(self.cfg.get("strata_layer_split", "auto")))
        self.edit_strata_layer_split.setFixedWidth(56)
        self.edit_strata_layer_split.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.edit_strata_layer_split.setToolTip("Strata 雙卡切分起始層 (例如 19 表示 0-18 層放副卡 3060，19-39 層放主卡；或填 auto)")
        self.edit_strata_layer_split.editingFinished.connect(self.on_strata_params_changed)
        st_row2.addWidget(self.edit_strata_layer_split)

        self.btn_strata_preset_solo = QPushButton("⚡ 單人極速")
        self.btn_strata_preset_solo.setObjectName("CompactBtn")
        self.btn_strata_preset_solo.setToolTip("一鍵套用：n-slot=1, KV=int8, Context=32768, Layer Split=auto")
        self.btn_strata_preset_solo.clicked.connect(lambda: self.apply_strata_preset("solo"))
        st_row2.addWidget(self.btn_strata_preset_solo)

        self.btn_strata_preset_multi = QPushButton("🤖 多Agent並發")
        self.btn_strata_preset_multi.setObjectName("CompactBtn")
        self.btn_strata_preset_multi.setToolTip("一鍵套用：n-slot=4, KV=k8v4, Context=65536, Layer Split=auto")
        self.btn_strata_preset_multi.clicked.connect(lambda: self.apply_strata_preset("multi"))
        st_row2.addWidget(self.btn_strata_preset_multi)

        self.lbl_strata_port = QLabel(f"端點: :{self.edit_strata_port.text().strip() or '8095'}")
        self.lbl_strata_port.setStyleSheet("color: #FBBF24; font-weight: bold; font-size: 11px;")
        st_row2.addWidget(self.lbl_strata_port)
        st_row2.addStretch()

        st_outer.addLayout(st_row2)

        self.backend_tabs.addTab(tab_strata, "Strata (Headless)")

        # --- Tab 2: MCP Server + Tools ---
        tab_mcp = QWidget()
        tab_mcp_l = QVBoxLayout(tab_mcp)
        tab_mcp_l.setContentsMargins(6, 4, 6, 2)
        tab_mcp_l.setSpacing(0)

        self.card_mcp = self.make_card()
        mcp_layout = QVBoxLayout(self.card_mcp)
        mcp_layout.setContentsMargins(10, 6, 10, 6)
        mcp_layout.setSpacing(4)

        mcp_bar = QHBoxLayout()
        mcp_bar.setSpacing(10)
        lbl_mcp_title = QLabel("MCP SERVER + TOOLS")
        lbl_mcp_title.setStyleSheet("font-size: 12px; font-weight: bold; color: #E2E8F0; letter-spacing: 0.5px;")
        mcp_bar.addWidget(lbl_mcp_title)

        self.combo_start_mode = QComboBox()
        self.combo_start_mode.addItem("完整模型模式", "model")
        self.combo_start_mode.addItem("僅 MCP Server + tools", "mcp")
        self.combo_start_mode.setCurrentIndex(1 if self.cfg.get("start_mode") == "mcp" else 0)
        self.combo_start_mode.currentIndexChanged.connect(self.change_start_mode)
        mcp_bar.addWidget(self.combo_start_mode)

        self.lbl_mcp_status = QLabel("● MCP OFFLINE")
        self.lbl_mcp_status.setStyleSheet("color: #717B9E; font-size: 10px; font-weight: bold;")
        mcp_bar.addWidget(self.lbl_mcp_status, 1)

        self.btn_mcp = QPushButton("啟動 MCP")
        self.btn_mcp.setObjectName("SubPillBtn")
        self.btn_mcp.clicked.connect(self.toggle_mcp)
        mcp_bar.addWidget(self.btn_mcp)
        mcp_layout.addLayout(mcp_bar)

        self.txt_mcp_tools = QTextEdit()
        self.txt_mcp_tools.setReadOnly(True)
        self.txt_mcp_tools.setMaximumHeight(60)
        self.txt_mcp_tools.setStyleSheet("font-size: 10px; background: #090A12; padding: 3px 6px;")
        self.txt_mcp_tools.setPlainText("10 個已註冊工具（服務未啟動） | 搜尋 · 網頁正文 · 股票 · 符號數學 · 線性規劃 · 硬體遙測 · 模型清單\n"
            "讀檔 · 寫檔 · PowerShell（沿用管理員金鑰驗證） | 外部服務與 API 可用性於呼叫時確認。")
        mcp_layout.addWidget(self.txt_mcp_tools)

        tab_mcp_l.addWidget(self.card_mcp)
        self.backend_tabs.addTab(tab_mcp, "MCP Server + Tools")

        # --- Tab 3: Basalt (Blackwell Only) ---
        tab_basalt = QWidget()
        bs_outer = QVBoxLayout(tab_basalt)
        bs_outer.setContentsMargins(6, 6, 6, 4)
        bs_outer.setSpacing(6)

        bs_row1 = QHBoxLayout()
        bs_row1.setSpacing(10)

        title_box_basalt = QLabel()
        title_box_basalt.setText(
            "<div style='line-height: 125%; margin: 0px; padding: 0px;'>"
            "<span style='font-size: 13px; font-weight: bold; color: #E2E8F0; letter-spacing: 0.5px;'>BASALT ENGINE</span><br>"
            "<span style='font-size: 11px; font-weight: bold; color: #F59E0B;'>僅限 Blackwell (sm_120) ➔</span>"
            "</div>"
        )
        bs_row1.addWidget(title_box_basalt)

        self.combo_basalt_models = QComboBox()
        self.combo_basalt_models.setMinimumWidth(300)
        bs_row1.addWidget(self.combo_basalt_models, stretch=3)

        self.btn_basalt_choose_dir = QPushButton("選擇模型目錄")
        self.btn_basalt_choose_dir.setObjectName("SubPillBtn")
        self.btn_basalt_choose_dir.clicked.connect(self.choose_models_folder)
        bs_row1.addWidget(self.btn_basalt_choose_dir)

        self.lbl_basalt_status = QLabel("● BASALT OFFLINE")
        self.lbl_basalt_status.setStyleSheet("color: #8C9BAE; font-size: 11px; font-weight: bold;")
        bs_row1.addWidget(self.lbl_basalt_status)

        self.btn_basalt_toggle = QPushButton("🚀 啟動 Basalt")
        self.btn_basalt_toggle.setObjectName("PillBtn")
        self.btn_basalt_toggle.clicked.connect(self.toggle_basalt_engine)
        bs_row1.addWidget(self.btn_basalt_toggle)
        bs_outer.addLayout(bs_row1)

        bs_row2 = QHBoxLayout()
        bs_row2.setSpacing(10)
        lbl_bport = QLabel("Port:")
        lbl_bport.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 11px;")
        bs_row2.addWidget(lbl_bport)

        self.edit_basalt_port = QLineEdit(str(self.cfg.get("basalt_port", 8080)))
        self.edit_basalt_port.setFixedWidth(68)
        self.edit_basalt_port.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bs_row2.addWidget(self.edit_basalt_port)

        lbl_bnote = QLabel("⚠️ 僅支援 NVIDIA Blackwell (sm_120+)，啟動時將自動檢查並排除非 Blackwell 顯卡")
        lbl_bnote.setStyleSheet("color: #FBBF24; font-weight: bold; font-size: 11px;")
        bs_row2.addWidget(lbl_bnote)
        bs_row2.addStretch()
        bs_outer.addLayout(bs_row2)

        self.backend_tabs.addTab(tab_basalt, "Basalt (Blackwell)")

        if self.cfg.get("active_backend") == "strata":
            self.backend_tabs.setCurrentIndex(1)
        elif self.cfg.get("active_backend") == "basalt":
            self.backend_tabs.setCurrentIndex(3)
        self.backend_tabs.currentChanged.connect(self.on_backend_tab_changed)

        cw_outer.addWidget(self.backend_tabs)
        body_layout.addWidget(self.card_watch)
        self.page_stack.addWidget(body)

        # Page 3: 定時 AI Agent 任務 (預留框)
        self.page_schedule = self._build_schedule_page()
        self.page_stack.addWidget(self.page_schedule)

        # Page 4: Settings
        self.page_settings = self._build_settings_page()
        self.page_stack.addWidget(self.page_settings)

        # 預設停在「執行」頁面 (index 2) 保持原控制台開機體驗
        self.switch_main_page(2)

        main_layout.addLayout(shell_row, stretch=1)

        # 底部署名
        footer = QFrame()
        footer.setStyleSheet("background-color: #090A12; border-top: 1px solid #161828; padding: 6px;")
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(28, 6, 28, 6)

        foot_left = QLabel("LLM_SETUP STUDIO  |  NEURAL INGESTION & AUTO-DEPLOY")
        foot_left.setStyleSheet("color: #555E7A; font-size: 10px; font-weight: bold; letter-spacing: 0.8px;")
        foot_right = QLabel("Developed by Pan Bo-Han (潘柏翰)")
        foot_right.setStyleSheet("color: #8C9BAE; font-size: 11px; font-weight: bold;")
        f_layout.addWidget(foot_left)
        f_layout.addStretch()
        f_layout.addWidget(foot_right)
        main_layout.addWidget(footer)

        self.append_log("⚡ [系統核心] 完全體工作站已就緒。")
        self.apply_start_mode()

    def switch_main_page(self, idx: int):
        if hasattr(self, "page_stack"):
            self.page_stack.setCurrentIndex(int(idx))
        if hasattr(self, "nav_buttons") and 0 <= int(idx) < len(self.nav_buttons):
            self.nav_buttons[int(idx)].setChecked(True)
        if int(idx) == 0:
            self._refresh_home_summary()

    def _get_home_status_snapshot(self) -> Dict[str, Any]:
        tab_idx = self.backend_tabs.currentIndex() if hasattr(self, "backend_tabs") else 0
        active_name = ""
        active_gb = 0.0
        backend_label = "llama.cpp (GGUF)"
        if tab_idx == 1 and hasattr(self, "combo_strata_models"):
            backend_label = "Strata (Headless)"
            d = self.combo_strata_models.currentData()
            if isinstance(d, dict):
                active_name = str(d.get("name") or "")
                active_gb = float(d.get("size_gb") or 0.0)
        elif tab_idx == 3 and hasattr(self, "combo_basalt_models"):
            backend_label = "Basalt (Blackwell)"
            d = self.combo_basalt_models.currentData()
            if isinstance(d, dict):
                active_name = str(d.get("name") or "")
                active_gb = float(d.get("size_gb") or 0.0)
        elif hasattr(self, "combo_models"):
            d = self.combo_models.currentData()
            if isinstance(d, Path) and d.exists():
                active_name = d.name
                active_gb = d.stat().st_size / (1024 ** 3)
        mcp_online = bool(self.mcp_process and self.mcp_process.state() == QProcess.ProcessState.Running)
        return {
            "active_model_name": active_name,
            "active_model_gb": active_gb,
            "backend_label": backend_label,
            "mcp_online": mcp_online,
            "mcp_port": int(getattr(self, "mcp_port", 8765) or 8765),
        }

    def _home_download_model(self, repo_id: str, filename: str):
        self.switch_main_page(1)
        if hasattr(self, "models_center"):
            self.models_center.switch_sub_tab(2)
            self.models_center.start_background_download(repo_id, [filename])

    def _build_home_page(self) -> QWidget:
        self.home_page = HomePageWidget(
            get_models_dir=lambda: self.current_models_dir,
            get_hardware_snapshot=self._get_hw_snapshot_for_models,
            get_status_snapshot=self._get_home_status_snapshot,
            on_switch_page=self.switch_main_page,
            on_switch_models_tab=lambda idx: self.models_center.switch_sub_tab(idx) if hasattr(self, "models_center") else None,
            on_switch_run_backend=lambda idx: self.backend_tabs.setCurrentIndex(idx) if hasattr(self, "backend_tabs") else None,
            on_choose_models_dir=self.choose_models_folder,
            on_execute_installed=self._execute_installed_model,
            on_download_model=self._home_download_model,
            parent=self,
        )
        return self.home_page

    def _refresh_home_summary(self):
        if hasattr(self, "home_page"):
            self.home_page.refresh_overview()

    def _get_hw_snapshot_for_models(self):
        gpus = get_nvidia_gpus()
        mem = psutil.virtual_memory()
        total_ram = round(mem.total / (1024 ** 3), 1)
        avail_ram = round(mem.available / (1024 ** 3), 1)
        return gpus, total_ram, avail_ram

    def _get_hf_token(self) -> str:
        return str(self.cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()

    def _set_hf_token(self, token: str):
        self.cfg["hf_token"] = token.strip()
        save_settings(self.cfg)

    def _execute_installed_model(self, engine: str, payload: Any):
        self.switch_main_page(2)
        if not hasattr(self, "backend_tabs"):
            return
        if engine == "llama":
            self.backend_tabs.setCurrentIndex(0)
            target_path = Path(payload)
            for i in range(self.combo_models.count()):
                data = self.combo_models.itemData(i)
                if isinstance(data, Path) and data.resolve() == target_path.resolve():
                    self.combo_models.setCurrentIndex(i)
                    break
        elif engine == "strata":
            self.backend_tabs.setCurrentIndex(1)
            target_name = payload.get("name") if isinstance(payload, dict) else str(payload)
            for i in range(self.combo_strata_models.count()):
                data = self.combo_strata_models.itemData(i)
                if isinstance(data, dict) and data.get("name") == target_name:
                    self.combo_strata_models.setCurrentIndex(i)
                    break
        elif engine == "basalt":
            self.backend_tabs.setCurrentIndex(3)
            target_path = str(payload.get("path")) if isinstance(payload, dict) else str(payload)
            for i in range(self.combo_basalt_models.count()):
                data = self.combo_basalt_models.itemData(i)
                if isinstance(data, dict) and str(data.get("path")) == target_path:
                    self.combo_basalt_models.setCurrentIndex(i)
                    break

    def _build_models_page(self) -> QWidget:
        self.models_center = ModelsCenterWidget(
            get_models_dir=lambda: self.current_models_dir,
            get_hardware_snapshot=self._get_hw_snapshot_for_models,
            on_choose_models_dir=self.choose_models_folder,
            on_execute_installed=self._execute_installed_model,
            on_log=self.append_log,
            on_refresh_models=self.refresh_models,
            get_hf_token=self._get_hf_token,
            set_hf_token=self._set_hf_token,
            parent=self,
        )
        return self.models_center

    def _get_local_endpoint_for_schedule(self) -> tuple[str, str]:
        port = int(getattr(self, "active_port", 8080) or 8080)
        return f"http://127.0.0.1:{port}", "local-model"

    def _ensure_local_model_running_for_schedule(self) -> bool:
        llama_running = bool(self.server_thread and self.server_thread.isRunning())
        strata_running = bool(self.strata_thread and self.strata_thread.isRunning())
        basalt_running = bool(self.basalt_thread and self.basalt_thread.isRunning())
        if llama_running or strata_running or basalt_running or self.running_pid:
            return False
        if hasattr(self, "combo_models") and isinstance(self.combo_models.currentData(), Path):
            self.toggle_server()
            return True
        return False

    def _stop_auto_started_model_for_schedule(self):
        if self.server_thread and self.server_thread.isRunning():
            self.toggle_server()

    def _build_schedule_page(self) -> QWidget:
        self.schedule_page = SchedulePageWidget(
            get_local_endpoint=self._get_local_endpoint_for_schedule,
            ensure_local_model_running=self._ensure_local_model_running_for_schedule,
            stop_auto_started_model=self._stop_auto_started_model_for_schedule,
            on_log=self.append_log,
            parent=self,
        )
        return self.schedule_page

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        card = self.make_card()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(22, 20, 22, 20)
        cl.setSpacing(12)

        title = QLabel("⚙️ 系統設定 (Settings)")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #FFFFFF;")
        cl.addWidget(title)

        def _add_row(label_text: str, widget: QWidget):
            r = QHBoxLayout()
            lbl = QLabel(label_text)
            lbl.setFixedWidth(180)
            lbl.setStyleSheet("color: #A0AEC0; font-weight: bold; font-size: 12px;")
            r.addWidget(lbl)
            r.addWidget(widget, stretch=1)
            cl.addLayout(r)

        self.edit_set_models_dir = QLineEdit(str(self.current_models_dir))
        _add_row("共用模型庫資料夾：", self.edit_set_models_dir)

        self.edit_set_strata_cli = QLineEdit(str(self.cfg.get("strata_cli_path") or find_strata_cli() or ""))
        _add_row("Strata CLI 路徑：", self.edit_set_strata_cli)

        self.edit_set_basalt_cli = QLineEdit(str(self.cfg.get("basalt_cli_path") or find_basalt_cli() or ""))
        _add_row("Basalt CLI 路徑：", self.edit_set_basalt_cli)

        pri_val, sec_val = self._get_vram_reserves()
        self.spin_set_pri_reserve = QSpinBox()
        self.spin_set_pri_reserve.setRange(1024, 8192)
        self.spin_set_pri_reserve.setValue(pri_val)
        _add_row("主 GPU 保留顯存 (MiB)：", self.spin_set_pri_reserve)

        self.spin_set_sec_reserve = QSpinBox()
        self.spin_set_sec_reserve.setRange(0, 512)
        self.spin_set_sec_reserve.setValue(sec_val)
        _add_row("副 GPU 保留顯存 (MiB)：", self.spin_set_sec_reserve)

        hf_tok_row = QWidget()
        hf_tok_l = QHBoxLayout(hf_tok_row)
        hf_tok_l.setContentsMargins(0, 0, 0, 0)
        hf_tok_l.setSpacing(8)
        self.edit_set_hf_token = QLineEdit(self._get_hf_token())
        self.edit_set_hf_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_set_hf_token.setPlaceholderText("hf_xxxxxxxxxxxxxxxxxxxxxxxxx（填入可加速下載與存取授權模型）")
        btn_show_hf_tok = QPushButton("👁 顯示")
        btn_show_hf_tok.setObjectName("SubPillBtn")
        btn_show_hf_tok.setCheckable(True)
        btn_show_hf_tok.toggled.connect(
            lambda checked: self.edit_set_hf_token.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        hf_tok_l.addWidget(self.edit_set_hf_token, stretch=1)
        hf_tok_l.addWidget(btn_show_hf_tok)
        _add_row("HuggingFace Token：", hf_tok_row)

        btn_save = QPushButton("💾 儲存設定")
        btn_save.setObjectName("PillBtn")
        btn_save.clicked.connect(self.save_general_settings_page)
        row_btn = QHBoxLayout()
        row_btn.addStretch()
        row_btn.addWidget(btn_save)
        cl.addLayout(row_btn)
        cl.addStretch()

        layout.addWidget(card, stretch=1)
        return page

    def save_general_settings_page(self):
        mdir = self.edit_set_models_dir.text().strip()
        if mdir:
            self.cfg["custom_models_dir"] = mdir
            self.current_models_dir = Path(mdir)
        if self.edit_set_strata_cli.text().strip():
            self.cfg["strata_cli_path"] = self.edit_set_strata_cli.text().strip()
        if self.edit_set_basalt_cli.text().strip():
            self.cfg["basalt_cli_path"] = self.edit_set_basalt_cli.text().strip()
        self.cfg["strata_primary_reserve_mb"] = max(1024, int(self.spin_set_pri_reserve.value()))
        self.cfg["strata_secondary_reserve_mb"] = max(0, min(512, int(self.spin_set_sec_reserve.value())))
        if hasattr(self, "edit_set_hf_token"):
            hf_tok = self.edit_set_hf_token.text().strip()
            self.cfg["hf_token"] = hf_tok
            if hf_tok:
                os.environ["HF_TOKEN"] = hf_tok
            if hasattr(self, "models_center") and hasattr(self.models_center, "edit_hf_token"):
                self.models_center.edit_hf_token.setText(hf_tok)
        save_settings(self.cfg)
        self.refresh_models()
        self.append_log("💾 [Settings] 系統設定已儲存並套用。")

    def apply_start_mode(self):
        only_mcp = self.combo_start_mode.currentData() == "mcp"
        stopping = bool(self._stop_worker is not None and self._stop_worker.isRunning())
        self.btn_toggle.setEnabled((not only_mcp) and (not stopping))
        if hasattr(self, "btn_strata_toggle"):
            self.btn_strata_toggle.setEnabled((not only_mcp) and (not stopping))
            self.btn_strata_toggle.setToolTip("僅 MCP 模式不載入模型" if only_mcp else "")
        self.btn_mcp.setEnabled(True)
        self.btn_toggle.setToolTip("僅 MCP 模式不載入模型" if only_mcp else "")

    def change_start_mode(self):
        llama_running = bool(self.server_thread and self.server_thread.isRunning())
        strata_running = bool(self.strata_thread and self.strata_thread.isRunning())
        if llama_running or strata_running:
            self.append_log("請先關閉模型，再切換啟動模式。")
            self.combo_start_mode.blockSignals(True)
            self.combo_start_mode.setCurrentIndex(0)
            self.combo_start_mode.blockSignals(False)
            return
        self.cfg["start_mode"] = self.combo_start_mode.currentData()
        save_settings(self.cfg)
        self.apply_start_mode()
        self.append_log("啟動模式已儲存；僅 MCP 模式請按「啟動 MCP」，不會載入模型。")

    def _wait_mcp_tcp_ready(self, proc: QProcess, port: int, wait_ready_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, float(wait_ready_s))
        while True:
            if self._closing or self._mcp_stopping or proc is not self.mcp_process:
                return False
            if proc.state() == QProcess.ProcessState.NotRunning:
                return False
            try:
                with socket.create_connection(("127.0.0.1", int(port)), timeout=0.15):
                    return True
            except OSError:
                pass
            if time.monotonic() >= deadline:
                return False
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
            time.sleep(0.05)

    def _abort_mcp_process(self, proc: QProcess) -> None:
        if self.mcp_process is proc:
            if proc.state() != QProcess.ProcessState.NotRunning:
                proc.terminate()
                if not proc.waitForFinished(500):
                    proc.kill()
                    proc.waitForFinished(1000)
            self.mcp_stopped(process=proc)

    def ensure_mcp_running(self, wait_ready_s: float = 3.0) -> Optional[str]:
        if self._closing:
            return None

        if self.mcp_process is not None and self._mcp_stopping:
            old_proc = self.mcp_process
            old_proc.waitForFinished(500)
            if old_proc.state() != QProcess.ProcessState.NotRunning:
                old_proc.kill()
                old_proc.waitForFinished(1000)
            self._mcp_stopping = False
            if self.mcp_process is old_proc:
                self.mcp_process = None
            if self._closing:
                return None

        if self.mcp_process is not None and self.mcp_process.state() != QProcess.ProcessState.NotRunning and not self._mcp_stopping:
            proc = self.mcp_process
            if wait_ready_s > 0:
                self._wait_mcp_tcp_ready(proc, self.mcp_port, wait_ready_s)
            if self._closing or self._mcp_stopping:
                self._abort_mcp_process(proc)
                return None
            if self.mcp_process is not proc:
                return None
            if proc.state() != QProcess.ProcessState.NotRunning:
                return f"http://127.0.0.1:{self.mcp_port}/mcp"

        if getattr(sys, "frozen", False):
            self.append_log("⚠️ 目前 EXE 尚未重打包 MCP 啟動入口；請由 Python 原始碼執行。")
            return None

        self._mcp_stopping = False
        self.mcp_port = find_available_port(8765)
        proc = QProcess(self)
        self.mcp_process = proc
        proc.setWorkingDirectory(str(PROJECT_ROOT))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self.read_mcp_output)
        proc.finished.connect(self.mcp_stopped)
        proc.errorOccurred.connect(self._on_mcp_error)
        self.lbl_mcp_status.setText("● MCP STARTING")
        self.btn_mcp.setText("停止 MCP")
        self.btn_mcp.setEnabled(True)
        proc.start(sys.executable, ["-u", "-m", "tools.mcp_server", "--http", "--port", str(self.mcp_port)])

        if not proc.waitForStarted(2000):
            self.append_log(f"❌ [MCP] 無法啟動本地 MCP Server：{proc.errorString()}")
            self.mcp_stopped(process=proc)
            return None

        if self._closing or self._mcp_stopping:
            self._abort_mcp_process(proc)
            return None
        if self.mcp_process is not proc:
            return None

        ready = self._wait_mcp_tcp_ready(proc, self.mcp_port, wait_ready_s)
        if self._closing or self._mcp_stopping:
            self._abort_mcp_process(proc)
            return None
        if self.mcp_process is not proc:
            return None
        if proc.state() == QProcess.ProcessState.NotRunning:
            self.append_log("❌ [MCP] 本地 MCP Server 啟動後提前結束。")
            self.mcp_stopped(process=proc)
            return None

        url = f"http://127.0.0.1:{self.mcp_port}/mcp"
        if ready:
            self.append_log(f"🧩 [MCP] 本地 MCP Server 已自動就緒 ({url})")
        else:
            self.append_log(f"🧩 [MCP] 本地 MCP Server 啟動中 ({url})")
        return url

    def toggle_mcp(self):
        if self.mcp_process and self.mcp_process.state() != QProcess.ProcessState.NotRunning:
            if self._mcp_stopping:
                return
            process = self.mcp_process
            self._mcp_stopping = True
            self.btn_mcp.setEnabled(False)
            self.lbl_mcp_status.setText("● MCP STOPPING")
            process.terminate()
            # Windows console processes do not respond to QProcess.terminate().
            QTimer.singleShot(
                1500,
                lambda p=process: p.kill()
                if p is self.mcp_process and p.state() != QProcess.ProcessState.NotRunning
                else None,
            )
            return
        self.ensure_mcp_running()

    def _on_mcp_error(self, _error=None):
        self.mcp_stopped(process=self.sender())

    def read_mcp_output(self):
        proc = self.sender()
        if proc is None:
            proc = self.mcp_process
        if proc is None or (self.mcp_process is not None and proc is not self.mcp_process):
            return
        output = bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in output.splitlines():
            self.append_log("[MCP] " + line)
        if "Uvicorn running on" in output:
            self.lbl_mcp_status.setText(f"● 127.0.0.1:{self.mcp_port}/mcp · 10 tools")
            self.lbl_mcp_status.setToolTip(f"http://127.0.0.1:{self.mcp_port}/mcp")
            self.txt_mcp_tools.setPlainText(self.txt_mcp_tools.toPlainText().replace("服務未啟動", "服務運行中"))

    def mcp_stopped(self, *args, process=None):
        sender = process if process is not None else self.sender()
        if sender is not None and self.mcp_process is not None and sender is not self.mcp_process:
            return
        self._mcp_stopping = False
        self.mcp_process = None
        self.lbl_mcp_status.setText("● MCP OFFLINE")
        self.lbl_mcp_status.setToolTip("")
        self.btn_mcp.setText("啟動 MCP")
        self.btn_mcp.setEnabled(True)
        self.txt_mcp_tools.setPlainText(self.txt_mcp_tools.toPlainText().replace("服務運行中", "服務未啟動"))

    def toggle_view_mode(self):
        """🛡️ 雙頁面切換：極簡純硬體懸浮邊欄 vs 完整三欄控制台"""
        self.is_compact_mode = not self.is_compact_mode
        if self.is_compact_mode:
            # 隱藏側邊欄、標題標籤、中間欄、右側欄、磁碟區與下方控制條
            if hasattr(self, "page_stack"):
                self.page_stack.setCurrentIndex(2)
            if hasattr(self, "sidebar_frame"):
                self.sidebar_frame.hide()
            self.title_widget.hide()
            self.col_mid_widget.hide()
            self.col_right_widget.hide()
            self.card_disk.hide()
            self.card_watch.hide()
            
            self.btn_toggle_view.setText("🖥️ 完整控制台")
            self.setMinimumSize(480, 520)
            self.resize(480, 520)
            self.append_log("📌 [GUI] 切換至極簡純雙卡與 RAM 懸浮邊欄。")
        else:
            # 復原所有元件
            if hasattr(self, "sidebar_frame"):
                self.sidebar_frame.show()
            self.title_widget.show()
            self.col_mid_widget.show()
            self.col_right_widget.show()
            self.card_disk.show()
            self.card_watch.show()
            
            self.btn_toggle_view.setText("📌 簡約視窗")
            self.setMinimumSize(1100, 840)
            self.resize(1260, 920)
            self.append_log("🖥️ [GUI] 已恢復完整三欄控制台。")

    def toggle_key_visibility(self):
        if self.edit_key.echoMode() == QLineEdit.EchoMode.Password:
            self.edit_key.setEchoMode(QLineEdit.EchoMode.Normal)
            self.btn_toggle_eye.setText("🕶️ 隱藏")
        else:
            self.edit_key.setEchoMode(QLineEdit.EchoMode.Password)
            self.btn_toggle_eye.setText("👁️ 顯示")

    def copy_key_to_clipboard(self):
        QApplication.clipboard().setText(self.edit_key.text())
        self.btn_copy_key.setText("✅ 已複製")
        QTimer.singleShot(1500, lambda: self.btn_copy_key.setText("📋 複製"))

    def append_log(self, text):
        ts = datetime.now().strftime("%H:%M:%S")
        clean = text.strip()
        if "🚀" in clean or "啟動" in clean or "成功" in clean or "🎉" in clean:
            styled = f"<span style='color:#00F5D4; font-weight:bold;'>{clean}</span>"
        elif "❌" in clean or "異常" in clean or "失敗" in clean:
            styled = f"<span style='color:#FF007F; font-weight:bold;'>{clean}</span>"
        elif "🛡" in clean or "推薦" in clean or "🔌" in clean:
            styled = f"<span style='color:#FBBF24; font-weight:bold;'>{clean}</span>"
        else:
            styled = f"<span style='color:#A0AEC0;'>{clean}</span>"

        html_line = f"<div style='margin-bottom: 2px;'><span style='color:#555E7A;'>[{ts}]</span> {styled}</div>"
        self.txt_log.append(html_line)

        doc = self.txt_log.document()
        if doc.blockCount() > 200:
            cursor = QTextCursor(doc.findBlockByNumber(0))
            cursor.select(QTextCursor.SelectionType.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()

        self.txt_log.moveCursor(QTextCursor.MoveOperation.End)

    def choose_models_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "選擇共用模型庫根目錄", str(self.current_models_dir))
        if folder:
            self.current_models_dir = Path(folder).resolve()
            self.cfg["custom_models_dir"] = str(self.current_models_dir)
            save_settings(self.cfg)
            self.append_log(f"📁 共用模型庫根目錄切換為: {self.current_models_dir}")
            self.refresh_models()

    def refresh_models(self):
        self.combo_models.blockSignals(True)
        self.combo_models.clear()
        if not self.current_models_dir.exists():
            self.combo_models.addItem(f"❌ 目錄不存在 ({self.current_models_dir.name})", None)
            self.combo_models.blockSignals(False)
            self.refresh_strata_models()
            self.recalculate_vram_audit()
            return

        models = scan_llama_models(self.current_models_dir)
        if not models:
            self.combo_models.addItem(f"❌ 查無 .gguf 模型 ({self.current_models_dir.name})", None)
            self.lbl_rec_ctx.setText("推薦大小: 4096")
            self.edit_ctx.setText("4096")
        else:
            for m in models:
                sz = round(m.stat().st_size / (1024**3), 1)
                self.combo_models.addItem(f"{m.name} ({sz} GB)", m)
            self.append_log(f"📁 已在 [{self.current_models_dir.name}] 掃描載入 {len(models)} 個本地 GGUF 模型。")
        self.combo_models.blockSignals(False)

        if models and not self._restore_last_model():
            self.on_model_selected(0)

        self.refresh_strata_models()
        self.refresh_basalt_models()
        self.recalculate_vram_audit()
        if hasattr(self, "models_center"):
            self.models_center.refresh_installed()
            self.models_center.refresh_recommended()

    def refresh_basalt_models(self):
        if not hasattr(self, "combo_basalt_models"):
            return
        self.combo_basalt_models.blockSignals(True)
        self.combo_basalt_models.clear()
        if not self.current_models_dir.exists():
            self.combo_basalt_models.addItem(f"❌ 目錄不存在 ({self.current_models_dir.name})", None)
            self.combo_basalt_models.blockSignals(False)
            return
        basalt_models = scan_basalt_models(self.current_models_dir)
        if not basalt_models:
            self.combo_basalt_models.addItem(f"❌ 查無 .basalt 模型 ({self.current_models_dir.name})", None)
        else:
            for entry in basalt_models:
                self.combo_basalt_models.addItem(f"{entry['name']} ({entry['size_gb']} GB)", entry)
            self.append_log(f"🧱 [Basalt] 已於共用目錄載入 {len(basalt_models)} 個 Basalt 模型。")
        self.combo_basalt_models.blockSignals(False)

    def refresh_strata_models(self):
        if not hasattr(self, "combo_strata_models"):
            return
        self.combo_strata_models.blockSignals(True)
        self.combo_strata_models.clear()
        if not self.current_models_dir.exists():
            self.combo_strata_models.addItem(f"❌ 目錄不存在 ({self.current_models_dir.name})", None)
            self.combo_strata_models.blockSignals(False)
            return

        strata_models = scan_strata_models(self.current_models_dir)
        if not strata_models:
            self.combo_strata_models.addItem(f"❌ 查無 Strata 模型目錄 ({self.current_models_dir.name})", None)
            self.combo_strata_models.blockSignals(False)
            return

        for entry in strata_models:
            suffix = "" if entry.get("launchable") else " ⚠️ 未封裝"
            self.combo_strata_models.addItem(f"{entry['name']} ({entry['size_gb']} GB){suffix}", entry)

        saved_strata = str(self.cfg.get("strata_last_model") or "").strip()
        if saved_strata:
            for i in range(self.combo_strata_models.count()):
                data = self.combo_strata_models.itemData(i)
                if isinstance(data, dict) and (data.get("name") == saved_strata or data.get("id") == saved_strata):
                    self.combo_strata_models.setCurrentIndex(i)
                    break

        self.combo_strata_models.blockSignals(False)
        cur_strata = self.combo_strata_models.currentData()
        if isinstance(cur_strata, dict) and hasattr(self, "edit_strata_ctx"):
            self.edit_strata_ctx.set_max_context(detect_strata_max_context(cur_strata))
        self.append_log(f"🟣 已在 [{self.current_models_dir.name}] 掃描載入 {len(strata_models)} 個 Strata 模型目錄。")

    def on_model_selected(self, index):
        model_path = self.combo_models.currentData()
        if isinstance(model_path, Path) and model_path.exists():
            gpus = get_nvidia_gpus()
            tot_vram = sum(g["total_gb"] for g in gpus) if gpus else 0.0
            sz_gb = model_path.stat().st_size / (1024**3)
            ple_info = detect_gguf_ple_ngram_tensors(model_path)
            self._detected_ple_expr = str(ple_info.get("override_tensor") or "")
            eff_sz_gb = sz_gb * 0.68 if ple_info.get("has_ple_ngram") else sz_gb
            rec = get_recommended_context_size(eff_sz_gb, tot_vram)
            max_ctx = detect_llama_max_context(model_path)
            self.edit_ctx.set_max_context(max_ctx, preferred_ctx=rec)
            self.lbl_rec_ctx.setText(f"推薦: {self.edit_ctx.text()} (上限 {format_context_label(max_ctx)})")
            if hasattr(self, "chk_ple_offload"):
                if ple_info.get("has_ple_ngram"):
                    self.chk_ple_offload.setToolTip(
                        f"偵測到 {ple_info['matched_count']} 個 PLE/N-gram 張量，勾選後自動將其鎖入系統 RAM (-ot {self._detected_ple_expr})"
                    )
                    self.chk_ple_offload.setChecked(True)
                    self.chk_ple_offload.show()
                else:
                    self.chk_ple_offload.setChecked(False)
                    self.chk_ple_offload.hide()
            self.recalculate_vram_audit()

    def on_strata_model_selected(self, index):
        entry = self.combo_strata_models.currentData() if hasattr(self, "combo_strata_models") else None
        if isinstance(entry, dict):
            max_ctx = detect_strata_max_context(entry)
            if hasattr(self, "edit_strata_ctx"):
                self.edit_strata_ctx.set_max_context(max_ctx)
            if entry.get("name"):
                self.cfg["strata_last_model"] = entry["name"]
                save_settings(self.cfg)
        self.recalculate_vram_audit()

    def save_strata_settings(self):
        if not hasattr(self, "spin_strata_nslot"):
            return
        n_slot = max(1, min(1024, int(self.spin_strata_nslot.value())))
        ctx_raw = self.edit_strata_ctx.text().strip()
        ctx_size = int(ctx_raw) if ctx_raw.isdigit() and int(ctx_raw) >= 512 else 32768
        port_raw = self.edit_strata_port.text().strip()
        port_val = int(port_raw) if port_raw.isdigit() and 1 <= int(port_raw) <= 65535 else 8095
        kv_type = self.combo_strata_kv.currentText().strip() or "int8"
        offline = bool(self.chk_strata_offline.isChecked())
        layer_split = (
            self.edit_strata_layer_split.text().strip() or "auto"
            if hasattr(self, "edit_strata_layer_split")
            else "auto"
        )

        self.cfg["strata_n_slot"] = n_slot
        self.cfg["strata_ctx_size"] = ctx_size
        self.cfg["strata_port"] = port_val
        self.cfg["strata_kv_type"] = kv_type
        self.cfg["strata_offline"] = offline
        self.cfg["strata_layer_split"] = layer_split

        entry = self.combo_strata_models.currentData()
        if isinstance(entry, dict) and entry.get("name"):
            self.cfg["strata_last_model"] = entry["name"]

        save_settings(self.cfg)
        if not (self.strata_thread and self.strata_thread.isRunning()):
            self.lbl_strata_port.setText(f"端點: :{port_val}")

    def on_strata_params_changed(self, *args):
        self.save_strata_settings()
        self.recalculate_vram_audit()

    def apply_strata_preset(self, preset: str):
        if not hasattr(self, "spin_strata_nslot"):
            return
        if preset == "solo":
            n_slot, kv, ctx, split_val = 1, "int8", "32768", "auto"
            msg = "⚡ [Strata 預設] 已切換為「單人極速」(n-slot=1, int8, 32K, auto)"
        else:
            n_slot, kv, ctx, split_val = 4, "k8v4", "65536", "auto"
            msg = "🤖 [Strata 預設] 已切換為「多 Agent 並發」(n-slot=4, k8v4, 64K, auto)"
        self.spin_strata_nslot.blockSignals(True)
        self.combo_strata_kv.blockSignals(True)
        try:
            self.spin_strata_nslot.setValue(n_slot)
            idx = self.combo_strata_kv.findText(kv)
            if idx >= 0:
                self.combo_strata_kv.setCurrentIndex(idx)
            self.edit_strata_ctx.setText(ctx)
            if hasattr(self, "edit_strata_layer_split"):
                self.edit_strata_layer_split.setText(split_val)
        finally:
            self.spin_strata_nslot.blockSignals(False)
            self.combo_strata_kv.blockSignals(False)
        self.save_strata_settings()
        self.recalculate_vram_audit()
        self.append_log(msg)

    def on_llama_params_changed(self, *args):
        if hasattr(self, "spin_llama_nslot"):
            self.cfg["llama_n_slot"] = max(1, min(64, int(self.spin_llama_nslot.value())))
        if hasattr(self, "combo_llama_kv"):
            self.cfg["llama_kv_type"] = self.combo_llama_kv.currentText().strip().lower() or "q8_0"
        save_settings(self.cfg)
        self.recalculate_vram_audit()

    def on_backend_tab_changed(self, index: int):
        if index in (0, 1):
            self.cfg["active_backend"] = "strata" if index == 1 else "llama.cpp"
            save_settings(self.cfg)
        self.recalculate_vram_audit()

    def _save_last_model(self):
        try:
            cfg = load_settings()
            txt = self.combo_models.currentText().split(" (")[0].strip()
            if txt and not txt.startswith("❌"):
                cfg["saved_last_model"] = txt
                save_settings(cfg)
        except Exception:
            pass

    def _restore_last_model(self) -> bool:
        try:
            cfg = load_settings()
            saved = cfg.get("saved_last_model", "")
            if saved and hasattr(self, "combo_models"):
                for i in range(self.combo_models.count()):
                    if saved in self.combo_models.itemText(i):
                        self.combo_models.setCurrentIndex(i)
                        self.on_model_selected(i)
                        return True
        except Exception:
            pass
        return False

    STATE_FILE = ENGINE_STATE_FILE

    def tag_write_state(self, pid, port, model_name, backend="llama.cpp", n_slot=1):
        write_engine_state(
            backend=backend,
            pid=pid,
            port=port,
            model_name=model_name,
            n_slot=n_slot,
            state_file=self.STATE_FILE,
        )

    def tag_clear_state(self):
        clear_engine_state(self.STATE_FILE)

    def check_and_adopt_running_engine(self):
        target_pid = None
        target_port = 8080
        target_backend = "llama.cpp"
        target_nslot = 1

        state_file = getattr(self, "STATE_FILE", ENGINE_STATE_FILE)
        if state_file.exists():
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
                chk_pid = data.get("pid")
                rec_backend = str(data.get("backend") or "").lower()
                if chk_pid and psutil.pid_exists(chk_pid):
                    p = psutil.Process(chk_pid)
                    pname = p.name().lower()
                    try:
                        cmdline = " ".join(p.cmdline()).lower()
                    except Exception:
                        cmdline = ""
                    if rec_backend == "strata":
                        if "strata" in pname or (("python" in pname or "cmd" in pname) and "strata" in cmdline):
                            target_pid = chk_pid
                            target_backend = "strata"
                            target_port = int(data.get("port", 8095))
                            target_nslot = int(data.get("n_slot", 2) or 2)
                    elif "llama" in pname:
                        target_pid = chk_pid
                        target_backend = "llama.cpp"
                        target_port = int(data.get("port", 8080))
                    elif "strata" in pname or (("python" in pname or "cmd" in pname) and "strata" in cmdline):
                        target_pid = chk_pid
                        target_backend = "strata"
                        target_port = int(data.get("port", 8095))
                        target_nslot = int(data.get("n_slot", 2) or 2)
            except Exception:
                pass

        if not target_pid:
            for p in psutil.process_iter(['pid', 'name']):
                try:
                    if p.info['name'] and 'llama-server' in p.info['name'].lower():
                        target_pid = p.info['pid']
                        target_backend = "llama.cpp"
                        break
                except Exception:
                    continue

        if target_pid:
            self.running_pid = target_pid
            self.active_backend = target_backend
            self.active_port = target_port
            if hasattr(self, "btn_open_local"):
                self.btn_open_local.setText(f"🌐 Localhost :{self.active_port}")

            if target_backend == "strata":
                if hasattr(self, "badge_strata"):
                    self.badge_strata.setText(f"STRATA: ONLINE (:{target_port})")
                    self.badge_strata.setStyleSheet("background-color: #122822; color: #52B788; border: 1px solid #2D6A4F; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
                if hasattr(self, "lbl_strata_status"):
                    self.lbl_strata_status.setText(f"● STRATA ONLINE (:{target_port}, n-slot={target_nslot})")
                    self.lbl_strata_status.setStyleSheet("color: #00F5D4; font-size: 11px; font-weight: bold;")
                if hasattr(self, "lbl_strata_port"):
                    self.lbl_strata_port.setText(f"端點: :{target_port}")
                if hasattr(self, "btn_strata_toggle"):
                    self.btn_strata_toggle.setText("⏹ 關閉 Strata")
                    self.btn_strata_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E11D48, stop:1 #BE123C); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
            else:
                if hasattr(self, "btn_toggle"):
                    self.btn_toggle.setText("⏹ 關閉模型")
                    self.btn_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E11D48, stop:1 #BE123C); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
                if hasattr(self, "badge_llama"):
                    self.badge_llama.setText(f"LLAMA: ONLINE (:{target_port})")
                    self.badge_llama.setStyleSheet("background-color: #122822; color: #52B788; border: 1px solid #2D6A4F; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")

            if hasattr(self, "append_log"):
                self.append_log(f"⚡ [實體指紋接盤] 成功鎖定運行中 {target_backend} 引擎 (PID: {target_pid}, Port: {target_port})")
            return True
        else:
            if hasattr(self, "tag_clear_state"):
                self.tag_clear_state()
            self.running_pid = None
            return False

    def _get_vram_reserves(self) -> tuple[int, int]:
        raw_pri = self.cfg.get("strata_primary_reserve_mb", 1024)
        raw_sec = self.cfg.get("strata_secondary_reserve_mb", 512)
        pri = 1024 if raw_pri is None else max(1024, int(raw_pri))
        sec = 512 if raw_sec is None else max(0, min(512, int(raw_sec)))
        return pri, sec

    def recalculate_vram_audit(self):
        if self.is_calc_frozen:
            return

        active_tab = self.backend_tabs.currentIndex() if hasattr(self, "backend_tabs") else 0
        gpus = get_nvidia_gpus()
        pri_reserve, sec_reserve = self._get_vram_reserves()

        audit_strata = (
            active_tab == 1
            or (active_tab == 2 and self.cfg.get("active_backend") == "strata")
        )
        if audit_strata and hasattr(self, "combo_strata_models"):
            entry = self.combo_strata_models.currentData()
            if not isinstance(entry, dict):
                self.txt_calc_log.setHtml(
                    "<span style='color:#FF758F;'>⚠️ 目前共用模型目錄下未檢測到可用的 Strata 模型目錄。<br>"
                    "請點選下方『選擇模型目錄』切換至包含 Strata pack / strata-*.json 的模型庫。</span>"
                )
                return

            ctx_raw = self.edit_strata_ctx.text().strip()
            ctx_size = int(ctx_raw) if ctx_raw.isdigit() and int(ctx_raw) >= 512 else 32768
            n_slot = max(1, int(self.spin_strata_nslot.value()))
            kv_type = self.combo_strata_kv.currentText().strip() or "int8"
            sz_gb = float(entry.get("size_gb") or 0.0)

            audit = estimate_vram_audit(
                "strata",
                sz_gb,
                ctx_size,
                gpus,
                n_slot=n_slot,
                kv_type=kv_type,
                primary_reserve_mb=pri_reserve,
                secondary_reserve_mb=sec_reserve,
            )
            gpu_lines = "".join(
                f"• GPU {a['index']} ({a['name']} · {'主卡/Slot1' if a['role']=='main' else '副卡'}): "
                f"總 {a['total_mb']} MiB | 預留 <b>{a['reserved_mb']} MiB</b> | 可用 {a['usable_mb']} MiB | 規劃配置 {a['allocated_mb']} MiB<br>"
                for a in audit["gpu_allocations"]
            ) or "• 未偵測到 NVIDIA GPU，將以 CPU / 模擬模式試算<br>"

            if audit["status"] == "green":
                safety_badge = "<span style='color:#00F5D4; font-weight:bold;'>【極度充裕 • 綠燈】</span> 主卡固定保留 ≥ 1.0 GB，多 Agent 並發餘裕充足。"
            elif audit["status"] == "yellow":
                safety_badge = "<span style='color:#FBBF24; font-weight:bold;'>【緊湊平衡 • 黃燈】</span> 顯存接近飽和，主卡仍守住 ≥ 1.0 GB 桌面預留底線。"
            else:
                safety_badge = "<span style='color:#FF758F; font-weight:bold;'>【顯存吃緊 / 需切層 • 紅燈】</span> 超出 GPU 可用顯存，Strata 將自動透過 Expert Cache 溢流至系統 RAM。"

            launch_note = "" if entry.get("launchable") else f"<br><span style='color:#FF758F;'>⚠️ 注意：{entry.get('issue')}</span>"
            html_content = f"""
            <div style='font-family: Consolas, monospace; line-height: 145%;'>
                <span style='color:#C084FC; font-weight:bold;'>[Strata 工額分析] 無頭多 Agent 並發試算</span><br>
                • 模型目錄: {entry['name']} ({entry.get('kind', 'strata')}){launch_note}<br>
                • 並發槽位 (n-slot): <span style='color:#00F5D4; font-weight:bold;'>{n_slot}</span> | KV Cache: <span style='color:#56D6C2;'>{kv_type}</span><br>
                • 磁碟/權重參考體積: <span style='color:#FFFFFF;'>{sz_gb:.2f} GB</span><br>
                <br>
                <span style='color:#C084FC; font-weight:bold;'>[R3 多卡預留配額] 主卡 ≥ 1024 MiB / 副卡 ≤ 512 MiB</span><br>
                {gpu_lines}
                <br>
                <span style='color:#C084FC; font-weight:bold;'>[算式分解] 顯存耗損動態試算</span><br>
                ┌ <b>模型權重基底</b> : {sz_gb:.2f} GB<br>
                ├ <b>KV Cache ({ctx_size} × {n_slot} slots, {kv_type})</b> : {audit['kv_cache_gb']:.2f} GB<br>
                ├ <b>Runtime 底噪</b> : {audit['runtime_overhead_gb']:.2f} GB<br>
                └─────────────────────────────────────────────<br>
                <b>總預估顯存需求</b> : <span style='color:#FBBF24; font-size:12px; font-weight:bold;'>{audit['total_estimate_gb']:.2f} GB</span><br>
                <b>R3 扣預留後總可用 VRAM</b> : {audit['total_usable_gb']:.2f} GB (實體 {audit['total_physical_gb']:.2f} GB)<br>
                <b>可用剩餘緩衝</b> : <span style='color:#00F5D4; font-size:12px; font-weight:bold;'>{audit['remaining_usable_gb']:.2f} GB</span><br>
                <br>
                {safety_badge}
            </div>
            """
            self.txt_calc_log.setHtml(html_content)
            return

        model_path = self.combo_models.currentData()
        if not isinstance(model_path, Path) or not model_path.exists():
            self.txt_calc_log.setHtml("<span style='color:#FF758F;'>⚠️ 目前目錄下未檢測到可用的 .gguf 模型檔案。<br>請點選下方『選擇模型目錄』載入模型。</span>")
            return

        tot_vram = sum(g["total_gb"] for g in gpus) if gpus else 0.0
        sz_gb = model_path.stat().st_size / (1024**3)
        ctx_val = self.edit_ctx.text().strip()
        ctx_size = int(ctx_val) if ctx_val.isdigit() and int(ctx_val) > 0 else 8192
        llama_nslot = max(1, int(self.spin_llama_nslot.value())) if hasattr(self, "spin_llama_nslot") else 1
        llama_kv = (self.combo_llama_kv.currentText().strip().lower() or "q8_0") if hasattr(self, "combo_llama_kv") else "q8_0"

        audit = estimate_vram_audit(
            "llama.cpp",
            sz_gb,
            ctx_size,
            gpus,
            n_slot=llama_nslot,
            kv_type=llama_kv,
            primary_reserve_mb=pri_reserve,
            secondary_reserve_mb=sec_reserve,
        )
        kv_cache_gb = audit["kv_cache_gb"]
        cuda_overhead = audit["runtime_overhead_gb"]
        total_estimate_gb = audit["total_estimate_gb"]
        remaining_vram = round(tot_vram - total_estimate_gb, 2)

        if remaining_vram >= 3.0:
            safety_badge = "<span style='color:#00F5D4; font-weight:bold;'>【極度充裕 • 綠燈】</span> 主卡固定保留 ≥ 1GB，保留顯存 ≥ 3GB，遊戲與桌面流暢。"
        elif remaining_vram >= 0.8:
            safety_badge = "<span style='color:#FBBF24; font-weight:bold;'>【緊湊平衡 • 黃燈】</span> 顯存處於甜點位，可正常推論，但重度 3D 遊戲時可能微幅搶佔。"
        else:
            safety_badge = "<span style='color:#FF758F; font-weight:bold;'>【超載危險 • 紅燈】</span> 預估顯存溢出！極易引發 CUDA OOM 閃退，建議調小 Context！"

        gpu_lines = "".join(
            f"• GPU {a['index']} ({a['name']}): 預留 <b>{a['reserved_mb']} MiB</b> | 可用 {a['usable_mb']} MiB<br>"
            for a in audit["gpu_allocations"]
        )

        html_content = f"""
        <div style='font-family: Consolas, monospace; line-height: 145%;'>
            <span style='color:#C084FC; font-weight:bold;'>[工額分析] 模型規格與量化條件</span><br>
            • 模型檔案: {model_path.name}<br>
            • 並發槽位 (n-slot): <span style='color:#00F5D4; font-weight:bold;'>{llama_nslot}</span> | KV Cache 模式: <span style='color:#56D6C2;'>{llama_kv}</span><br>
            • 權重體積: <span style='color:#FFFFFF;'>{sz_gb:.2f} GB</span><br>
            {gpu_lines}<br>
            <span style='color:#C084FC; font-weight:bold;'>[算式分解] 顯存耗損動態試算 (VRAM Budgeting)</span><br>
            ┌ <b>模型權重基底 (Model Base)</b> : {sz_gb:.2f} GB<br>
            ├ <b>KV Cache ({ctx_size} Tokens, 8-bit)</b> : {kv_cache_gb:.2f} GB<br>
            │  <i>(計算公式: 2 × 層數 × 頭數 × 維度 × {ctx_size} Tokens × 1 Byte)</i><br>
            ├ <b>CUDA 執行緒底噪 (Runtime Overhead)</b> : {cuda_overhead:.2f} GB<br>
            └─────────────────────────────────────────────<br>
            <b>總預估顯存開銷 (Total Allocated)</b> : <span style='color:#FBBF24; font-size:12px; font-weight:bold;'>{total_estimate_gb:.2f} GB</span><br>
            <b>本機總可用顯存 (Total Physical VRAM)</b> : {tot_vram:.1f} GB (扣預留後可用 {audit['total_usable_gb']:.2f} GB)<br>
            <b>推論後預估剩餘空間 (Free Buffer)</b> : <span style='color:#00F5D4; font-size:12px; font-weight:bold;'>{remaining_vram:.2f} GB</span><br>
            <br>
            <span style='color:#C084FC; font-weight:bold;'>[IE 系統調度與遊戲並行評斷]</span><br>
            {safety_badge}
        </div>
        """
        self.txt_calc_log.setHtml(html_content)

    def on_ngrok_changed(self, text):
        self.cfg["ngrok_domain"] = text.strip()
        save_settings(self.cfg)

    def on_key_changed(self, text):
        self.cfg["admin_secret_key"] = text.strip()
        save_settings(self.cfg)

    def open_current_localhost(self):
        url = f"http://127.0.0.1:{self.active_port}"
        self.append_log(f"🌐 開啟本機推論頁面: {url}")
        webbrowser.open(url)

    def start_telemetry(self):
        self.telemetry = TelemetryThread()
        self.telemetry.telemetry_signal.connect(self.update_telemetry)
        self.telemetry.start()

    def update_telemetry(self, cpu_p, cpu_t, ram_p, ram_v, g0_p, g0_v, g0_t, g1_p, g1_v, g1_t, disks):
        self.ring_cpu.set_data(cpu_p)
        self.thermo_cpu.set_temp(cpu_t)
        self.thermo_cpu.setToolTip(getattr(read_cpu_package_temperature, "status", "CPU Package: N/A"))
        self.tank_ram.set_data(ram_p, ram_v)
        
        self.ring_gpu0.set_data(g0_p, g0_v)
        self.thermo_gpu0.set_temp(g0_t)
        self.ring_gpu0.setToolTip("RTX 5060 Ti：顯存使用率（非 GPU 運算使用率）；N/A 表示無有效讀值")

        self.ring_gpu1.set_data(g1_p, g1_v)
        self.thermo_gpu1.set_temp(g1_t)
        self.ring_gpu1.setToolTip("RTX 3060：顯存使用率（非 GPU 運算使用率）；N/A 表示無有效讀值")

        for letter, tot, free, pct in disks:
            if letter == "C":
                self.disk_c.update_disk(tot, free, pct)
            elif letter == "D":
                self.disk_d.update_disk(tot, free, pct)
            elif letter == "E":
                self.disk_e.update_disk(tot, free, pct)

    def _extract_ngrok_hosts(self) -> list[str]:
        raw = (self.edit_ngrok.text() if hasattr(self, "edit_ngrok") else self.cfg.get("ngrok_domain", "")).strip()
        if not raw:
            return []
        if "://" in raw:
            host = urlparse(raw).hostname or ""
        else:
            host = raw.split("/")[0].split(":")[0].strip()
        return [host] if host else []

    def _active_mcp_http_url(self) -> Optional[str]:
        if self.mcp_process and self.mcp_process.state() != QProcess.ProcessState.NotRunning:
            return f"http://127.0.0.1:{self.mcp_port}/mcp"
        return None

    def toggle_ngrok(self):
        if self._ngrok_worker and self._ngrok_worker.isRunning():
            return
        domain = self.edit_ngrok.text().strip()
        if self.ngrok_manager.is_running:
            self.btn_ngrok.setEnabled(False)
            self.lbl_ngrok_status.setText("● ngrok STOPPING...")
            self._ngrok_worker = NgrokWorker(self.ngrok_manager, "stop")
        else:
            self.btn_ngrok.setEnabled(False)
            self.lbl_ngrok_status.setText(f"● ngrok CONNECTING (:{self.active_port})...")
            self._ngrok_worker = NgrokWorker(self.ngrok_manager, "start", port=self.active_port, domain=domain)
        self._ngrok_worker.finished_signal.connect(self._on_ngrok_finished)
        self._ngrok_worker.start()

    def _retarget_ngrok_if_running(self):
        if not self.ngrok_manager.is_running:
            return
        if self._ngrok_worker and self._ngrok_worker.isRunning():
            return
        domain = self.edit_ngrok.text().strip()
        self.btn_ngrok.setEnabled(False)
        self.lbl_ngrok_status.setText(f"● ngrok RETARGETING (:{self.active_port})...")
        self._ngrok_worker = NgrokWorker(self.ngrok_manager, "retarget", port=self.active_port, domain=domain)
        self._ngrok_worker.finished_signal.connect(self._on_ngrok_finished)
        self._ngrok_worker.start()

    def _on_ngrok_finished(self, res: dict):
        self.btn_ngrok.setEnabled(True)
        action = res.get("action")
        if action == "stop":
            self.btn_ngrok.setText("🌐 啟動 ngrok")
            self.lbl_ngrok_status.setText("● ngrok OFFLINE")
            self.lbl_ngrok_status.setStyleSheet("color: #717B9E; font-size: 10px; font-weight: bold;")
            self.append_log("🔌 ngrok 外網穿透通道已關閉。")
            return
        if res.get("ok"):
            pub = res.get("public_url") or (f"https://{res['domain']}" if res.get("domain") else f":{res.get('port')}")
            self.btn_ngrok.setText("⏹ 停止 ngrok")
            self.lbl_ngrok_status.setText(f"● ngrok :{res.get('port')} → {pub}")
            self.lbl_ngrok_status.setStyleSheet("color: #00F5D4; font-size: 10px; font-weight: bold;")
            self.append_log(f"🌐 [ngrok] 通道已綁定 localhost:{res.get('port')} (--host-header=rewrite) → {pub}")
        else:
            err = res.get("error") or "未知錯誤"
            self.btn_ngrok.setText("🌐 啟動 ngrok")
            self.lbl_ngrok_status.setText("● ngrok ERROR")
            self.lbl_ngrok_status.setStyleSheet("color: #FF007F; font-size: 10px; font-weight: bold;")
            self.append_log(f"❌ [ngrok] {err}")

    def _on_stop_worker_done(self, reason: str):
        worker = self._stop_worker
        self._stop_worker = None
        if worker is not None and worker.isRunning():
            worker.wait(500)
        if reason == "switch_to_strata":
            self._stop_compaction_proxy()
            self.server_thread = None
            self.running_pid = None
            self.active_backend = None
            self._reset_llama_ui_offline()
            self._launch_strata_server()
        elif reason == "switch_to_llama":
            self._stop_compaction_proxy()
            self.strata_thread = None
            self.running_pid = None
            self.active_backend = None
            self._reset_strata_ui_offline()
            self._launch_llama_server()
        elif reason == "stop_llama":
            self._stop_compaction_proxy()
            self.server_thread = None
            self.running_pid = None
            if self.active_backend == "llama.cpp":
                self.active_backend = None
            self._reset_llama_ui_offline()
        elif reason == "stop_strata":
            self._stop_compaction_proxy()
            self.strata_thread = None
            self.running_pid = None
            if self.active_backend == "strata":
                self.active_backend = None
            self._reset_strata_ui_offline()
        elif reason == "switch_to_basalt":
            self._stop_compaction_proxy()
            self.server_thread = None
            self.strata_thread = None
            self.running_pid = None
            self.active_backend = None
            self._reset_llama_ui_offline()
            self._reset_strata_ui_offline()
            self._launch_basalt_server()
        elif reason == "stop_basalt":
            self._stop_compaction_proxy()
            self.basalt_thread = None
            self.running_pid = None
            if self.active_backend == "basalt":
                self.active_backend = None
            self._reset_basalt_ui_offline()

    def _reset_llama_ui_offline(self):
        self.is_calc_frozen = False
        self.lbl_calc_status.setText("● AUTO AUDITING")
        self.lbl_calc_status.setStyleSheet("color: #00F5D4; font-size: 10px; font-weight: bold;")
        self.recalculate_vram_audit()
        gc.collect()
        self.btn_toggle.setText("🚀 啟動模型")
        self.btn_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF007F, stop:1 #7928CA); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
        self.badge_llama.setText("LLAMA: OFFLINE")
        self.badge_llama.setStyleSheet("background-color: #1B1E36; color: #A0ABC0; border: 1px solid #2A2F54; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self.apply_start_mode()

    def _reset_strata_ui_offline(self, status_text: str = "● STRATA OFFLINE", badge_text: str = "STRATA: OFFLINE", is_error: bool = False):
        self.is_calc_frozen = False
        self.lbl_calc_status.setText("● AUTO AUDITING")
        self.lbl_calc_status.setStyleSheet("color: #00F5D4; font-size: 10px; font-weight: bold;")
        self.recalculate_vram_audit()
        gc.collect()
        if hasattr(self, "btn_strata_toggle"):
            self.btn_strata_toggle.setText("🚀 啟動 Strata")
            self.btn_strata_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF007F, stop:1 #7928CA); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
        if hasattr(self, "lbl_strata_status"):
            self.lbl_strata_status.setText(status_text)
            self.lbl_strata_status.setStyleSheet(
                f"color: {'#FF007F' if is_error else '#8C9BAE'}; font-size: 11px; font-weight: bold;"
            )
        if hasattr(self, "badge_strata"):
            self.badge_strata.setText(badge_text)
            if is_error:
                self.badge_strata.setStyleSheet("background-color: #3B1220; color: #FF758F; border: 1px solid #E11D48; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
            else:
                self.badge_strata.setStyleSheet("background-color: #1B1E36; color: #A0ABC0; border: 1px solid #2A2F54; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self.apply_start_mode()

    def _reset_basalt_ui_offline(self, status_text: str = "● BASALT OFFLINE", badge_text: str = "BASALT: OFFLINE", is_error: bool = False):
        self.is_calc_frozen = False
        self.lbl_calc_status.setText("● AUTO AUDITING")
        self.lbl_calc_status.setStyleSheet("color: #00F5D4; font-size: 10px; font-weight: bold;")
        self.recalculate_vram_audit()
        gc.collect()
        if hasattr(self, "btn_basalt_toggle"):
            self.btn_basalt_toggle.setText("🚀 啟動 Basalt")
            self.btn_basalt_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF007F, stop:1 #7928CA); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
        if hasattr(self, "lbl_basalt_status"):
            self.lbl_basalt_status.setText(status_text)
            self.lbl_basalt_status.setStyleSheet(f"color: {'#FF007F' if is_error else '#8C9BAE'}; font-size: 11px; font-weight: bold;")
        if hasattr(self, "badge_basalt"):
            self.badge_basalt.setText(badge_text)
            if is_error:
                self.badge_basalt.setStyleSheet("background-color: #3B1220; color: #FF758F; border: 1px solid #E11D48; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
            else:
                self.badge_basalt.setStyleSheet("background-color: #1B1E36; color: #A0ABC0; border: 1px solid #2A2F54; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self.apply_start_mode()

    def _confirm_basalt_blackwell_warning(self, bw: dict) -> bool:
        supported = bw.get("supported") or []
        unsupported = bw.get("unsupported") or []
        if not supported:
            QMessageBox.warning(
                self,
                "⚠️ Blackwell 架構不相容",
                "此引擎只支援 NVIDIA Blackwell 架構（sm_120+）。\n目前電腦上沒有偵測到可用的 Blackwell 顯卡，無法啟動 Basalt。",
            )
            return False
        if not unsupported:
            return True

        ok_lines = "\n".join(
            f"  • GPU {g['index']}: {g['name']} ({g.get('total_gb', 0)} GB)"
            for g in supported
        )
        drop_lines = "\n".join(
            f"  • GPU {g['index']}: {g['name']} ({g.get('total_gb', 0)} GB)"
            for g in unsupported
        )
        msg = (
            "此引擎只支援 Blackwell 架構（sm_120+）。\n\n"
            f"你的電腦上可用顯卡：\n{ok_lines}\n\n"
            f"不會被採納的顯卡：\n{drop_lines}\n\n"
            "即使這樣還要使用這個引擎嗎？"
        )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("⚠️ Basalt Blackwell 架構警示")
        box.setText(msg)
        btn_yes = box.addButton("是（繼續執行並拋棄不支援的顯卡）", QMessageBox.ButtonRole.YesRole)
        btn_no = box.addButton("否（不同意，不執行）", QMessageBox.ButtonRole.NoRole)
        box.setDefaultButton(btn_no)
        box.exec()
        return box.clickedButton() is btn_yes

    def toggle_basalt_engine(self):
        if self._stop_worker and self._stop_worker.isRunning():
            self.append_log("⏳ [系統] 正在清理前一個推論後端，請稍候...")
            return

        basalt_running = bool(self.basalt_thread and self.basalt_thread.isRunning())
        adopted_basalt = bool(not basalt_running and self.active_backend == "basalt" and self.running_pid)
        if basalt_running or adopted_basalt:
            self.append_log("🛑 正在關閉 Basalt 伺服器並釋放資源...")
            self.btn_basalt_toggle.setEnabled(False)
            self._stop_worker = StopBackendWorker(
                thread_to_stop=self.basalt_thread if basalt_running else None,
                managed_process=self.managed_process,
                orphan_pid=self.running_pid,
                reason="stop_basalt",
            )
            self._stop_worker.completed_signal.connect(self._on_stop_worker_done)
            self._stop_worker.start()
            return

        basalt_cmd = find_basalt_cli(self.cfg.get("basalt_cli_path"))
        model_entry = self.combo_basalt_models.currentData()
        gpus = get_nvidia_gpus()
        bw = partition_blackwell_gpus(gpus)
        if not self._confirm_basalt_blackwell_warning(bw):
            self.append_log("🛑 [Basalt] 已取消啟動（未同意僅用 Blackwell 顯卡執行或無可用 Blackwell 顯卡）。")
            return

        ok, reason, bw = validate_basalt_environment(
            basalt_cmd,
            model_entry if isinstance(model_entry, dict) else None,
            gpus=gpus,
        )
        if not ok:
            self.append_log(f"❌ [Basalt 檢查失敗] {reason}")
            self._reset_basalt_ui_offline(status_text=f"❌ {reason}", badge_text="BASALT: ERROR", is_error=True)
            QMessageBox.warning(self, "Basalt 無法啟動", reason)
            return

        self._pending_basalt_bw = bw

        llama_running = bool(self.server_thread and self.server_thread.isRunning())
        strata_running = bool(self.strata_thread and self.strata_thread.isRunning())
        adopted_other = bool(not llama_running and not strata_running and self.active_backend in ("llama.cpp", "strata") and self.running_pid)
        if llama_running or strata_running or adopted_other:
            self.append_log("🔄 [槽位互斥] 先停止目前運行中的後端，再啟動 Basalt...")
            self.btn_basalt_toggle.setEnabled(False)
            self._stop_worker = StopBackendWorker(
                thread_to_stop=self.server_thread if llama_running else (self.strata_thread if strata_running else None),
                managed_process=self.managed_process,
                orphan_pid=self.running_pid,
                reason="switch_to_basalt",
            )
            self._stop_worker.completed_signal.connect(self._on_stop_worker_done)
            self._stop_worker.start()
            return

        self._launch_basalt_server()

    def _launch_basalt_server(self):
        basalt_cmd = find_basalt_cli(self.cfg.get("basalt_cli_path"))
        model_entry = self.combo_basalt_models.currentData()
        gpus = get_nvidia_gpus()
        ok, reason, bw = validate_basalt_environment(
            basalt_cmd,
            model_entry if isinstance(model_entry, dict) else None,
            gpus=gpus,
        )
        if not ok or not basalt_cmd:
            self.append_log(f"❌ [Basalt 檢查失敗] {reason}")
            self._reset_basalt_ui_offline(status_text=f"❌ {reason}", badge_text="BASALT: ERROR", is_error=True)
            return

        self.ensure_mcp_running()
        if self._closing:
            return

        port_raw = self.edit_basalt_port.text().strip()
        desired_port = int(port_raw) if port_raw.isdigit() and 1 <= int(port_raw) <= 65535 else 8080
        self.cfg["basalt_port"] = desired_port
        self.cfg["active_backend"] = "basalt"
        save_settings(self.cfg)

        self.active_backend = "basalt"
        self.active_port = find_available_port(desired_port)
        backend_port = self._prepare_backend_port(self.active_port, 32768)
        self.btn_open_local.setText(f"🌐 Localhost :{self.active_port}")

        self.is_calc_frozen = True
        self.lbl_calc_status.setText("● FROZEN (BASALT RUNNING)")
        self.lbl_calc_status.setStyleSheet("color: #FF007F; font-size: 10px; font-weight: bold;")
        gc.collect()

        self.basalt_thread = BasaltServerThread(
            basalt_cmd=basalt_cmd,
            model_entry=model_entry,
            port=backend_port,
            blackwell_gpu_indices=bw["supported_indices"],
        )
        self.basalt_thread.log_signal.connect(self.append_log)
        self.basalt_thread.ready_signal.connect(self.on_basalt_ready)
        self.basalt_thread.error_signal.connect(self.on_basalt_error)
        self.basalt_thread.stopped_signal.connect(self.on_basalt_stopped)
        self.basalt_thread.start()

        self.btn_basalt_toggle.setEnabled(True)
        self.btn_basalt_toggle.setText("⏹ 關閉 Basalt")
        self.btn_basalt_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E11D48, stop:1 #BE123C); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
        self.lbl_basalt_status.setText(f"● BASALT LOADING (:{self.active_port})")
        self.lbl_basalt_status.setStyleSheet("color: #FBBF24; font-size: 11px; font-weight: bold;")
        self.badge_basalt.setText("BASALT: LOADING...")
        self.badge_basalt.setStyleSheet("background-color: #2D2310; color: #FBBF24; border: 1px solid #D97706; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self._retarget_ngrok_if_running()

    def on_basalt_ready(self, port: int):
        effective_port = self._start_compaction_proxy_if_pending(int(port))
        self.active_backend = "basalt"
        self.active_port = effective_port
        if effective_port != int(port) and self.basalt_thread and getattr(self.basalt_thread, "managed_process", None):
            mp = self.basalt_thread.managed_process
            write_engine_state(
                backend="basalt",
                pid=mp.pid,
                port=effective_port,
                model_name=str(self.basalt_thread.model_entry.get("name") or ""),
                n_slot=1,
            )
        self.btn_open_local.setText(f"🌐 Localhost :{self.active_port}")
        self.lbl_basalt_status.setText(f"● BASALT RUNNING (:{effective_port})")
        self.lbl_basalt_status.setStyleSheet("color: #00F5D4; font-size: 11px; font-weight: bold;")
        self.badge_basalt.setText(f"BASALT: RUNNING (:{effective_port})")
        self.badge_basalt.setStyleSheet("background-color: #122822; color: #52B788; border: 1px solid #2D6A4F; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self.append_log(f"🎉 [Basalt 就緒] Blackwell 引擎已於 http://127.0.0.1:{effective_port} 上線！")
        self._retarget_ngrok_if_running()

    def on_basalt_error(self, message: str):
        self._basalt_last_error = message
        self.lbl_basalt_status.setText(f"❌ {message}")
        self.lbl_basalt_status.setStyleSheet("color: #FF007F; font-size: 11px; font-weight: bold;")
        self.badge_basalt.setText("BASALT: ERROR")
        self.badge_basalt.setStyleSheet("background-color: #3B1220; color: #FF758F; border: 1px solid #E11D48; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")

    def on_basalt_stopped(self):
        self._stop_compaction_proxy()
        self.basalt_thread = None
        self.managed_process = None
        self.running_pid = None
        if self.active_backend == "basalt":
            self.active_backend = None
        last_err = getattr(self, "_basalt_last_error", None)
        self._basalt_last_error = None
        if last_err:
            self._reset_basalt_ui_offline(status_text=f"❌ {last_err}", badge_text="BASALT: ERROR", is_error=True)
        else:
            self._reset_basalt_ui_offline()
        self.append_log("⚡ Basalt 伺服器已停止，已認可 RAM 已完整釋放。")

    def toggle_engine(self):
        if self._stop_worker and self._stop_worker.isRunning():
            self.append_log("⏳ [系統] 正在清理前一個推論後端，請稍候...")
            return

        llama_running = bool(self.server_thread and self.server_thread.isRunning())
        adopted_llama = bool(not llama_running and self.active_backend == "llama.cpp" and self.running_pid)
        if llama_running or adopted_llama:
            self.append_log("🛑 正在關閉 llama.cpp 後端進程並釋放資源...")
            self.btn_toggle.setEnabled(False)
            self._stop_worker = StopBackendWorker(
                thread_to_stop=self.server_thread if llama_running else None,
                managed_process=self.managed_process,
                orphan_pid=self.running_pid,
                reason="stop_llama",
            )
            self._stop_worker.completed_signal.connect(self._on_stop_worker_done)
            self._stop_worker.start()
            return

        model_path = self.combo_models.currentData()
        if not isinstance(model_path, Path) or not model_path.exists():
            self.append_log("❌ [防呆錯誤] 請先選取正確的 GGUF 模型！")
            return

        strata_running = bool(self.strata_thread and self.strata_thread.isRunning())
        adopted_strata = bool(not strata_running and self.active_backend == "strata" and self.running_pid)
        if strata_running or adopted_strata:
            self.append_log("🔄 [槽位互斥] 偵測到 Strata 運行中，先停止並完整回收後啟動 llama.cpp...")
            self.btn_toggle.setEnabled(False)
            self.btn_strata_toggle.setEnabled(False)
            self._stop_worker = StopBackendWorker(
                thread_to_stop=self.strata_thread if strata_running else None,
                managed_process=self.managed_process,
                orphan_pid=self.running_pid,
                reason="switch_to_llama",
            )
            self._stop_worker.completed_signal.connect(self._on_stop_worker_done)
            self._stop_worker.start()
            return

        self._launch_llama_server()

    def on_compaction_proxy_changed(self, *args):
        if hasattr(self, "chk_compaction_proxy"):
            self.cfg["enable_compaction_proxy"] = bool(self.chk_compaction_proxy.isChecked())
            save_settings(self.cfg)

    def _stop_compaction_proxy(self) -> None:
        self._pending_proxy_spec = None
        proxy = getattr(self, "compaction_proxy", None)
        self.compaction_proxy = None
        if proxy is not None:
            try:
                proxy.stop()
            except Exception:
                pass

    def _prepare_backend_port(self, public_port: int, ctx_size: int) -> int:
        self._stop_compaction_proxy()
        if hasattr(self, "chk_compaction_proxy") and self.chk_compaction_proxy.isChecked():
            backend_port = find_available_port(public_port + 10000)
            self._pending_proxy_spec = (int(public_port), int(backend_port), int(ctx_size))
            return backend_port
        return int(public_port)

    def _start_compaction_proxy_if_pending(self, ready_port: int) -> int:
        spec = self._pending_proxy_spec
        self._pending_proxy_spec = None
        if not spec:
            return int(ready_port)
        public_port, backend_port, ctx_size = spec
        if int(ready_port) != int(backend_port):
            return int(ready_port)
        try:
            proxy = CompactionProxyServer(
                listen_host="127.0.0.1",
                listen_port=public_port,
                backend_port=backend_port,
                ctx_size=ctx_size,
                log_callback=self.append_log,
            )
            proxy.start()
            self.compaction_proxy = proxy
            self.append_log(f"🧠 [Compaction Proxy] 已於 :{public_port} 掛載 AI 摘要壓縮代理 -> 後端 :{backend_port}")
            return int(public_port)
        except Exception as exc:
            self.append_log(f"⚠️ [Compaction Proxy] 代理掛載失敗，改直連後端 :{backend_port} ({exc})")
            return int(backend_port)

    def _launch_llama_server(self):
        model_path = self.combo_models.currentData()
        if not isinstance(model_path, Path) or not model_path.exists():
            self.append_log("❌ [防呆錯誤] 請先選取正確的 GGUF 模型！")
            self.apply_start_mode()
            return

        self.btn_toggle.setEnabled(False)
        self.ensure_mcp_running()
        if self._closing:
            return

        user_ctx_str = self.edit_ctx.text().strip()
        if user_ctx_str.isdigit() and int(user_ctx_str) > 0:
            ctx_size = int(user_ctx_str)
        else:
            rec_text = self.lbl_rec_ctx.text().replace("推薦大小:", "").strip()
            ctx_size = int(rec_text) if rec_text.isdigit() else 8192
            self.edit_ctx.setText(str(ctx_size))

        self.active_backend = "llama.cpp"
        self.active_port = find_available_port(8080)
        backend_port = self._prepare_backend_port(self.active_port, ctx_size)
        self.btn_open_local.setText(f"🌐 Localhost :{self.active_port}")
        if backend_port != self.active_port:
            self.append_log(f"🔌 鎖定對外連接埠: {self.active_port} (引擎內部 :{backend_port}) | Context 視窗: {ctx_size}")
        else:
            self.append_log(f"🔌 鎖定可用連接埠: {self.active_port} | Context 視窗: {ctx_size}")

        self.is_calc_frozen = True
        self.lbl_calc_status.setText("● FROZEN (LLAMA RUNNING)")
        self.lbl_calc_status.setStyleSheet("color: #FF007F; font-size: 10px; font-weight: bold;")
        gc.collect()

        pri_reserve, sec_reserve = self._get_vram_reserves()
        llama_nslot = max(1, min(64, int(self.spin_llama_nslot.value()))) if hasattr(self, "spin_llama_nslot") else 1
        llama_kv = (self.combo_llama_kv.currentText().strip().lower() or "q8_0") if hasattr(self, "combo_llama_kv") else "q8_0"
        ot_expr = (
            self._detected_ple_expr
            if (hasattr(self, "chk_ple_offload") and self.chk_ple_offload.isVisible() and self.chk_ple_offload.isChecked())
            else ""
        )
        if ot_expr:
            self.append_log(f"⚡ [PLE/N-gram 卸載] 已啟用 -ot {ot_expr}（將 N-gram/PLE 層鎖入系統 RAM）")
        self.server_thread = LlamaServerThread(
            model_path,
            ctx_size,
            backend_port,
            enable_reasoning=self.chk_reasoning.isChecked(),
            primary_reserve_mb=pri_reserve,
            secondary_reserve_mb=sec_reserve,
            n_slot=llama_nslot,
            kv_type=llama_kv,
            override_tensor=ot_expr,
        )
        self.server_thread.log_signal.connect(self.append_log)
        self.server_thread.ready_signal.connect(self.on_server_ready)
        self.server_thread.stopped_signal.connect(self.on_server_stopped)
        self.server_thread.start()

        self.btn_toggle.setEnabled(True)
        self.btn_toggle.setText("⏹ 關閉模型")
        self.btn_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E11D48, stop:1 #BE123C); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
        self.badge_llama.setText("LLAMA: LOADING...")
        self.badge_llama.setStyleSheet("background-color: #2D2310; color: #FBBF24; border: 1px solid #D97706; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self._retarget_ngrok_if_running()

    def on_server_ready(self, port):
        effective_port = self._start_compaction_proxy_if_pending(int(port))
        self.active_backend = "llama.cpp"
        self.active_port = effective_port
        if effective_port != int(port) and self.server_thread and getattr(self.server_thread, "managed_process", None):
            mp = self.server_thread.managed_process
            write_engine_state(
                backend="llama.cpp",
                pid=mp.pid,
                port=effective_port,
                model_name=self.server_thread.model_path.name,
                n_slot=getattr(self.server_thread, "n_slot", 1),
            )
        self.btn_open_local.setText(f"🌐 Localhost :{self.active_port}")
        self.badge_llama.setText(f"LLAMA: RUNNING (:{effective_port})")
        self.badge_llama.setStyleSheet("background-color: #122822; color: #52B788; border: 1px solid #2D6A4F; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self.append_log("🎉 [健康檢測] llama.cpp 推論核心已通過 HTTP 200 校驗！")
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            webbrowser.open(f"http://127.0.0.1:{effective_port}")

    def on_server_stopped(self):
        self._stop_compaction_proxy()
        self.server_thread = None
        self.managed_process = None
        self.running_pid = None
        if self.active_backend == "llama.cpp":
            self.active_backend = None
        if not (self.strata_thread and self.strata_thread.isRunning()):
            self._reset_llama_ui_offline()
        else:
            self.btn_toggle.setText("🚀 啟動模型")
            self.btn_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF007F, stop:1 #7928CA); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
            self.badge_llama.setText("LLAMA: OFFLINE")
            self.badge_llama.setStyleSheet("background-color: #1B1E36; color: #A0ABC0; border: 1px solid #2A2F54; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
            self.apply_start_mode()
        if self._stop_worker is not None and self._stop_worker.isRunning():
            self.btn_toggle.setEnabled(False)
            if hasattr(self, "btn_strata_toggle"):
                self.btn_strata_toggle.setEnabled(False)
        self.append_log("⚡ llama-server 已安全停止，GPU 顯存與系統已認可 RAM 已釋放。")

    def update_llama_cli(self):
        if self._llama_update_worker is not None and self._llama_update_worker.isRunning():
            self.append_log("⏳ [llama.cpp] 更新檢查正在進行中，請稍候...")
            return
        if self.server_thread and self.server_thread.isRunning():
            self.append_log("⚠️ [llama.cpp] 請先關閉運行中的 llama.cpp 引擎，再執行更新。")
            return
        self.btn_llama_update.setEnabled(False)
        self.btn_llama_update.setText("⏳ 更新中...")
        self._llama_update_worker = LlamaUpdateWorker(BASE_DIR)
        self._llama_update_worker.log_signal.connect(self.append_log)
        self._llama_update_worker.finished_signal.connect(self._on_llama_update_finished)
        self._llama_update_worker.start()

    def _on_llama_update_finished(self, ok: bool, msg: str):
        self._llama_update_worker = None
        if hasattr(self, "btn_llama_update"):
            self.btn_llama_update.setEnabled(True)
            self.btn_llama_update.setText("🔄 檢查更新")
        self.append_log(msg)

    def update_strata_cli(self):
        if self._strata_update_worker is not None and self._strata_update_worker.isRunning():
            self.append_log("⏳ [Strata Update] 更新檢查正在進行中，請稍候...")
            return
        if self.strata_thread and self.strata_thread.isRunning():
            self.append_log("⚠️ [Strata Update] 請先關閉運行中的 Strata 引擎，再執行更新。")
            return
        strata_cmd = find_strata_cli(self.cfg.get("strata_cli_path"))
        if not strata_cmd:
            self.append_log("❌ [Strata Update] 找不到 strata.cmd，請確認本機 Strata 安裝路徑。")
            return
        self.btn_strata_update.setEnabled(False)
        self.btn_strata_update.setText("⏳ 更新中...")
        self.append_log(f"🔄 [Strata Update] 開始從 Niko 倉庫檢查並更新 Strata ({strata_cmd})...")
        self._strata_update_worker = StrataUpdateWorker(strata_cmd)
        self._strata_update_worker.log_signal.connect(self.append_log)
        self._strata_update_worker.finished_signal.connect(self._on_strata_update_finished)
        self._strata_update_worker.start()

    def _on_strata_update_finished(self, rc: int):
        self._strata_update_worker = None
        if hasattr(self, "btn_strata_update"):
            self.btn_strata_update.setEnabled(True)
            self.btn_strata_update.setText("🔄 檢查更新")
        if rc == 0:
            self.append_log("✅ [Strata Update] 檢查／更新完成！")
        else:
            self.append_log(f"⚠️ [Strata Update] 更新流程結束 (exit={rc})")

    def toggle_strata_engine(self):
        if self._stop_worker and self._stop_worker.isRunning():
            self.append_log("⏳ [系統] 正在清理前一個推論後端，請稍候...")
            return

        strata_running = bool(self.strata_thread and self.strata_thread.isRunning())
        adopted_strata = bool(not strata_running and self.active_backend == "strata" and self.running_pid)
        if strata_running or adopted_strata:
            self.append_log("🛑 正在關閉 Strata 無頭伺服器並回收行程樹與 RAM...")
            self.btn_strata_toggle.setEnabled(False)
            self.lbl_strata_status.setText("● STRATA STOPPING...")
            self._stop_worker = StopBackendWorker(
                thread_to_stop=self.strata_thread if strata_running else None,
                managed_process=self.managed_process,
                orphan_pid=self.running_pid,
                reason="stop_strata",
            )
            self._stop_worker.completed_signal.connect(self._on_stop_worker_done)
            self._stop_worker.start()
            return

        # Pre-flight validation before tearing down an active llama.cpp server
        strata_cmd = find_strata_cli(self.cfg.get("strata_cli_path"))
        model_entry = self.combo_strata_models.currentData()
        n_slot = max(1, min(1024, int(self.spin_strata_nslot.value())))
        ctx_raw = self.edit_strata_ctx.text().strip()
        ctx_size = int(ctx_raw) if ctx_raw.isdigit() and int(ctx_raw) >= 512 else 32768

        ok, reason = validate_strata_environment(
            strata_cmd,
            model_entry if isinstance(model_entry, dict) else None,
            n_slot=n_slot,
            ctx_size=ctx_size,
        )
        if not ok:
            self.append_log(f"❌ [Strata 檢查失敗] {reason}")
            self._reset_strata_ui_offline(
                status_text=f"❌ {reason}",
                badge_text="STRATA: ERROR",
                is_error=True,
            )
            return

        self.save_strata_settings()

        llama_running = bool(self.server_thread and self.server_thread.isRunning())
        adopted_llama = bool(not llama_running and self.active_backend == "llama.cpp" and self.running_pid)
        if llama_running or adopted_llama:
            self.append_log("🔄 [槽位互斥] 偵測到 llama.cpp 運行中，先停止並完整回收後啟動 Strata...")
            self.btn_toggle.setEnabled(False)
            self.btn_strata_toggle.setEnabled(False)
            self._stop_worker = StopBackendWorker(
                thread_to_stop=self.server_thread if llama_running else None,
                managed_process=self.managed_process,
                orphan_pid=self.running_pid,
                reason="switch_to_strata",
            )
            self._stop_worker.completed_signal.connect(self._on_stop_worker_done)
            self._stop_worker.start()
            return

        self._launch_strata_server()

    def _launch_strata_server(self):
        strata_cmd = find_strata_cli(self.cfg.get("strata_cli_path"))
        model_entry = self.combo_strata_models.currentData()
        n_slot = max(1, min(1024, int(self.spin_strata_nslot.value())))
        ctx_raw = self.edit_strata_ctx.text().strip()
        ctx_size = int(ctx_raw) if ctx_raw.isdigit() and int(ctx_raw) >= 512 else 32768
        self.edit_strata_ctx.setText(str(ctx_size))

        ok, reason = validate_strata_environment(
            strata_cmd,
            model_entry if isinstance(model_entry, dict) else None,
            n_slot=n_slot,
            ctx_size=ctx_size,
        )
        if not ok or not strata_cmd:
            self.append_log(f"❌ [Strata 檢查失敗] {reason}")
            self._reset_strata_ui_offline(
                status_text=f"❌ {reason}",
                badge_text="STRATA: ERROR",
                is_error=True,
            )
            return

        self.btn_strata_toggle.setEnabled(False)
        auto_mcp_url = self.ensure_mcp_running()
        if self._closing:
            return

        port_raw = self.edit_strata_port.text().strip()
        desired_port = int(port_raw) if port_raw.isdigit() and 1 <= int(port_raw) <= 65535 else 8095
        self.active_backend = "strata"
        self.active_port = find_available_port(desired_port)
        backend_port = self._prepare_backend_port(self.active_port, ctx_size)
        self.btn_open_local.setText(f"🌐 Localhost :{self.active_port}")
        self.lbl_strata_port.setText(f"端點: :{self.active_port}")

        kv_type = self.combo_strata_kv.currentText().strip() or "int8"
        offline = bool(self.chk_strata_offline.isChecked())
        mcp_url = None if offline else auto_mcp_url
        allowed_hosts = self._extract_ngrok_hosts()
        pri_reserve, sec_reserve = self._get_vram_reserves()
        layer_split_val = (
            self.edit_strata_layer_split.text().strip() or "auto"
            if hasattr(self, "edit_strata_layer_split")
            else "auto"
        )

        self.is_calc_frozen = True
        self.lbl_calc_status.setText("● FROZEN (STRATA RUNNING)")
        self.lbl_calc_status.setStyleSheet("color: #FF007F; font-size: 10px; font-weight: bold;")
        gc.collect()

        self._strata_last_error = None
        self.strata_thread = StrataServerThread(
            strata_cmd=strata_cmd,
            model_entry=model_entry,
            ctx_size=ctx_size,
            port=backend_port,
            n_slot=n_slot,
            kv_type=kv_type,
            offline=offline,
            mcp_http_url=mcp_url,
            allowed_hosts=allowed_hosts,
            primary_reserve_mb=pri_reserve,
            secondary_reserve_mb=sec_reserve,
            layer_split=layer_split_val,
        )
        self.strata_thread.log_signal.connect(self.append_log)
        self.strata_thread.ready_signal.connect(self.on_strata_ready)
        self.strata_thread.error_signal.connect(self.on_strata_error)
        self.strata_thread.stopped_signal.connect(self.on_strata_stopped)
        self.strata_thread.start()

        self.btn_strata_toggle.setEnabled(True)
        self.btn_strata_toggle.setText("⏹ 關閉 Strata")
        self.btn_strata_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E11D48, stop:1 #BE123C); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
        self.lbl_strata_status.setText(f"● STRATA LOADING (:{self.active_port})")
        self.lbl_strata_status.setStyleSheet("color: #FBBF24; font-size: 11px; font-weight: bold;")
        self.badge_strata.setText("STRATA: LOADING...")
        self.badge_strata.setStyleSheet("background-color: #2D2310; color: #FBBF24; border: 1px solid #D97706; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self._retarget_ngrok_if_running()

    def on_strata_ready(self, port: int):
        effective_port = self._start_compaction_proxy_if_pending(int(port))
        self.active_backend = "strata"
        self.active_port = effective_port
        n_slot = self.spin_strata_nslot.value()
        if effective_port != int(port) and self.strata_thread and getattr(self.strata_thread, "managed_process", None):
            mp = self.strata_thread.managed_process
            write_engine_state(
                backend="strata",
                pid=mp.pid,
                port=effective_port,
                model_name=str(self.strata_thread.model_entry.get("name") or ""),
                n_slot=n_slot,
            )
        self.btn_open_local.setText(f"🌐 Localhost :{self.active_port}")
        self.lbl_strata_port.setText(f"端點: :{self.active_port}")
        self.lbl_strata_status.setText(f"● STRATA RUNNING (:{effective_port}, n-slot={n_slot})")
        self.lbl_strata_status.setStyleSheet("color: #00F5D4; font-size: 11px; font-weight: bold;")
        self.badge_strata.setText(f"STRATA: RUNNING (:{effective_port})")
        self.badge_strata.setStyleSheet("background-color: #122822; color: #52B788; border: 1px solid #2D6A4F; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
        self.append_log(f"🎉 [Strata 就緒] 無頭後端已於 http://127.0.0.1:{effective_port} 上線 (n-slot={n_slot})！")
        self._retarget_ngrok_if_running()

    def on_strata_error(self, message: str):
        self._strata_last_error = message
        self.lbl_strata_status.setText(f"❌ {message}")
        self.lbl_strata_status.setStyleSheet("color: #FF007F; font-size: 11px; font-weight: bold;")
        self.badge_strata.setText("STRATA: ERROR")
        self.badge_strata.setStyleSheet("background-color: #3B1220; color: #FF758F; border: 1px solid #E11D48; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")

    def on_strata_stopped(self):
        self._stop_compaction_proxy()
        self.strata_thread = None
        self.managed_process = None
        self.running_pid = None
        if self.active_backend == "strata":
            self.active_backend = None
        last_err = getattr(self, "_strata_last_error", None)
        self._strata_last_error = None
        if not (self.server_thread and self.server_thread.isRunning()):
            if last_err:
                self._reset_strata_ui_offline(
                    status_text=f"❌ {last_err}",
                    badge_text="STRATA: ERROR",
                    is_error=True,
                )
            else:
                self._reset_strata_ui_offline()
        else:
            self.btn_strata_toggle.setText("🚀 啟動 Strata")
            self.btn_strata_toggle.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF007F, stop:1 #7928CA); color: #FFF; border: none; border-radius: 10px; padding: 9px 24px; font-weight: bold; font-size: 12px;")
            self.lbl_strata_status.setText("● STRATA OFFLINE")
            self.lbl_strata_status.setStyleSheet("color: #8C9BAE; font-size: 11px; font-weight: bold;")
            self.badge_strata.setText("STRATA: OFFLINE")
            self.badge_strata.setStyleSheet("background-color: #1B1E36; color: #A0ABC0; border: 1px solid #2A2F54; border-radius: 10px; padding: 4px 12px; font-size: 10px; font-weight: bold;")
            self.apply_start_mode()
        if self._stop_worker is not None and self._stop_worker.isRunning():
            self.btn_toggle.setEnabled(False)
            self.btn_strata_toggle.setEnabled(False)
        self.append_log("⚡ Strata 無頭伺服器已停止，所有子行程與已認可 RAM 已完整釋放。")

    def closeEvent(self, event):
        self._closing = True
        self._stop_compaction_proxy()
        if self._stop_worker and self._stop_worker.isRunning():
            self._stop_worker.wait(4000)
        if self._ngrok_worker and self._ngrok_worker.isRunning():
            self._ngrok_worker.wait(3000)
        if self._strata_update_worker and self._strata_update_worker.isRunning():
            self._strata_update_worker.wait(3000)
        mcp_proc = self.mcp_process
        if mcp_proc is not None and mcp_proc.state() != QProcess.ProcessState.NotRunning:
            self._mcp_stopping = True
            mcp_proc.terminate()
            if not mcp_proc.waitForFinished(3000):
                mcp_proc.kill()
                mcp_proc.waitForFinished(3000)
            self._mcp_stopping = False
            self.mcp_process = None
        if hasattr(self, 'telemetry') and self.telemetry.isRunning():
            self.telemetry.stop()
        if self.server_thread and self.server_thread.isRunning():
            self.server_thread.stop()
        if self.strata_thread and self.strata_thread.isRunning():
            self.strata_thread.stop()
        if self.basalt_thread and self.basalt_thread.isRunning():
            self.basalt_thread.stop()
        if self.managed_process is not None:
            terminate_process_tree(self.managed_process, graceful_timeout_s=1.0)
            self.managed_process = None
        if self.running_pid:
            terminate_process_tree(None, pid=self.running_pid, graceful_timeout_s=1.0)
            self.running_pid = None
        if hasattr(self, "ngrok_manager"):
            self.ngrok_manager.stop()
        self.tag_clear_state()
        gc.collect()
        if NVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(CYBERPUNK_GLOBAL_QSS)
    window = MidnightDashboardWindow()
    window.show()
    sys.exit(app.exec())
