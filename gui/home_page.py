from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
from typing import Any, Callable, Dict, List, Optional

import psutil
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.model_scanner import scan_basalt_models, scan_llama_models, scan_strata_models
from core.scheduled_agent import format_next_run_label, load_schedule_store
from core.speed_estimator import estimate_three_engines
from gui.models_page import CURATED_RECOMMENDATIONS, ThreeEngineCapsules


class MemoryTierBar(QWidget):
    """3-tier horizontal bar: GPU VRAM -> System RAM -> Disk Overflow, with active model pin."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self._vram_gb = 27.9
        self._ram_gb = 32.0
        self._disk_free_gb = 156.0
        self._model_label = ""
        self._model_gb = 0.0

    def set_metrics(
        self,
        *,
        vram_gb: float,
        ram_gb: float,
        disk_free_gb: float,
        model_label: str = "",
        model_gb: float = 0.0,
    ) -> None:
        self._vram_gb = max(0.0, float(vram_gb))
        self._ram_gb = max(1.0, float(ram_gb))
        self._disk_free_gb = max(0.0, float(disk_free_gb))
        self._model_label = model_label
        self._model_gb = max(0.0, float(model_gb))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        bar_y = 46.0
        bar_h = 80.0
        gap = 6.0

        # Proportions: VRAM (up to 48%), RAM (up to 34%), Disk (18%)
        vram_w = max(90.0, min(w * 0.48, w * (self._vram_gb / max(1.0, self._vram_gb + self._ram_gb * 0.85))))
        disk_w = max(72.0, w * 0.18)
        ram_w = max(80.0, w - vram_w - disk_w - gap * 2)

        r_vram = QRectF(0.0, bar_y, vram_w, bar_h)
        r_ram = QRectF(vram_w + gap, bar_y, ram_w, bar_h)
        r_disk = QRectF(vram_w + ram_w + gap * 2, bar_y, disk_w, bar_h)

        # VRAM block (cyan-teal gradient tone)
        painter.setPen(QPen(QColor("#00F5D4"), 1))
        painter.setBrush(QColor("#0F3338"))
        painter.drawRoundedRect(r_vram, 7, 7)

        # RAM block (indigo)
        painter.setPen(QPen(QColor("#6366F1"), 1))
        painter.setBrush(QColor("#1A2242"))
        painter.drawRoundedRect(r_ram, 7, 7)

        # Disk block (slate)
        painter.setPen(QPen(QColor("#334155"), 1))
        painter.setBrush(QColor("#131726"))
        painter.drawRoundedRect(r_disk, 7, 7)

        # Labels inside blocks
        painter.setFont(QFont("Microsoft JhengHei UI", 11, QFont.Weight.Bold))
        painter.setPen(QColor("#E2E8F0"))
        painter.drawText(r_vram.adjusted(14, 14, -10, -40), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "顯示卡 VRAM")
        painter.drawText(r_ram.adjusted(14, 14, -10, -40), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "系統記憶體")
        painter.drawText(r_disk.adjusted(14, 14, -10, -40), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "硬碟")

        painter.setFont(QFont("Consolas", 11))
        painter.setPen(QColor("#5EEAD4"))
        painter.drawText(r_vram.adjusted(14, 42, -10, -10), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{self._vram_gb:.1f} GB")
        painter.setPen(QColor("#A5B4FC"))
        painter.drawText(r_ram.adjusted(14, 42, -10, -10), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{self._ram_gb:.1f} GB")
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(r_disk.adjusted(14, 42, -10, -10), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{int(self._disk_free_gb)} GB")

        # Active model marker pin drawn on TOP layer without rectangular border frame
        if self._model_label and self._model_gb > 0:
            if self._model_gb <= self._vram_gb and self._vram_gb > 0:
                pin_x = r_vram.left() + max(18.0, min(r_vram.width() - 18.0, r_vram.width() * (self._model_gb / self._vram_gb)))
            elif self._model_gb <= self._vram_gb + self._ram_gb:
                overflow = self._model_gb - self._vram_gb
                pin_x = r_ram.left() + max(18.0, min(r_ram.width() - 18.0, r_ram.width() * (overflow / self._ram_gb)))
            else:
                pin_x = r_disk.center().x()

            tag_text = f"▼ {self._model_label} · {self._model_gb:.1f} GB"
            fm = painter.fontMetrics()
            pill_w = min(w - 8, fm.horizontalAdvance(tag_text) + 12)
            pill_x = max(0.0, min(w - pill_w, pin_x - pill_w / 2.0))
            pill_rect = QRectF(pill_x, 4.0, pill_w, 24.0)

            painter.setPen(QPen(QColor("#00F5D4"), 2))
            painter.drawLine(int(pin_x), 26, int(pin_x), int(bar_y + bar_h))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#00F5D4"))
            painter.drawEllipse(QRectF(pin_x - 4.0, bar_y - 4.0, 8.0, 8.0))

            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#00F5D4"))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, tag_text)

        painter.end()


class HomePageWidget(QWidget):
    """Overview Home Page: Hardware Tier Hero + 4 Quick Status Cards + Top-3 Recommended Models."""

    def __init__(
        self,
        *,
        get_models_dir: Callable[[], Path],
        get_hardware_snapshot: Callable[[], tuple[List[Dict[str, Any]], float, float]],
        get_status_snapshot: Callable[[], Dict[str, Any]],
        on_switch_page: Callable[[int], None],
        on_switch_models_tab: Callable[[int], None],
        on_switch_run_backend: Callable[[int], None],
        on_choose_models_dir: Callable[[], None],
        on_execute_installed: Callable[[str, Any], None],
        on_download_model: Callable[[str, str], None],
        parent=None,
    ):
        super().__init__(parent)
        self.get_models_dir = get_models_dir
        self.get_hardware_snapshot = get_hardware_snapshot
        self.get_status_snapshot = get_status_snapshot
        self.on_switch_page = on_switch_page
        self.on_switch_models_tab = on_switch_models_tab
        self.on_switch_run_backend = on_switch_run_backend
        self.on_choose_models_dir = on_choose_models_dir
        self.on_execute_installed = on_execute_installed
        self.on_download_model = on_download_model

        self._build_ui()
        self.refresh_overview()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 16, 22, 14)
        root.setSpacing(12)

        # 1. Hero Card (~1.3x spacious layout)
        hero = QFrame()
        hero.setMinimumHeight(278)
        hero.setStyleSheet("QFrame { background-color: #101322; border: 1px solid #1E243B; border-radius: 12px; }")
        hl = QHBoxLayout(hero)
        hl.setContentsMargins(28, 24, 28, 24)
        hl.setSpacing(28)

        hero_left = QVBoxLayout()
        hero_left.setSpacing(14)
        self.lbl_hero_headline = QLabel("工作站資源偵測中...")
        self.lbl_hero_headline.setStyleSheet("font-size: 24px; font-weight: bold; color: #FFFFFF; border: none;")
        self.lbl_hero_sub = QLabel(
            "模型權重優先進顯示卡 VRAM，放不下的部分依序卸載到系統記憶體與硬碟；越靠左越快。"
        )
        self.lbl_hero_sub.setWordWrap(True)
        self.lbl_hero_sub.setStyleSheet("font-size: 13px; color: #94A3B8; border: none;")
        self.tier_bar = MemoryTierBar()

        hero_left.addWidget(self.lbl_hero_headline)
        hero_left.addWidget(self.lbl_hero_sub)
        hero_left.addSpacing(4)
        hero_left.addWidget(self.tier_bar)
        hl.addLayout(hero_left, stretch=3)

        # Right hardware spec table
        hero_right = QVBoxLayout()
        hero_right.setSpacing(14)
        self.lbl_spec_gpu = self._spec_row(hero_right, "顯示卡")
        self.lbl_spec_cpu = self._spec_row(hero_right, "處理器")
        self.lbl_spec_ram = self._spec_row(hero_right, "記憶體")

        disk_row = QHBoxLayout()
        k_disk = QLabel("模型磁碟")
        k_disk.setFixedWidth(64)
        k_disk.setStyleSheet("color: #64748B; font-size: 12px; border: none;")
        self.lbl_spec_disk = QLabel("-")
        self.lbl_spec_disk.setStyleSheet("color: #E2E8F0; font-size: 12px; font-weight: bold; border: none;")
        btn_chg_dir = QPushButton("更改")
        btn_chg_dir.setObjectName("LinkBtn")
        btn_chg_dir.clicked.connect(self.on_choose_models_dir)
        disk_row.addWidget(k_disk)
        disk_row.addWidget(self.lbl_spec_disk, stretch=1)
        disk_row.addWidget(btn_chg_dir)
        hero_right.addLayout(disk_row)

        hero_right.addStretch(1)

        btn_recheck = QPushButton("🔄 重新檢測硬體")
        btn_recheck.setObjectName("SubPillBtn")
        btn_recheck.clicked.connect(self.refresh_overview)
        hero_right.addWidget(btn_recheck, alignment=Qt.AlignmentFlag.AlignLeft)
        hl.addLayout(hero_right, stretch=2)

        root.addWidget(hero)

        # 2. Four Quick Status Cards
        cards_row = QHBoxLayout()
        cards_row.setSpacing(10)

        self.card_last_model, self.lbl_card_last = self._quick_card(
            "▶ 延續上次模型", "前往執行控制台", lambda: self.on_switch_page(2)
        )
        self.card_schedule, self.lbl_card_sched = self._quick_card(
            "⏰ nanobot 定時任務", "查看排程與推播", lambda: self.on_switch_page(3)
        )
        self.card_mcp, self.lbl_card_mcp = self._quick_card(
            "🧩 本地 MCP 服務", "查看工具與連線", lambda: (self.on_switch_page(2), self.on_switch_run_backend(2))
        )
        self.card_installed, self.lbl_card_inst = self._quick_card(
            "📦 本機模型庫", "瀏覽已安裝模型", lambda: (self.on_switch_page(1), self.on_switch_models_tab(1))
        )
        for c in (self.card_last_model, self.card_schedule, self.card_mcp, self.card_installed):
            cards_row.addWidget(c, stretch=1)
        root.addLayout(cards_row)

        # 3. Top-3 Hardware-Matched Recommendations
        rec_head = QHBoxLayout()
        lbl_rec = QLabel("⚡ 為這台工作站推薦的主力模型")
        lbl_rec.setStyleSheet("font-size: 14px; font-weight: bold; color: #FFFFFF;")
        btn_all_models = QPushButton("全部模型 →")
        btn_all_models.setObjectName("LinkBtn")
        btn_all_models.clicked.connect(lambda: (self.on_switch_page(1), self.on_switch_models_tab(0)))
        rec_head.addWidget(lbl_rec)
        rec_head.addStretch()
        rec_head.addWidget(btn_all_models)
        root.addLayout(rec_head)

        self.rec_rows_host = QWidget()
        self.rec_rows_layout = QVBoxLayout(self.rec_rows_host)
        self.rec_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rec_rows_layout.setSpacing(8)
        root.addWidget(self.rec_rows_host, stretch=1)

    def _spec_row(self, parent_layout: QVBoxLayout, label: str) -> QLabel:
        row = QHBoxLayout()
        k = QLabel(label)
        k.setFixedWidth(64)
        k.setStyleSheet("color: #64748B; font-size: 12px; border: none;")
        v = QLabel("-")
        v.setWordWrap(True)
        v.setStyleSheet("color: #E2E8F0; font-size: 12px; font-weight: bold; border: none;")
        row.addWidget(k, alignment=Qt.AlignmentFlag.AlignTop)
        row.addWidget(v, stretch=1)
        parent_layout.addLayout(row)
        return v

    def _quick_card(self, title: str, action_hint: str, on_click: Callable[[], None]) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setStyleSheet("QFrame { background-color: #101322; border: 1px solid #1E243B; border-radius: 10px; }")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.setSpacing(4)

        t = QLabel(title)
        t.setStyleSheet("font-size: 12px; font-weight: bold; color: #F8FAFC; border: none;")
        body = QLabel("-")
        body.setWordWrap(True)
        body.setStyleSheet("font-size: 11px; color: #94A3B8; border: none;")
        btn = QPushButton(action_hint)
        btn.setObjectName("LinkBtn")
        btn.clicked.connect(on_click)

        cl.addWidget(t)
        cl.addWidget(body, stretch=1)
        cl.addWidget(btn, alignment=Qt.AlignmentFlag.AlignLeft)
        return card, body

    def refresh_overview(self):
        gpus, total_ram, avail_ram = self.get_hardware_snapshot()
        total_vram = sum(float(g.get("total_gb") or 0.0) for g in gpus)

        models_dir = self.get_models_dir()
        drive = os.path.splitdrive(str(models_dir))[0] or str(models_dir)
        try:
            usage = shutil.disk_usage(str(models_dir if models_dir.exists() else Path(drive + "\\")))
            disk_free_gb = usage.free / (1024 ** 3)
        except Exception:
            disk_free_gb = 0.0

        # Hero headline based on real total VRAM
        if total_vram >= 24.0:
            headline = f"雙卡 {total_vram:.1f} GB VRAM｜流暢執行 35B MoE / 24B 稠密模型"
        elif total_vram >= 15.0:
            headline = f"{total_vram:.1f} GB VRAM｜流暢執行 14B 稠密 / 30B MoE 模型"
        elif total_vram >= 8.0:
            headline = f"{total_vram:.1f} GB VRAM｜流暢執行 8B–12B 模型"
        else:
            headline = "CPU + RAM 模式｜建議執行 4B–8B 輕量量化模型"
        self.lbl_hero_headline.setText(headline)

        gpu_summary = " + ".join(f"{g['name'].replace('NVIDIA GeForce ', '')} ({g.get('total_gb', 0)}G)" for g in gpus) or "未偵測到 NVIDIA GPU"
        self.lbl_spec_gpu.setText(gpu_summary)
        cpu_cores = psutil.cpu_count(logical=False) or 0
        cpu_threads = psutil.cpu_count(logical=True) or 0
        proc_name = platform.processor() or "x86_64 CPU"
        self.lbl_spec_cpu.setText(f"{proc_name[:34]} ({cpu_cores} 核 {cpu_threads} 執行緒)")
        self.lbl_spec_ram.setText(f"{total_ram:.1f} GB RAM（目前可用 {avail_ram:.1f} GB）")
        self.lbl_spec_disk.setText(f"{drive} 剩 {int(disk_free_gb)} GB")

        status = self.get_status_snapshot()
        active_model_name = str(status.get("active_model_name") or "")
        active_model_gb = float(status.get("active_model_gb") or 0.0)
        self.tier_bar.set_metrics(
            vram_gb=total_vram,
            ram_gb=total_ram,
            disk_free_gb=disk_free_gb,
            model_label=active_model_name,
            model_gb=active_model_gb,
        )

        # Quick cards
        self.lbl_card_last.setText(
            f"<b>{active_model_name or '尚未選擇模型'}</b><br>目前後端：{status.get('backend_label', '待命中')}"
        )

        sched_store = load_schedule_store()
        tasks = sched_store.get("tasks") or []
        enabled_tasks = [t for t in tasks if t.get("enabled", True)]
        next_label = format_next_run_label(enabled_tasks[0]) if enabled_tasks else "無啟用排程"
        self.lbl_card_sched.setText(
            f"已啟用 <b>{len(enabled_tasks)}</b> / {len(tasks)} 個任務<br>最近排程：{next_label}"
        )

        mcp_online = bool(status.get("mcp_online"))
        mcp_port = int(status.get("mcp_port") or 8765)
        self.lbl_card_mcp.setText(
            f"{'🟢 在線運行中' if mcp_online else '⚪ 未啟動'} (:{mcp_port})<br>支援檔案 / 網頁 / 數學 / 系統工具"
        )

        llama_list = scan_llama_models(models_dir) if models_dir.exists() else []
        strata_list = scan_strata_models(models_dir) if models_dir.exists() else []
        basalt_list = scan_basalt_models(models_dir) if models_dir.exists() else []
        total_cnt = len(llama_list) + len(strata_list) + len(basalt_list)
        self.lbl_card_inst.setText(
            f"共 <b>{total_cnt}</b> 個可用模型<br>GGUF {len(llama_list)} · Strata {len(strata_list)} · Basalt {len(basalt_list)}"
        )

        # Top-3 Recommended Models
        while self.rec_rows_layout.count():
            w = self.rec_rows_layout.takeAt(0).widget()
            if w:
                w.deleteLater()

        installed_map = {p.name.lower(): p for p in llama_list}
        for entry in CURATED_RECOMMENDATIONS[:3]:
            quants = entry["quants"]
            _, default_fn, default_gb = quants[0]
            ests = estimate_three_engines(f"{entry['name']} {default_fn}", default_gb, gpus, total_ram, avail_ram)

            row_card = QFrame()
            row_card.setStyleSheet("QFrame { background-color: #101322; border: 1px solid #1E243B; border-radius: 10px; }")
            rl = QHBoxLayout(row_card)
            rl.setContentsMargins(14, 10, 14, 10)
            rl.setSpacing(12)

            info = QVBoxLayout()
            info.setSpacing(2)
            tags_str = " · ".join(entry["tags"])
            t_lbl = QLabel(f"<b>{entry['name']}</b>  <span style='color:#00F5D4; font-size:10px;'>[{tags_str}]</span>")
            t_lbl.setStyleSheet("color: #F8FAFC; font-size: 13px; border: none;")
            d_lbl = QLabel(entry["desc"])
            d_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
            info.addWidget(t_lbl)
            info.addWidget(d_lbl)
            rl.addLayout(info, stretch=1)

            combo_q = QComboBox()
            combo_q.setMinimumWidth(215)
            for q_label, fn, sz_gb in quants:
                combo_q.addItem(f"{q_label} · {sz_gb:.1f} GB", (fn, sz_gb))
            rl.addWidget(combo_q)

            capsule_holder = QWidget()
            capsule_layout = QHBoxLayout(capsule_holder)
            capsule_layout.setContentsMargins(0, 0, 0, 0)
            capsule_layout.addWidget(ThreeEngineCapsules(ests))
            rl.addWidget(capsule_holder)

            btn = QPushButton()
            btn.setFixedWidth(122)

            def _sync_row_btn(fn: str, sz_gb: float, target_btn=btn, rid=entry["repo_id"]):
                try:
                    target_btn.clicked.disconnect()
                except Exception:
                    pass
                matched_path = installed_map.get(fn.lower())
                if matched_path is not None:
                    target_btn.setText("▶ 立即執行")
                    target_btn.setStyleSheet(
                        "QPushButton { background-color: #00C2A8; color: #040711; border: none; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 11px; }"
                        "QPushButton:hover { background-color: #00F5D4; }"
                    )
                    target_btn.clicked.connect(lambda _c=False, p=matched_path: self.on_execute_installed("llama", p))
                else:
                    target_btn.setText(f"⬇ 下載 {sz_gb:.1f} GB")
                    target_btn.setStyleSheet(
                        "QPushButton { background-color: #0EA5E9; color: #040711; border: none; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 11px; }"
                        "QPushButton:hover { background-color: #38BDF8; }"
                    )
                    target_btn.clicked.connect(lambda _c=False, r=rid, f=fn: self.on_download_model(r, f))

            def _on_quant_changed(_idx: int, c=combo_q, cl=capsule_layout, mname=entry["name"], sync_fn=_sync_row_btn):
                data = c.currentData()
                if not data:
                    return
                fn, sz_gb = data
                new_ests = estimate_three_engines(f"{mname} {fn}", sz_gb, gpus, total_ram, avail_ram)
                while cl.count():
                    old = cl.takeAt(0).widget()
                    if old:
                        old.deleteLater()
                cl.addWidget(ThreeEngineCapsules(new_ests))
                sync_fn(fn, sz_gb)

            _sync_row_btn(default_fn, default_gb)
            combo_q.currentIndexChanged.connect(_on_quant_changed)

            rl.addWidget(btn)
            self.rec_rows_layout.addWidget(row_card)

        self.rec_rows_layout.addStretch()
