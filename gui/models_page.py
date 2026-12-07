from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.hf_browser import (
    HFRepoFile,
    fetch_hf_repo_tree,
    is_speed_estimable_file,
    launch_powershell_download,
    search_hf_repos,
)
from core.model_scanner import scan_basalt_models, scan_llama_models, scan_strata_models
from core.speed_estimator import EngineSpeedEstimate, estimate_three_engines


CURATED_RECOMMENDATIONS: List[Dict[str, Any]] = [
    {
        "name": "Qwen3.5-35B-A3B",
        "repo_id": "unsloth/Qwen3.5-35B-A3B-GGUF",
        "desc": "MoE 稀疏架構 (256 專家選 8，每次僅啟用 3B)",
        "tags": ["MoE", "Qwen"],
        "quants": [
            ("UD-Q2_K_XL (推薦)", "Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf", 12.2),
            ("Q4_K_M", "Qwen3.5-35B-A3B-Q4_K_M.gguf", 20.2),
            ("Q8_0", "Qwen3.5-35B-A3B-Q8_0.gguf", 36.8),
        ],
    },
    {
        "name": "Gemma-4-26B-A4B",
        "repo_id": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "desc": "Google MoE 稀疏架構 (128 專家選 8，每次啟用 4B)",
        "tags": ["MoE", "Gemma"],
        "quants": [
            ("UD-Q3_K_XL (推薦)", "gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf", 12.1),
            ("Q4_K_M", "gemma-4-26B-A4B-it-Q4_K_M.gguf", 15.8),
            ("Q8_0", "gemma-4-26B-A4B-it-Q8_0.gguf", 27.6),
        ],
    },
    {
        "name": "Qwen3-30B-A3B-Instruct",
        "repo_id": "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
        "desc": "Qwen3 MoE 稀疏架構 (128 專家選 8，每次啟用 3B)",
        "tags": ["MoE", "Qwen"],
        "quants": [
            ("Q4_K_M (推薦)", "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 18.6),
            ("UD-Q2_K_XL", "Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf", 11.4),
        ],
    },
    {
        "name": "Qwen3-14B",
        "repo_id": "unsloth/Qwen3-14B-GGUF",
        "desc": "Qwen3 Dense 稠密架構 (40 層標準 Transformer)",
        "tags": ["Dense", "Qwen"],
        "quants": [
            ("Q4_K_M (推薦)", "Qwen3-14B-Q4_K_M.gguf", 9.0),
            ("Q8_0", "Qwen3-14B-Q8_0.gguf", 15.7),
        ],
    },
    {
        "name": "Gemma-4-31B",
        "repo_id": "unsloth/gemma-4-31B-it-GGUF",
        "desc": "Google Gemma4 Dense 稠密旗艦架構 (雙卡或 RAM 卸載)",
        "tags": ["Dense", "Gemma"],
        "quants": [
            ("UD-Q2_K_XL (推薦)", "gemma-4-31B-it-UD-Q2_K_XL.gguf", 11.2),
            ("Q4_K_M", "gemma-4-31B-it-Q4_K_M.gguf", 18.9),
        ],
    },
    {
        "name": "Qwen3-8B",
        "repo_id": "unsloth/Qwen3-8B-GGUF",
        "desc": "Qwen3 Dense 輕量稠密架構 (36 層 GQA)",
        "tags": ["Dense", "Qwen"],
        "quants": [
            ("Q4_K_M (推薦)", "Qwen3-8B-Q4_K_M.gguf", 5.0),
            ("Q8_0", "Qwen3-8B-Q8_0.gguf", 8.7),
        ],
    },
]


class HFRepoSearchWorker(QThread):
    results_signal = pyqtSignal(list, str)

    def __init__(self, query: str, limit: int = 24, token: Optional[str] = None):
        super().__init__()
        self.query = query.strip()
        self.limit = int(limit)
        self.token = token

    def run(self):
        try:
            items = search_hf_repos(self.query, limit=self.limit, token=self.token)
            self.results_signal.emit(items, "")
        except Exception as exc:
            self.results_signal.emit([], str(exc))


class HFRepoTreeWorker(QThread):
    tree_signal = pyqtSignal(str, list, object, str)

    def __init__(self, repo_id: str, token: Optional[str] = None):
        super().__init__()
        self.repo_id = repo_id
        self.token = token

    def run(self):
        try:
            files, cfg = fetch_hf_repo_tree(self.repo_id, token=self.token)
            self.tree_signal.emit(self.repo_id, files, cfg, "")
        except Exception as exc:
            self.tree_signal.emit(self.repo_id, [], None, str(exc))


class HFBackgroundDownloadWorker(QThread):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int, str)
    done_signal = pyqtSignal(bool, str)

    def __init__(
        self,
        repo_id: str,
        filenames: List[str],
        dest_dir: Path,
        python_exe: Path | str,
        token: Optional[str] = None,
    ):
        super().__init__()
        self.repo_id = repo_id
        self.filenames = filenames
        self.dest_dir = dest_dir
        self.python_exe = python_exe
        self.token = token
        self.proc: Optional[subprocess.Popen[str]] = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass

    def run(self):
        try:
            self.dest_dir.mkdir(parents=True, exist_ok=True)
            py_exe = shutil.which("python") if getattr(sys, "frozen", False) else self.python_exe
            if getattr(sys, "frozen", False) and not py_exe:
                import time
                from huggingface_hub import hf_hub_download
                from tqdm.auto import tqdm as _BaseTqdm

                outer = self

                class _FrozenTqdm(_BaseTqdm):
                    def __init__(self, *a, **kw):
                        kw["disable"] = False
                        super().__init__(*a, **kw)
                        self._last_emit = 0.0
                        self._t0 = time.monotonic()

                    def display(self, msg=None, pos=None):
                        return None

                    def update(self, n=1):
                        super().update(n)
                        now = time.monotonic()
                        if self.total and (now - self._last_emit >= 0.25 or self.n >= self.total):
                            self._last_emit = now
                            dt = max(0.05, now - self._t0)
                            pct = min(100.0, (self.n / self.total) * 100.0)
                            done_mb = self.n / 1048576.0
                            tot_mb = self.total / 1048576.0
                            spd = done_mb / dt
                            outer.progress_signal.emit(int(round(pct)), f"{pct:.1f}% · {done_mb/1024:.2f} / {tot_mb/1024:.2f} GB · {spd:.1f} MB/s")

                repo_folder_name = self.repo_id.replace("/", "__")
                dl_root = str(self.dest_dir / repo_folder_name) if len(self.filenames) > 1 else str(self.dest_dir)
                for fn in self.filenames:
                    if self._cancelled:
                        self.done_signal.emit(False, f"⏹ 已取消下載：{self.repo_id}")
                        return
                    self.log_signal.emit(f"DOWNLOADING: {fn}")
                    out = hf_hub_download(repo_id=self.repo_id, filename=fn, local_dir=dl_root, token=self.token or None, tqdm_class=_FrozenTqdm)
                    self.log_signal.emit(f"SAVED: {out}")
                self.done_signal.emit(True, f"✅ 下載完成：{self.repo_id} ({len(self.filenames)} 檔) -> {self.dest_dir}")
                return

            self.proc = launch_powershell_download(
                self.repo_id,
                self.filenames,
                self.dest_dir,
                python_exe=py_exe,
                token=self.token,
            )
            if self.proc.stdout is not None:
                for line in self.proc.stdout:
                    text = line.strip()
                    if not text:
                        continue
                    if text.startswith("PROGRESS:"):
                        parts = text.split(":")
                        if len(parts) >= 5:
                            try:
                                pct = float(parts[1])
                                done_mb = float(parts[2])
                                tot_mb = float(parts[3])
                                spd = float(parts[4])
                                msg = f"{pct:.1f}% · {done_mb/1024:.2f} / {tot_mb/1024:.2f} GB · {spd:.1f} MB/s"
                                self.progress_signal.emit(int(round(pct)), msg)
                                continue
                            except ValueError:
                                pass
                    self.log_signal.emit(text)
            rc = self.proc.wait()
            if self._cancelled:
                self.done_signal.emit(False, f"⏹ 已取消下載：{self.repo_id}")
            elif rc == 0:
                self.done_signal.emit(True, f"✅ 下載完成：{self.repo_id} ({len(self.filenames)} 檔) -> {self.dest_dir}")
            else:
                self.done_signal.emit(False, f"❌ PowerShell 下載失敗 (exit {rc})：{self.repo_id}")
        except Exception as exc:
            self.done_signal.emit(False, f"❌ 下載例外：{exc}")


def _capsule_colors(tier: str) -> tuple[str, str, str]:
    if tier == "green":
        return "#0D2B24", "#10B981", "#34D399"
    if tier == "yellow":
        return "#2D2209", "#F59E0B", "#FBBF24"
    return "#33111B", "#EF4444", "#FB7185"


class ThreeEngineCapsules(QWidget):
    """Compact 3-engine tok/s pill capsules: [L xx] [S xx] [B xx]."""

    def __init__(self, estimates: Dict[str, EngineSpeedEstimate], parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        for key, full_name in (("llama", "llama.cpp"), ("strata", "Strata"), ("basalt", "Basalt")):
            est = estimates.get(key)
            if est is None:
                continue
            bg, border, fg = _capsule_colors(est.tier)
            pill = QLabel(est.badge_text)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setFixedHeight(23)
            pill.setMinimumWidth(68)
            pill.setToolTip(f"<b>{full_name}</b> (單位: tokens/sec)<br>{est.note}")
            pill.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
                "border-radius: 11px; padding: 0px 7px; font-size: 10px; font-weight: bold;"
            )
            row.addWidget(pill)


class ModelsCenterWidget(QWidget):
    """3-tab Models Hub: 推薦模型 / 已安裝 / 內建 Hugging Face 完整倉庫瀏覽 + PowerShell 背景下載."""

    def __init__(
        self,
        *,
        get_models_dir: Callable[[], Path],
        get_hardware_snapshot: Callable[[], tuple[List[Dict[str, Any]], float, float]],
        on_choose_models_dir: Callable[[], None],
        on_execute_installed: Callable[[str, Any], None],
        on_log: Callable[[str], None],
        on_refresh_models: Callable[[], None],
        get_hf_token: Callable[[], str],
        set_hf_token: Callable[[str], None],
        parent=None,
    ):
        super().__init__(parent)
        self.get_models_dir = get_models_dir
        self.get_hardware_snapshot = get_hardware_snapshot
        self.on_choose_models_dir = on_choose_models_dir
        self.on_execute_installed = on_execute_installed
        self.on_log = on_log
        self.on_refresh_models = on_refresh_models
        self.get_hf_token = get_hf_token
        self.set_hf_token = set_hf_token

        self._search_worker: Optional[HFRepoSearchWorker] = None
        self._tree_worker: Optional[HFRepoTreeWorker] = None
        self._dl_workers: List[HFBackgroundDownloadWorker] = []
        self._dl_state: Dict[tuple[str, str], Dict[str, Any]] = {}
        self._row_progress_widgets: Dict[tuple[str, str], tuple[QProgressBar, QLabel, QPushButton]] = {}

        self._cur_repo_id: str = ""
        self._cur_repo_files: List[HFRepoFile] = []
        self._cur_repo_config: Optional[Dict[str, Any]] = None
        self._cur_rec_filter: str = "適合我的模型"
        self._cur_tree_filter: str = "全部"

        self._build_ui()
        self.refresh_recommended()
        self.refresh_installed()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 14)
        root.setSpacing(10)

        # Header + Top Tabs
        top_bar = QHBoxLayout()
        title = QLabel("📦 模型中心")
        title.setStyleSheet("font-size: 17px; font-weight: bold; color: #FFFFFF;")
        top_bar.addWidget(title)
        top_bar.addSpacing(14)

        self.sub_tab_group = QButtonGroup(self)
        self.sub_tab_group.setExclusive(True)
        self.sub_tab_buttons: List[QPushButton] = []
        for idx, label in enumerate(("推薦模型", "已安裝 (0)", "Hugging Face")):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background: transparent; color: #94A3B8; border: none; border-bottom: 2px solid transparent; padding: 6px 12px; font-size: 13px; font-weight: bold; }"
                "QPushButton:hover { color: #FFFFFF; }"
                "QPushButton:checked { color: #FFFFFF; border-bottom: 2px solid #00F5D4; }"
            )
            btn.clicked.connect(lambda _c=False, i=idx: self.switch_sub_tab(i))
            self.sub_tab_group.addButton(btn, idx)
            self.sub_tab_buttons.append(btn)
            top_bar.addWidget(btn)

        top_bar.addStretch()

        # Capsule legend
        legend = QLabel("引擎推估: L=llama.cpp  S=Strata  B=Basalt  |  🔴<20  🟡20-50  🟢≥51 tok/s")
        legend.setStyleSheet("color: #717B9E; font-size: 10px;")
        top_bar.addWidget(legend)
        top_bar.addSpacing(10)

        btn_folder = QPushButton("📁 切換模型目錄")
        btn_folder.setObjectName("SubPillBtn")
        btn_folder.clicked.connect(self.on_choose_models_dir)
        top_bar.addWidget(btn_folder)
        root.addLayout(top_bar)

        self.sub_stack = QStackedWidget()
        root.addWidget(self.sub_stack, stretch=1)

        self.sub_stack.addWidget(self._build_recommended_tab())
        self.sub_stack.addWidget(self._build_installed_tab())
        self.sub_stack.addWidget(self._build_hf_tab())

        # Minimal footer showing target download directory
        dl_bar = QFrame()
        dl_bar.setStyleSheet("background-color: #0D0F1C; border: 1px solid #1C2035; border-radius: 8px;")
        dl_layout = QHBoxLayout(dl_bar)
        dl_layout.setContentsMargins(12, 6, 12, 6)
        self.lbl_dl_status = QLabel(f"背景下載目標目錄：{self.get_models_dir()}")
        self.lbl_dl_status.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
        dl_layout.addWidget(self.lbl_dl_status, stretch=1)
        root.addWidget(dl_bar)

        self.sub_tab_buttons[0].setChecked(True)
        self.sub_stack.setCurrentIndex(0)

    def switch_sub_tab(self, idx: int):
        if 0 <= idx < len(self.sub_tab_buttons):
            self.sub_tab_buttons[idx].setChecked(True)
            self.sub_stack.setCurrentIndex(idx)
        if idx == 1:
            self.refresh_installed()
        elif idx == 0:
            self.refresh_recommended()
        elif idx == 2 and hasattr(self, "list_hf_repos") and self.list_hf_repos.count() == 0:
            self.search_hf()

    # ------------------------------------------------------------------
    # Tab 0: Recommended
    # ------------------------------------------------------------------
    def _build_recommended_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(8)

        filter_row = QHBoxLayout()
        self.rec_filter_group = QButtonGroup(self)
        self.rec_filter_group.setExclusive(True)
        for idx, tag in enumerate(("適合我的模型", "全部", "MoE", "Dense", "Qwen", "Gemma")):
            b = QPushButton(tag)
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(
                "QPushButton { background: #141728; color: #94A3B8; border: 1px solid #262C47; border-radius: 13px; padding: 4px 12px; font-size: 11px; }"
                "QPushButton:checked { background: #1E132B; color: #00F5D4; border: 1px solid #00F5D4; font-weight: bold; }"
            )
            if idx == 0:
                b.setChecked(True)
            b.clicked.connect(lambda _c=False, t=tag: self._set_rec_filter(t))
            self.rec_filter_group.addButton(b)
            filter_row.addWidget(b)
        filter_row.addStretch()
        v.addLayout(filter_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            "QScrollArea { border: 1px solid #1C2035; border-radius: 8px; background-color: #08090F; }"
            "QScrollArea > QWidget > QWidget { background-color: #08090F; }"
        )
        self.rec_container = QWidget()
        self.rec_container.setStyleSheet("background-color: #08090F;")
        self.rec_list_layout = QVBoxLayout(self.rec_container)
        self.rec_list_layout.setContentsMargins(8, 8, 8, 8)
        self.rec_list_layout.setSpacing(8)
        scroll.setWidget(self.rec_container)
        v.addWidget(scroll, stretch=1)
        return w

    def _set_rec_filter(self, tag: str):
        self._cur_rec_filter = tag
        self.refresh_recommended()

    def _clear_layout(self, layout: QVBoxLayout):
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def refresh_recommended(self):
        self._clear_layout(self.rec_list_layout)
        gpus, total_ram, avail_ram = self.get_hardware_snapshot()
        models_dir = self.get_models_dir()
        installed_names = {p.name.lower() for p in scan_llama_models(models_dir)} if models_dir.exists() else set()

        for entry in CURATED_RECOMMENDATIONS:
            if self._cur_rec_filter not in ("全部", "適合我的模型") and self._cur_rec_filter not in entry["tags"]:
                continue

            quants = entry["quants"]
            _, default_fn, default_gb = quants[0]
            ests = estimate_three_engines(entry["name"], default_gb, gpus, total_ram, avail_ram)
            if self._cur_rec_filter == "適合我的模型" and ests["llama"].oob:
                continue

            card = QFrame()
            card.setStyleSheet("QFrame { background-color: #101322; border: 1px solid #1E243B; border-radius: 10px; }")
            row = QHBoxLayout(card)
            row.setContentsMargins(14, 10, 14, 10)
            row.setSpacing(12)

            info_col = QVBoxLayout()
            info_col.setSpacing(3)
            tags_str = " · ".join(entry["tags"])
            title_lbl = QLabel(
                f"<b>{entry['name']}</b>  "
                f"<span style='color:#00F5D4; font-size:10px;'>[{tags_str}]</span>  "
                f"<span style='color:#64748B; font-size:10px;'>{entry['repo_id']}</span>"
            )
            title_lbl.setStyleSheet("color: #F8FAFC; font-size: 13px; border: none;")
            desc_lbl = QLabel(entry["desc"])
            desc_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
            info_col.addWidget(title_lbl)
            info_col.addWidget(desc_lbl)
            row.addLayout(info_col, stretch=1)

            combo_q = QComboBox()
            combo_q.setMinimumWidth(215)
            for q_label, fn, sz_gb in quants:
                combo_q.addItem(f"{q_label} · {sz_gb:.1f} GB", (fn, sz_gb))
            row.addWidget(combo_q)

            capsule_holder = QWidget()
            capsule_layout = QHBoxLayout(capsule_holder)
            capsule_layout.setContentsMargins(0, 0, 0, 0)
            capsule_layout.addWidget(ThreeEngineCapsules(ests))
            row.addWidget(capsule_holder)

            is_installed = default_fn.lower() in installed_names
            btn_dl = QPushButton("▶ 立即執行" if is_installed else f"⬇ 下載 {default_gb:.1f} GB")
            btn_dl.setFixedWidth(122)
            if is_installed:
                btn_dl.setStyleSheet(
                    "QPushButton { background-color: #00C2A8; color: #040711; border: none; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 11px; }"
                    "QPushButton:hover { background-color: #00F5D4; }"
                )
            else:
                btn_dl.setStyleSheet(
                    "QPushButton { background-color: #0EA5E9; color: #040711; border: none; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 11px; }"
                    "QPushButton:hover { background-color: #38BDF8; }"
                )

            def _on_quant_changed(_idx: int, c=combo_q, ch=capsule_layout, mname=entry["name"], b=btn_dl):
                fn_sz = c.currentData()
                if not fn_sz:
                    return
                fn, sz_gb = fn_sz
                new_ests = estimate_three_engines(f"{mname} {fn}", sz_gb, gpus, total_ram, avail_ram)
                while ch.count():
                    old = ch.takeAt(0).widget()
                    if old:
                        old.deleteLater()
                ch.addWidget(ThreeEngineCapsules(new_ests))
                if fn.lower() in installed_names:
                    b.setText("▶ 立即執行")
                else:
                    b.setText(f"⬇ 下載 {sz_gb:.1f} GB")

            combo_q.currentIndexChanged.connect(_on_quant_changed)

            def _on_rec_click(_checked=False, rid=entry["repo_id"], c=combo_q):
                fn_sz = c.currentData()
                if not fn_sz:
                    return
                fn, _ = fn_sz
                self.start_background_download(rid, [fn])

            btn_dl.clicked.connect(_on_rec_click)

            btn_repo = QPushButton("倉庫")
            btn_repo.setObjectName("SubPillBtn")
            btn_repo.setFixedWidth(56)
            btn_repo.clicked.connect(lambda _c=False, rid=entry["repo_id"]: self.open_hf_repo_in_tab(rid))

            row.addWidget(btn_dl)
            row.addWidget(btn_repo)
            self.rec_list_layout.addWidget(card)

        self.rec_list_layout.addStretch()

    # ------------------------------------------------------------------
    # Tab 1: Installed
    # ------------------------------------------------------------------
    def _build_installed_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(8)

        bar = QHBoxLayout()
        self.lbl_inst_dir = QLabel(f"掃描目錄：{self.get_models_dir()}")
        self.lbl_inst_dir.setStyleSheet("color: #8C9BAE; font-size: 11px;")
        btn_rescan = QPushButton("🔄 重新掃描")
        btn_rescan.setObjectName("SubPillBtn")
        btn_rescan.clicked.connect(self.refresh_installed)
        bar.addWidget(self.lbl_inst_dir, stretch=1)
        bar.addWidget(btn_rescan)
        v.addLayout(bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            "QScrollArea { border: 1px solid #1C2035; border-radius: 8px; background-color: #08090F; }"
            "QScrollArea > QWidget > QWidget { background-color: #08090F; }"
        )
        self.inst_container = QWidget()
        self.inst_container.setStyleSheet("background-color: #08090F;")
        self.inst_list_layout = QVBoxLayout(self.inst_container)
        self.inst_list_layout.setContentsMargins(8, 8, 8, 8)
        self.inst_list_layout.setSpacing(8)
        scroll.setWidget(self.inst_container)
        v.addWidget(scroll, stretch=1)
        return w

    def refresh_installed(self):
        self._clear_layout(self.inst_list_layout)
        models_dir = self.get_models_dir()
        if hasattr(self, "lbl_inst_dir"):
            self.lbl_inst_dir.setText(f"掃描目錄：{models_dir}")

        gpus, total_ram, avail_ram = self.get_hardware_snapshot()
        items: List[Dict[str, Any]] = []

        if models_dir.exists():
            for p in scan_llama_models(models_dir):
                sz_gb = p.stat().st_size / (1024 ** 3)
                items.append({
                    "engine": "llama",
                    "name": p.name,
                    "subtitle": f"GGUF · {sz_gb:.2f} GB · {p.parent.name}",
                    "size_gb": sz_gb,
                    "path": p,
                    "payload": p,
                })
            for s in scan_strata_models(models_dir):
                p = Path(s["path"])
                sz_gb = float(s.get("size_gb") or 0.0)
                items.append({
                    "engine": "strata",
                    "name": s["name"],
                    "subtitle": f"Strata ({s.get('mode', 'pack')}) · {sz_gb:.2f} GB",
                    "size_gb": sz_gb,
                    "path": p,
                    "payload": s,
                })
            for b in scan_basalt_models(models_dir):
                p = Path(b["path"])
                sz_gb = float(b.get("size_gb") or 0.0)
                items.append({
                    "engine": "basalt",
                    "name": b["name"],
                    "subtitle": f"Basalt ({b.get('kind', 'file')}) · {sz_gb:.2f} GB",
                    "size_gb": sz_gb,
                    "path": p,
                    "payload": b,
                })

        self.sub_tab_buttons[1].setText(f"已安裝 ({len(items)})")

        if not items:
            empty = QLabel("目前設定的模型目錄內尚未偵測到 GGUF / Strata / Basalt 模型。")
            empty.setStyleSheet("color: #64748B; padding: 24px; font-size: 13px;")
            self.inst_list_layout.addWidget(empty)
            self.inst_list_layout.addStretch()
            return

        for item in items:
            card = QFrame()
            card.setStyleSheet("QFrame { background-color: #101322; border: 1px solid #1E243B; border-radius: 10px; }")
            row = QHBoxLayout(card)
            row.setContentsMargins(14, 10, 14, 10)
            row.setSpacing(10)

            info = QVBoxLayout()
            info.setSpacing(2)
            lbl_name = QLabel(f"<b>{item['name']}</b>")
            lbl_name.setStyleSheet("color: #F8FAFC; font-size: 13px; border: none;")
            lbl_sub = QLabel(item["subtitle"])
            lbl_sub.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
            info.addWidget(lbl_name)
            info.addWidget(lbl_sub)
            row.addLayout(info, stretch=1)

            ests = estimate_three_engines(item["name"], item["size_gb"], gpus, total_ram, avail_ram)
            row.addWidget(ThreeEngineCapsules(ests))

            btn_open = QPushButton("開啟位置")
            btn_open.setObjectName("SubPillBtn")
            btn_open.clicked.connect(lambda _c=False, p=item["path"]: self._reveal_path(p))

            btn_del = QPushButton("刪除")
            btn_del.setObjectName("SubPillBtn")
            btn_del.clicked.connect(lambda _c=False, it=item: self._delete_installed(it))

            btn_run = QPushButton("執行")
            btn_run.setStyleSheet(
                "QPushButton { background-color: #00C2A8; color: #040711; border: none; border-radius: 6px; padding: 5px 14px; font-weight: bold; font-size: 11px; }"
                "QPushButton:hover { background-color: #00F5D4; }"
            )
            btn_run.clicked.connect(lambda _c=False, it=item: self.on_execute_installed(it["engine"], it["payload"]))

            row.addWidget(btn_open)
            row.addWidget(btn_del)
            row.addWidget(btn_run)
            self.inst_list_layout.addWidget(card)

        self.inst_list_layout.addStretch()

    def _reveal_path(self, path: Path):
        target = path if path.is_dir() else path.parent
        if target.exists() and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            os.startfile(str(target))

    def _delete_installed(self, item: Dict[str, Any]):
        p: Path = item["path"]
        reply = QMessageBox.question(
            self,
            "確認刪除模型",
            f"確定要從磁碟永久刪除嗎？\n{p}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
            self.on_log(f"🗑️ 已刪除本地模型：{p.name}")
            self.on_refresh_models()
            self.refresh_installed()
        except Exception as exc:
            QMessageBox.warning(self, "刪除失敗", str(exc))

    # ------------------------------------------------------------------
    # Tab 2: Hugging Face In-App Browser + Repo Tree
    # ------------------------------------------------------------------
    def _build_hf_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(8)

        self.hf_stack = QStackedWidget()
        v.addWidget(self.hf_stack, stretch=1)

        # Sub-view 0: Search Repo List
        page_search = QWidget()
        sv = QVBoxLayout(page_search)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(8)

        search_row = QHBoxLayout()
        self.edit_hf_search = QLineEdit()
        self.edit_hf_search.setPlaceholderText("輸入 HuggingFace 模型或作者（例如: unsloth/Qwen3.5、gguf、mmproj、MTP）...")
        self.edit_hf_search.returnPressed.connect(self.search_hf)
        self.edit_hf_token = QLineEdit(self.get_hf_token())
        self.edit_hf_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_hf_token.setPlaceholderText("HF Token (選填)")
        self.edit_hf_token.setFixedWidth(150)
        self.edit_hf_token.editingFinished.connect(lambda: self.set_hf_token(self.edit_hf_token.text().strip()))
        self.btn_hf_search = QPushButton("🔍 搜尋 HF")
        self.btn_hf_search.setObjectName("PillBtn")
        self.btn_hf_search.clicked.connect(self.search_hf)
        search_row.addWidget(self.edit_hf_search, stretch=1)
        search_row.addWidget(self.edit_hf_token)
        search_row.addWidget(self.btn_hf_search)
        sv.addLayout(search_row)

        quick_row = QHBoxLayout()
        for q in ("unsloth gguf", "Qwen3.5 gguf", "gemma-4 gguf", "mmproj", "MTP", "strata"):
            qb = QPushButton(q)
            qb.setObjectName("SubPillBtn")
            qb.clicked.connect(lambda _c=False, kw=q: self._quick_hf_search(kw))
            quick_row.addWidget(qb)
        quick_row.addStretch()
        sv.addLayout(quick_row)

        self.list_hf_repos = QListWidget()
        self.list_hf_repos.setStyleSheet(
            "QListWidget { background-color: #08090F; border: 1px solid #1C2035; border-radius: 8px; color: #E2E8F0; font-size: 12px; padding: 6px; }"
            "QListWidget::item { padding: 8px; border-bottom: 1px solid #15192B; }"
            "QListWidget::item:selected { background-color: #1A1E36; color: #00F5D4; }"
        )
        self.list_hf_repos.itemDoubleClicked.connect(self._open_selected_repo_item)
        sv.addWidget(self.list_hf_repos, stretch=1)

        foot = QHBoxLayout()
        self.lbl_hf_search_status = QLabel("搜尋後雙擊項目或點右側按鈕，即可直接在 App 內打開完整模型倉庫。")
        self.lbl_hf_search_status.setStyleSheet("color: #00F5D4; font-size: 11px;")
        btn_enter_repo = QPushButton("📂 進入完整模型倉庫")
        btn_enter_repo.setStyleSheet(
            "QPushButton { background-color: #00C2A8; color: #040711; border: none; border-radius: 6px; padding: 5px 14px; font-weight: bold; font-size: 11px; }"
            "QPushButton:hover { background-color: #00F5D4; }"
        )
        btn_enter_repo.clicked.connect(self._open_selected_repo_item)
        foot.addWidget(self.lbl_hf_search_status, stretch=1)
        foot.addWidget(btn_enter_repo)
        sv.addLayout(foot)

        # Sub-view 1: Full Repo Tree View
        page_tree = QWidget()
        tv = QVBoxLayout(page_tree)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(8)

        tree_head = QHBoxLayout()
        btn_back = QPushButton("← 返回搜尋列表")
        btn_back.setObjectName("SubPillBtn")
        btn_back.clicked.connect(lambda: self.hf_stack.setCurrentIndex(0))
        self.lbl_repo_title = QLabel("倉庫檔案")
        self.lbl_repo_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #00F5D4;")
        self.btn_dl_all_weights = QPushButton("⬇ 背景下載全部權重檔")
        self.btn_dl_all_weights.setObjectName("SubPillBtn")
        self.btn_dl_all_weights.clicked.connect(self._download_all_repo_weights)
        tree_head.addWidget(btn_back)
        tree_head.addSpacing(8)
        tree_head.addWidget(self.lbl_repo_title, stretch=1)
        tree_head.addWidget(self.btn_dl_all_weights)
        tv.addLayout(tree_head)

        cat_row = QHBoxLayout()
        self.tree_filter_group = QButtonGroup(self)
        self.tree_filter_group.setExclusive(True)
        for idx, cname in enumerate(("全部", "模型權重", "mmproj", "MTP", "Strata/Pack", "設定/其他")):
            cb = QPushButton(cname)
            cb.setCheckable(True)
            cb.setStyleSheet(
                "QPushButton { background: #141728; color: #94A3B8; border: 1px solid #262C47; border-radius: 12px; padding: 3px 10px; font-size: 11px; }"
                "QPushButton:checked { background: #1E132B; color: #00F5D4; border: 1px solid #00F5D4; font-weight: bold; }"
            )
            if idx == 0:
                cb.setChecked(True)
            cb.clicked.connect(lambda _c=False, c=cname: self._set_tree_filter(c))
            self.tree_filter_group.addButton(cb)
            cat_row.addWidget(cb)
        cat_row.addStretch()
        tv.addLayout(cat_row)

        tree_scroll = QScrollArea()
        tree_scroll.setWidgetResizable(True)
        tree_scroll.setStyleSheet(
            "QScrollArea { border: 1px solid #1C2035; border-radius: 8px; background-color: #08090F; }"
            "QScrollArea > QWidget > QWidget { background-color: #08090F; }"
        )
        self.tree_container = QWidget()
        self.tree_container.setStyleSheet("background-color: #08090F;")
        self.tree_list_layout = QVBoxLayout(self.tree_container)
        self.tree_list_layout.setContentsMargins(8, 8, 8, 8)
        self.tree_list_layout.setSpacing(6)
        tree_scroll.setWidget(self.tree_container)
        tv.addWidget(tree_scroll, stretch=1)

        self.hf_stack.addWidget(page_search)
        self.hf_stack.addWidget(page_tree)
        return w

    def _quick_hf_search(self, kw: str):
        self.edit_hf_search.setText(kw)
        self.search_hf()

    def search_hf(self):
        if self._search_worker is not None and self._search_worker.isRunning():
            return
        query = self.edit_hf_search.text().strip() or "gguf"
        self.btn_hf_search.setEnabled(False)
        self.lbl_hf_search_status.setText(f"⏳ 正在搜尋 HuggingFace '{query}' ...")
        self._search_worker = HFRepoSearchWorker(query, limit=24, token=self.get_hf_token() or None)
        self._search_worker.results_signal.connect(self._on_hf_search_done)
        self._search_worker.start()

    def _on_hf_search_done(self, items: list, err: str):
        self._search_worker = None
        self.btn_hf_search.setEnabled(True)
        self.list_hf_repos.clear()
        if err:
            self.lbl_hf_search_status.setText(f"❌ 查詢失敗：{err}")
            return
        for row in items:
            item = QListWidgetItem(
                f"📦 {row['id']}   |   ⬇ {row['downloads']:,}   ♥ {row['likes']}   [{row['pipeline_tag']}]"
            )
            item.setData(Qt.ItemDataRole.UserRole, row["id"])
            self.list_hf_repos.addItem(item)
        self.lbl_hf_search_status.setText(f"✅ 找到 {len(items)} 筆倉庫（雙擊或點「進入完整模型倉庫」查看模型 / mmproj / MTP）。")

    def _open_selected_repo_item(self, *args):
        cur = self.list_hf_repos.currentItem()
        if cur is None:
            return
        repo_id = cur.data(Qt.ItemDataRole.UserRole)
        if repo_id:
            self.open_hf_repo_in_tab(str(repo_id))

    def open_hf_repo_in_tab(self, repo_id: str):
        self.switch_sub_tab(2)
        self.hf_stack.setCurrentIndex(1)
        self._cur_repo_id = repo_id
        self.lbl_repo_title.setText(f"⏳ 正在讀取完整倉庫：{repo_id} ...")
        self._clear_layout(self.tree_list_layout)
        if self._tree_worker is not None and self._tree_worker.isRunning():
            self._tree_worker.quit()
        self._tree_worker = HFRepoTreeWorker(repo_id, token=self.get_hf_token() or None)
        self._tree_worker.tree_signal.connect(self._on_repo_tree_loaded)
        self._tree_worker.start()

    def _on_repo_tree_loaded(self, repo_id: str, files: list, config_data: Any, err: str):
        if repo_id != self._cur_repo_id:
            return
        if err:
            self.lbl_repo_title.setText(f"❌ 讀取失敗：{repo_id} ({err})")
            return
        self._cur_repo_files = files
        self._cur_repo_config = config_data if isinstance(config_data, dict) else None
        self.lbl_repo_title.setText(f"📂 {repo_id}  （共 {len(files)} 個檔案）")
        self._render_repo_tree()

    def _set_tree_filter(self, cname: str):
        self._cur_tree_filter = cname
        self._render_repo_tree()

    def _render_repo_tree(self):
        self._row_progress_widgets.clear()
        self._clear_layout(self.tree_list_layout)
        gpus, total_ram, avail_ram = self.get_hardware_snapshot()

        cat_map = {
            "模型權重": {"model_weight"},
            "mmproj": {"mmproj"},
            "MTP": {"mtp"},
            "Strata/Pack": {"strata_pack"},
            "設定/其他": {"config", "other"},
        }
        allowed = cat_map.get(self._cur_tree_filter)

        role_badge_map = {
            "model_weight": ("模型權重", "#132A3E", "#38BDF8"),
            "mmproj": ("視覺 mmproj", "#2A1B3D", "#C084FC"),
            "mtp": ("MTP 加速", "#1F2D18", "#A3E635"),
            "strata_pack": ("Strata/Pack", "#2B1538", "#F472B6"),
            "config": ("設定檔", "#1E293B", "#94A3B8"),
            "other": ("其他", "#1E293B", "#94A3B8"),
        }

        for f in self._cur_repo_files:
            if allowed is not None and f.category not in allowed:
                continue

            row_frame = QFrame()
            row_frame.setStyleSheet("QFrame { background-color: #101322; border: 1px solid #1C2238; border-radius: 8px; }")
            row_outer = QVBoxLayout(row_frame)
            row_outer.setContentsMargins(10, 7, 10, 7)
            row_outer.setSpacing(5)

            row = QHBoxLayout()
            row.setSpacing(8)

            badge_text, b_bg, b_fg = role_badge_map.get(f.category, ("檔案", "#1E293B", "#94A3B8"))
            badge = QLabel(badge_text)
            badge.setFixedWidth(74)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(
                f"background: {b_bg}; color: {b_fg}; border-radius: 4px; padding: 2px 5px; font-size: 10px; font-weight: bold; border: none;"
            )
            row.addWidget(badge)

            path_lbl = QLabel(f"{f.path}   <span style='color:#64748B;'>({f.size_text})</span>")
            path_lbl.setStyleSheet("color: #E2E8F0; font-size: 11px; border: none;")
            path_lbl.setWordWrap(True)
            row.addWidget(path_lbl, stretch=1)

            if is_speed_estimable_file(f.category, f.path):
                ests = estimate_three_engines(
                    f"{self._cur_repo_id} {f.path}",
                    max(0.1, f.size_gb),
                    gpus,
                    total_ram,
                    avail_ram,
                    config=self._cur_repo_config,
                )
                row.addWidget(ThreeEngineCapsules(ests))

            btn_dl = QPushButton("⬇ 下載")
            btn_dl.setFixedWidth(82)

            pbar = QProgressBar()
            pbar.setFixedHeight(6)
            pbar.setRange(0, 100)
            pbar.setValue(0)
            pbar.setTextVisible(False)
            pbar.setStyleSheet(
                "QProgressBar { background: #1A1D2E; border: none; border-radius: 3px; }"
                "QProgressBar::chunk { background: #00F5D4; border-radius: 3px; }"
            )
            plbl = QLabel("")
            plbl.setStyleSheet("color: #00F5D4; font-size: 10px; border: none;")

            dl_key = (self._cur_repo_id, f.path)
            self._row_progress_widgets[dl_key] = (pbar, plbl, btn_dl)
            self._sync_row_download_ui(dl_key)

            btn_dl.clicked.connect(lambda _c=False, k=dl_key: self._on_row_dl_btn_clicked(k))
            row.addWidget(btn_dl)
            row_outer.addLayout(row)

            prog_row = QHBoxLayout()
            prog_row.setContentsMargins(82, 0, 0, 0)
            prog_row.setSpacing(8)
            prog_row.addWidget(pbar, stretch=1)
            prog_row.addWidget(plbl)
            row_outer.addLayout(prog_row)

            self.tree_list_layout.addWidget(row_frame)

        self.tree_list_layout.addStretch()

    def _sync_row_download_ui(self, dl_key: tuple[str, str]):
        widgets = self._row_progress_widgets.get(dl_key)
        if not widgets:
            return
        pbar, plbl, btn = widgets
        state = self._dl_state.get(dl_key)
        if state and state.get("active"):
            pbar.setValue(int(state.get("pct", 0)))
            pbar.show()
            plbl.setText(str(state.get("text") or "準備中..."))
            plbl.show()
            btn.setText("⏹ 取消")
            btn.setStyleSheet(
                "QPushButton { background-color: #33111B; color: #FB7185; border: 1px solid #EF4444; border-radius: 6px; padding: 5px 10px; font-weight: bold; font-size: 11px; }"
                "QPushButton:hover { background-color: #4C1626; }"
            )
        elif state and state.get("done_text"):
            pbar.setValue(100 if state.get("ok") else 0)
            pbar.setVisible(bool(state.get("ok")))
            plbl.setText(str(state.get("done_text")))
            plbl.show()
            btn.setText("⬇ 重下" if state.get("ok") else "⬇ 下載")
            btn.setStyleSheet(
                "QPushButton { background-color: #0EA5E9; color: #040711; border: none; border-radius: 6px; padding: 5px 10px; font-weight: bold; font-size: 11px; }"
                "QPushButton:hover { background-color: #38BDF8; }"
            )
        else:
            pbar.hide()
            plbl.hide()
            btn.setText("⬇ 下載")
            btn.setStyleSheet(
                "QPushButton { background-color: #0EA5E9; color: #040711; border: none; border-radius: 6px; padding: 5px 10px; font-weight: bold; font-size: 11px; }"
                "QPushButton:hover { background-color: #38BDF8; }"
            )

    def _on_row_dl_btn_clicked(self, dl_key: tuple[str, str]):
        state = self._dl_state.get(dl_key)
        if state and state.get("active") and state.get("worker") is not None:
            state["worker"].cancel()
            return
        repo_id, fn = dl_key
        self.start_background_download(repo_id, [fn])

    def _download_all_repo_weights(self):
        if not self._cur_repo_id or not self._cur_repo_files:
            return
        targets = [
            f.path
            for f in self._cur_repo_files
            if f.category in ("model_weight", "mmproj", "mtp", "strata_pack", "config")
        ]
        if not targets:
            return
        self.start_background_download(self._cur_repo_id, targets)

    def start_background_download(self, repo_id: str, filenames: List[str]):
        dest_dir = self.get_models_dir()
        self.lbl_dl_status.setText(f"背景下載目標目錄：{dest_dir}（進行中：{len(self._dl_workers) + 1} 項）")
        self.on_log(f"⬇ [HF 背景 PowerShell] 開始下載 {repo_id}: {', '.join(filenames[:3])}{'...' if len(filenames) > 3 else ''} -> {dest_dir}")

        worker = HFBackgroundDownloadWorker(
            repo_id=repo_id,
            filenames=filenames,
            dest_dir=dest_dir,
            python_exe=sys.executable,
            token=self.get_hf_token() or None,
        )
        dl_key: Optional[tuple[str, str]] = (repo_id, filenames[0]) if len(filenames) == 1 else None
        if dl_key is not None:
            self._dl_state[dl_key] = {"active": True, "pct": 0, "text": "連線下載中...", "worker": worker}
            self._sync_row_download_ui(dl_key)

        worker.log_signal.connect(lambda line: self._on_dl_progress(line))
        worker.progress_signal.connect(lambda pct, msg, k=dl_key: self._on_dl_percent(k, pct, msg))
        worker.done_signal.connect(lambda ok, msg, w=worker, k=dl_key: self._on_dl_done(ok, msg, w, k))
        self._dl_workers.append(worker)
        worker.start()

    def _on_dl_percent(self, dl_key: Optional[tuple[str, str]], pct: int, msg: str):
        if dl_key is not None and dl_key in self._dl_state:
            self._dl_state[dl_key]["pct"] = max(0, min(100, pct))
            self._dl_state[dl_key]["text"] = msg
            self._sync_row_download_ui(dl_key)

    def _on_dl_progress(self, line: str):
        self.on_log(f"[HF-PS] {line}")

    def _on_dl_done(self, ok: bool, msg: str, worker: HFBackgroundDownloadWorker, dl_key: Optional[tuple[str, str]]):
        if worker in self._dl_workers:
            self._dl_workers.remove(worker)
        if dl_key is not None and dl_key in self._dl_state:
            self._dl_state[dl_key] = {
                "active": False,
                "ok": ok,
                "pct": 100 if ok else 0,
                "done_text": "✅ 已完成" if ok else "⏹ 已停止/失敗",
                "worker": None,
            }
            self._sync_row_download_ui(dl_key)
        self.lbl_dl_status.setText(f"背景下載目標目錄：{self.get_models_dir()}" + (f"（進行中：{len(self._dl_workers)} 項）" if self._dl_workers else ""))
        self.on_log(msg)
        if ok:
            self.on_refresh_models()
            self.refresh_installed()
            self.refresh_recommended()
