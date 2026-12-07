from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
import uuid

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.push_channels import (
    CHANNEL_HELP_TEXT,
    PUSH_CHANNEL_OPTIONS,
    channel_display_label,
    fetch_telegram_chat_id,
    send_push_message,
)
from core.scheduled_agent import (
    TASK_PRESETS,
    dispatch_task_notifications,
    execute_task_with_nanobot_or_local,
    format_next_run_label,
    format_schedule_badge,
    is_nanobot_installed,
    is_task_due,
    load_schedule_store,
    new_task_dict,
    save_schedule_store,
)


_BTN_PRIMARY_QSS = (
    "QPushButton { background-color: #00C2A8; color: #040711; border: none; border-radius: 6px; padding: 6px 14px; font-weight: bold; font-size: 12px; }"
    "QPushButton:hover { background-color: #00F5D4; }"
)
_BTN_BLUE_QSS = (
    "QPushButton { background-color: #0EA5E9; color: #040711; border: none; border-radius: 6px; padding: 5px 12px; font-weight: bold; font-size: 11px; }"
    "QPushButton:hover { background-color: #38BDF8; }"
)


class ScheduledTaskRunWorker(QThread):
    finished_signal = pyqtSignal(str, bool, str, list)

    def __init__(
        self,
        task: Dict[str, Any],
        channels: List[Dict[str, Any]],
        *,
        local_api_base: str,
        local_model_name: str,
    ):
        super().__init__()
        self.task = dict(task)
        self.channels = list(channels)
        self.local_api_base = local_api_base
        self.local_model_name = local_model_name

    def run(self):
        ok, output = execute_task_with_nanobot_or_local(
            self.task,
            local_api_base=self.local_api_base,
            local_model_name=self.local_model_name,
        )
        push_logs = dispatch_task_notifications(self.task, self.channels, ok=ok, output=output)
        self.finished_signal.emit(str(self.task.get("id") or ""), ok, output, push_logs)


class EditPushChannelDialog(QDialog):
    """Dialog matching Screenshots 6-7 for configuring any of the 8 Taiwan push channels."""

    def __init__(self, channel: Optional[Dict[str, Any]] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("編輯推送渠道" if channel else "新增推送渠道")
        self.setMinimumWidth(500)
        self.setStyleSheet("QDialog { background-color: #0B0D18; color: #F0F6FC; }")
        self._channel = dict(channel) if channel else {"id": uuid.uuid4().hex[:8], "name": "", "type": "telegram", "config": {}}
        self._field_widgets: Dict[str, QLineEdit] = {}
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(10)

        lbl_type = QLabel("推送方式")
        lbl_type.setStyleSheet("font-weight: bold; color: #CBD5E1;")
        root.addWidget(lbl_type)

        self.combo_type = QComboBox()
        for tid, dname, grp in PUSH_CHANNEL_OPTIONS:
            self.combo_type.addItem(f"[{grp}]  {dname}", tid)
        cur_type = str(self._channel.get("type") or "telegram")
        idx = self.combo_type.findData(cur_type)
        if idx >= 0:
            self.combo_type.setCurrentIndex(idx)
        self.combo_type.currentIndexChanged.connect(self._on_type_changed)
        root.addWidget(self.combo_type)

        self.lbl_help = QLabel()
        self.lbl_help.setWordWrap(True)
        self.lbl_help.setStyleSheet(
            "background-color: #121629; border: 1px solid #232A45; border-radius: 8px; padding: 10px; color: #94A3B8; font-size: 11px;"
        )
        root.addWidget(self.lbl_help)

        lbl_name = QLabel("名稱")
        lbl_name.setStyleSheet("font-weight: bold; color: #CBD5E1;")
        root.addWidget(lbl_name)
        self.edit_name = QLineEdit(str(self._channel.get("name") or ""))
        self.edit_name.setPlaceholderText("例如：我的 Telegram Bot / 私人 Discord")
        root.addWidget(self.edit_name)

        self.fields_host = QWidget()
        self.fields_layout = QVBoxLayout(self.fields_host)
        self.fields_layout.setContentsMargins(0, 0, 0, 0)
        self.fields_layout.setSpacing(8)
        root.addWidget(self.fields_host)

        self._rebuild_fields()

        btn_row = QHBoxLayout()
        btn_back = QPushButton("返回")
        btn_back.setObjectName("SubPillBtn")
        btn_back.clicked.connect(self.reject)

        btn_test = QPushButton("📨 發一條測試訊息")
        btn_test.setObjectName("SubPillBtn")
        btn_test.clicked.connect(self._send_test)

        btn_save = QPushButton("儲存")
        btn_save.setStyleSheet(_BTN_PRIMARY_QSS)
        btn_save.clicked.connect(self._save)

        btn_row.addStretch()
        btn_row.addWidget(btn_back)
        btn_row.addWidget(btn_test)
        btn_row.addWidget(btn_save)
        root.addLayout(btn_row)

    def _on_type_changed(self):
        self._rebuild_fields()

    def _add_field(self, key: str, label: str, placeholder: str, *, password: bool = False, with_tg_lookup: bool = False):
        lbl = QLabel(label)
        lbl.setStyleSheet("font-weight: bold; color: #CBD5E1; font-size: 11px;")
        self.fields_layout.addWidget(lbl)

        row = QHBoxLayout()
        cfg = self._channel.get("config") or {}
        edit = QLineEdit(str(cfg.get(key) or ""))
        edit.setPlaceholderText(placeholder)
        if password:
            edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._field_widgets[key] = edit
        row.addWidget(edit, stretch=1)

        if with_tg_lookup:
            btn_lookup = QPushButton("查詢")
            btn_lookup.setObjectName("SubPillBtn")
            btn_lookup.clicked.connect(self._lookup_tg_chat_id)
            row.addWidget(btn_lookup)

        self.fields_layout.addLayout(row)

    def _rebuild_fields(self):
        while self.fields_layout.count():
            item = self.fields_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                while item.layout().count():
                    sub = item.layout().takeAt(0)
                    if sub.widget():
                        sub.widget().deleteLater()
        self._field_widgets.clear()

        ctype = str(self.combo_type.currentData() or "telegram")
        self.lbl_help.setText(CHANNEL_HELP_TEXT.get(ctype, ""))

        if ctype == "telegram":
            self._add_field("bot_token", "Bot Token", "123456789:AAE...")
            self._add_field("chat_id", "Chat ID", "例如：5491878274", with_tg_lookup=True)
            self._add_field("api_base", "API 地址（選填）", "預設 https://api.telegram.org")
        elif ctype == "discord":
            self._add_field("webhook_url", "Discord Webhook URL", "https://discord.com/api/webhooks/...")
        elif ctype == "line":
            self._add_field("channel_token", "Channel Access Token", "貼上 LINE Messaging API Long-lived Token", password=True)
            self._add_field("user_id", "目標 User ID / Group ID", "Uxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
        elif ctype == "slack":
            self._add_field("webhook_url", "Slack Incoming Webhook URL", "https://hooks.slack.com/services/...")
        elif ctype == "ntfy":
            self._add_field("server_url", "Server URL", "https://ntfy.sh")
            self._add_field("topic", "Topic 名稱", "例如：ahpan-ai-daily-alerts")
        elif ctype == "bark":
            self._add_field("bark_url", "Bark 推播網址", "https://api.day.app/你的Key/")
        elif ctype == "email":
            self._add_field("smtp_host", "SMTP 主機", "smtp.gmail.com")
            self._add_field("smtp_port", "SMTP Port", "465")
            self._add_field("sender_email", "寄件信箱", "yourname@gmail.com")
            self._add_field("app_password", "應用程式密碼 (App Password)", "16 碼應用程式密碼", password=True)
            self._add_field("recipient_email", "收件信箱", "留空則寄給自己")
        elif ctype == "webhook":
            self._add_field("webhook_url", "Webhook URL", "https://your-endpoint.example.com/hook")
            self._add_field("auth_header", "Authorization Header（選填）", "Bearer xxx", password=True)

    def _lookup_tg_chat_id(self):
        tok = self._field_widgets.get("bot_token").text().strip() if "bot_token" in self._field_widgets else ""
        base = self._field_widgets.get("api_base").text().strip() if "api_base" in self._field_widgets else ""
        ok, cid, msg = fetch_telegram_chat_id(tok, base)
        if ok and "chat_id" in self._field_widgets:
            self._field_widgets["chat_id"].setText(cid)
            QMessageBox.information(self, "查詢成功", msg)
        else:
            QMessageBox.warning(self, "查詢失敗", msg)

    def _collect_channel(self) -> Dict[str, Any]:
        ctype = str(self.combo_type.currentData() or "telegram")
        cfg = {k: w.text().strip() for k, w in self._field_widgets.items()}
        name = self.edit_name.text().strip() or channel_display_label(ctype)
        return {
            "id": self._channel["id"],
            "name": name,
            "type": ctype,
            "config": cfg,
        }

    def _send_test(self):
        ch = self._collect_channel()
        ok, msg = send_push_message(ch, "LLM_Setup Tool 測試通知", "✅ 這是一條來自 nanobot 定時任務中心的測試推播！")
        if ok:
            QMessageBox.information(self, "測試成功", msg)
        else:
            QMessageBox.warning(self, "測試失敗", msg)

    def _save(self):
        self._result_channel = self._collect_channel()
        self.accept()

    def result_channel(self) -> Dict[str, Any]:
        return self._result_channel


class PushChannelsDialog(QDialog):
    """Dialog matching Screenshot 5 for managing configured push channels."""

    def __init__(self, channels: List[Dict[str, Any]], parent=None):
        super().__init__(parent)
        self.setWindowTitle("推送渠道管理")
        self.setMinimumSize(480, 340)
        self.setStyleSheet("QDialog { background-color: #0B0D18; color: #F0F6FC; }")
        self.channels = [dict(c) for c in channels]
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(10)

        title = QLabel("推送渠道")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #FFFFFF;")
        sub = QLabel("定時任務的結果會推送到這裡設定的地方。令牌只儲存在這臺電腦上。")
        sub.setStyleSheet("color: #94A3B8; font-size: 11px;")
        root.addWidget(title)
        root.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background-color: #0B0D18; } QScrollArea > QWidget > QWidget { background-color: #0B0D18; }")
        self.list_host = QWidget()
        self.list_host.setStyleSheet("background-color: #0B0D18;")
        self.list_layout = QVBoxLayout(self.list_host)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(8)
        scroll.setWidget(self.list_host)
        root.addWidget(scroll, stretch=1)

        self._render_list()

        foot = QHBoxLayout()
        foot.addStretch()
        btn_close = QPushButton("關閉")
        btn_close.setObjectName("SubPillBtn")
        btn_close.clicked.connect(self.accept)

        btn_add = QPushButton("新增推送渠道")
        btn_add.setStyleSheet(_BTN_PRIMARY_QSS)
        btn_add.clicked.connect(self._add_channel)
        foot.addWidget(btn_close)
        foot.addWidget(btn_add)
        root.addLayout(foot)

    def _render_list(self):
        while self.list_layout.count():
            w = self.list_layout.takeAt(0).widget()
            if w:
                w.deleteLater()

        if not self.channels:
            empty = QLabel("尚未設定任何推送渠道，請點右下角「新增推送渠道」。")
            empty.setStyleSheet("color: #64748B; padding: 16px;")
            self.list_layout.addWidget(empty)
        else:
            for ch in self.channels:
                row_f = QFrame()
                row_f.setStyleSheet("QFrame { background-color: #121629; border: 1px solid #222945; border-radius: 8px; }")
                rl = QHBoxLayout(row_f)
                rl.setContentsMargins(12, 8, 12, 8)
                lbl = QLabel(f"<b>{ch['name']}</b>  <span style='color:#94A3B8;'>· {channel_display_label(ch['type'])}</span>")
                lbl.setStyleSheet("border: none; color: #F8FAFC;")
                rl.addWidget(lbl, stretch=1)

                btn_edit = QPushButton("編輯")
                btn_edit.setObjectName("SubPillBtn")
                btn_edit.clicked.connect(lambda _c=False, c=ch: self._edit_channel(c))
                btn_del = QPushButton("刪除")
                btn_del.setObjectName("SubPillBtn")
                btn_del.clicked.connect(lambda _c=False, cid=ch["id"]: self._delete_channel(cid))
                rl.addWidget(btn_edit)
                rl.addWidget(btn_del)
                self.list_layout.addWidget(row_f)
        self.list_layout.addStretch()

    def _add_channel(self):
        dlg = EditPushChannelDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.channels.append(dlg.result_channel())
            self._render_list()

    def _edit_channel(self, ch: Dict[str, Any]):
        dlg = EditPushChannelDialog(ch, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            updated = dlg.result_channel()
            for i, item in enumerate(self.channels):
                if item["id"] == updated["id"]:
                    self.channels[i] = updated
                    break
            self._render_list()

    def _delete_channel(self, cid: str):
        self.channels = [c for c in self.channels if c["id"] != cid]
        self._render_list()


class TaskResultsDialog(QDialog):
    def __init__(self, task: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"執行結果紀錄 — {task.get('name', '')}")
        self.setMinimumSize(640, 460)
        self.setStyleSheet("QDialog { background-color: #0B0D18; color: #F0F6FC; }")

        root = QVBoxLayout(self)
        txt = QTextEdit()
        txt.setReadOnly(True)
        txt.setStyleSheet("QTextEdit { background-color: #08090F; border: 1px solid #1C2035; border-radius: 8px; color: #E2E8F0; font-size: 12px; }")
        results = list(reversed(task.get("results") or []))
        if not results:
            txt.setPlainText("尚無執行紀錄。")
        else:
            blocks = []
            for r in results:
                tag = "✅ 成功" if r.get("ok") else "❌ 失敗"
                blocks.append(f"=== [{r.get('timestamp', '')}] {tag} ===\n{r.get('output', '')}\n")
            txt.setPlainText("\n".join(blocks))
        root.addWidget(txt, stretch=1)

        btn_close = QPushButton("關閉")
        btn_close.setObjectName("SubPillBtn")
        btn_close.clicked.connect(self.accept)
        root.addWidget(btn_close, alignment=Qt.AlignmentFlag.AlignRight)


class SchedulePageWidget(QWidget):
    """nanobot Scheduled Agent Tasks & Taiwan Push Channels Center (Screenshots 2-7)."""

    def __init__(
        self,
        *,
        get_local_endpoint: Callable[[], tuple[str, str]],
        ensure_local_model_running: Callable[[], bool],
        stop_auto_started_model: Callable[[], None],
        on_log: Callable[[str], None],
        parent=None,
    ):
        super().__init__(parent)
        self.get_local_endpoint = get_local_endpoint
        self.ensure_local_model_running = ensure_local_model_running
        self.stop_auto_started_model = stop_auto_started_model
        self.on_log = on_log

        self._store = load_schedule_store()
        self._editing_task_id: Optional[str] = None
        self._active_workers: List[ScheduledTaskRunWorker] = []
        self._auto_started_for_task: Dict[str, bool] = {}

        self._build_ui()
        self.refresh_tasks_list()

        # Background scheduler timer (30s tick + 5s startup catchup)
        self._sched_timer = QTimer(self)
        self._sched_timer.setInterval(30_000)
        self._sched_timer.timeout.connect(self._check_due_tasks)
        self._sched_timer.start()
        QTimer.singleShot(5_000, self._check_due_tasks)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 14)
        root.setSpacing(10)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, stretch=1)

        self.stack.addWidget(self._build_list_view())
        self.stack.addWidget(self._build_editor_view())

    # ------------------------------------------------------------------
    # View 0: Task List (Screenshot 2)
    # ------------------------------------------------------------------
    def _build_list_view(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)

        head = QHBoxLayout()
        title_box = QVBoxLayout()
        nb_status = "nanobot Agent 核心已就緒" if is_nanobot_installed() else "OpenAI Agent 核心就緒"
        lbl_title = QLabel(f"⏰ 定時任務  <span style='color:#00F5D4; font-size:11px; font-weight:normal;'>[{nb_status}]</span>")
        lbl_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #FFFFFF;")
        lbl_sub = QLabel(
            "到時間自動讓模型完成任務，結果推送到手機。軟體開啟期間自動執行；關機或沒開時錯過的任務，開啟軟體後 12 小時內會補跑一次。"
        )
        lbl_sub.setStyleSheet("color: #94A3B8; font-size: 11px;")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)
        head.addLayout(title_box, stretch=1)

        self.btn_channels = QPushButton("推送渠道 (0)")
        self.btn_channels.setObjectName("SubPillBtn")
        self.btn_channels.clicked.connect(self._open_channels_dialog)

        btn_new = QPushButton("新建任務")
        btn_new.setStyleSheet(_BTN_PRIMARY_QSS)
        btn_new.clicked.connect(lambda: self._open_editor(None))

        head.addWidget(self.btn_channels)
        head.addWidget(btn_new)
        v.addLayout(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: 1px solid #1C2035; border-radius: 8px; background-color: #08090F; } QScrollArea > QWidget > QWidget { background-color: #08090F; }")
        self.tasks_container = QWidget()
        self.tasks_container.setStyleSheet("background-color: #08090F;")
        self.tasks_layout = QVBoxLayout(self.tasks_container)
        self.tasks_layout.setContentsMargins(10, 10, 10, 10)
        self.tasks_layout.setSpacing(10)
        scroll.setWidget(self.tasks_container)
        v.addWidget(scroll, stretch=1)
        return w

    def refresh_tasks_list(self):
        channels = self._store.get("channels") or []
        self.btn_channels.setText(f"🔔 推送渠道 ({len(channels)})")
        ch_map = {c["id"]: c["name"] for c in channels}

        while self.tasks_layout.count():
            w = self.tasks_layout.takeAt(0).widget()
            if w:
                w.deleteLater()

        tasks = self._store.get("tasks") or []
        if not tasks:
            empty = QLabel("目前尚無定時 AI Agent 任務，點右上角「新建任務」即可透過 nanobot 自動定時執行並推播！")
            empty.setStyleSheet("color: #64748B; padding: 28px; font-size: 13px;")
            self.tasks_layout.addWidget(empty)
            self.tasks_layout.addStretch()
            return

        for task in tasks:
            card = QFrame()
            card.setStyleSheet("QFrame { background-color: #101322; border: 1px solid #1E243B; border-radius: 10px; }")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(16, 12, 16, 12)
            cl.setSpacing(6)

            top = QHBoxLayout()
            t_lbl = QLabel(
                f"<b>{task.get('name') or '未命名任務'}</b>  "
                f"<span style='color:#00F5D4; font-size:11px;'>{format_schedule_badge(task)}</span>"
            )
            t_lbl.setStyleSheet("color: #F8FAFC; font-size: 14px; border: none;")
            top.addWidget(t_lbl, stretch=1)

            btn_toggle = QPushButton("● 啟用中" if task.get("enabled", True) else "○ 已暫停")
            btn_toggle.setCheckable(True)
            btn_toggle.setChecked(bool(task.get("enabled", True)))
            btn_toggle.setStyleSheet(
                "QPushButton { background: #1E293B; color: #94A3B8; border: 1px solid #334155; border-radius: 11px; padding: 3px 10px; font-size: 11px; }"
                "QPushButton:checked { background: #0D2B24; color: #34D399; border: 1px solid #10B981; font-weight: bold; }"
            )
            btn_toggle.clicked.connect(lambda checked, tid=task["id"]: self._toggle_task_enabled(tid, checked))
            top.addWidget(btn_toggle)
            cl.addLayout(top)

            prompt_preview = str(task.get("prompt") or "").replace("\n", " ")[:140]
            p_lbl = QLabel(prompt_preview)
            p_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
            p_lbl.setWordWrap(True)
            cl.addWidget(p_lbl)

            targets = [ch_map[cid] for cid in (task.get("channel_ids") or []) if cid in ch_map]
            target_str = ", ".join(targets) if targets else "僅儲存在本機"
            last_st = task.get("last_status") or "尚未執行"
            meta = QLabel(f"下次執行: {format_next_run_label(task)} · 推送到 {target_str} · {last_st}")
            meta.setStyleSheet("color: #64748B; font-size: 11px; border: none;")
            cl.addWidget(meta)

            act = QHBoxLayout()
            btn_run_now = QPushButton("▶ 立即執行")
            btn_run_now.setStyleSheet(_BTN_BLUE_QSS)
            btn_run_now.clicked.connect(lambda _c=False, t=task: self.run_task_now(t))

            btn_edit = QPushButton("編輯")
            btn_edit.setObjectName("SubPillBtn")
            btn_edit.clicked.connect(lambda _c=False, t=task: self._open_editor(t))

            res_count = len(task.get("results") or [])
            btn_results = QPushButton(f"檢視結果 ({res_count})")
            btn_results.setObjectName("SubPillBtn")
            btn_results.clicked.connect(lambda _c=False, t=task: TaskResultsDialog(t, parent=self).exec())

            btn_del = QPushButton("刪除")
            btn_del.setObjectName("SubPillBtn")
            btn_del.clicked.connect(lambda _c=False, tid=task["id"]: self._delete_task(tid))

            act.addWidget(btn_run_now)
            act.addWidget(btn_edit)
            act.addWidget(btn_results)
            act.addWidget(btn_del)
            act.addStretch()
            cl.addLayout(act)

            self.tasks_layout.addWidget(card)

        self.tasks_layout.addStretch()

    # ------------------------------------------------------------------
    # View 1: Create / Edit Task (Screenshots 3-4)
    # ------------------------------------------------------------------
    def _build_editor_view(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        head = QHBoxLayout()
        btn_back = QPushButton("← 返回")
        btn_back.setObjectName("SubPillBtn")
        btn_back.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        self.lbl_editor_title = QLabel("新建定時任務")
        self.lbl_editor_title.setStyleSheet("font-size: 17px; font-weight: bold; color: #FFFFFF;")
        head.addWidget(btn_back)
        head.addSpacing(10)
        head.addWidget(self.lbl_editor_title)
        head.addStretch()
        outer.addLayout(head)

        # Quick presets
        preset_row = QHBoxLayout()
        for p in TASK_PRESETS:
            pb = QPushButton(p["label"])
            pb.setObjectName("SubPillBtn")
            pb.clicked.connect(lambda _c=False, pr=p: self._apply_preset(pr))
            preset_row.addWidget(pb)
        preset_row.addStretch()
        outer.addLayout(preset_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: 1px solid #1C2035; border-radius: 8px; background-color: #08090F; } QScrollArea > QWidget > QWidget { background-color: #08090F; }")
        form_host = QWidget()
        form_host.setStyleSheet("background-color: #08090F;")
        fl = QVBoxLayout(form_host)
        fl.setContentsMargins(16, 14, 16, 14)
        fl.setSpacing(10)

        fl.addWidget(self._sec_label("任務名稱"))
        self.edit_task_name = QLineEdit()
        self.edit_task_name.setPlaceholderText("例如：每日 AI 新聞")
        fl.addWidget(self.edit_task_name)

        fl.addWidget(self._sec_label("讓模型做什麼"))
        self.edit_task_prompt = QTextEdit()
        self.edit_task_prompt.setMinimumHeight(96)
        self.edit_task_prompt.setPlaceholderText("像對話一樣寫清楚要做的事，例如：聯網搜尋今天最重要的 5 條 AI 新聞，每條一兩句話，附上來源")
        self.edit_task_prompt.setStyleSheet("QTextEdit { background-color: #101322; border: 1px solid #232A45; border-radius: 8px; padding: 8px; color: #F0F6FC; }")
        fl.addWidget(self.edit_task_prompt)

        fl.addWidget(self._sec_label("什麼時候執行"))
        sched_row = QHBoxLayout()
        self.sched_type_group = QButtonGroup(self)
        self.sched_type_group.setExclusive(True)
        self._sched_type_buttons: Dict[str, QPushButton] = {}
        for stype, slabel in (("daily", "每天"), ("weekly", "每週"), ("interval", "每隔一段時間"), ("once", "僅一次")):
            sb = QPushButton(slabel)
            sb.setCheckable(True)
            sb.setStyleSheet(
                "QPushButton { background: #141728; color: #94A3B8; border: 1px solid #262C47; border-radius: 13px; padding: 4px 12px; font-size: 11px; }"
                "QPushButton:checked { background: #1E132B; color: #00F5D4; border: 1px solid #00F5D4; font-weight: bold; }"
            )
            sb.clicked.connect(lambda _c=False, st=stype: self._on_sched_type_changed(st))
            self.sched_type_group.addButton(sb)
            self._sched_type_buttons[stype] = sb
            sched_row.addWidget(sb)

        self.combo_weekday = QComboBox()
        for i, wd in enumerate(("週一", "週二", "週三", "週四", "週五", "週六", "週日")):
            self.combo_weekday.addItem(wd, i)
        self.edit_time = QLineEdit("08:30")
        self.edit_time.setFixedWidth(72)
        self.edit_time.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin_interval = QSpinBox()
        self.spin_interval.setRange(5, 10080)
        self.spin_interval.setValue(60)
        self.spin_interval.setSuffix(" 分鐘")

        sched_row.addWidget(self.combo_weekday)
        sched_row.addWidget(self.edit_time)
        sched_row.addWidget(self.spin_interval)
        sched_row.addStretch()
        fl.addLayout(sched_row)

        fl.addWidget(self._sec_label("用哪個模型"))
        self.combo_model_mode = QComboBox()
        self.combo_model_mode.addItem("跟目前執行的本地模型一樣 (Localhost API)", "local_current")
        self.combo_model_mode.addItem("使用自訂 OpenAI 相容 API (不佔顯示卡)", "custom_openai")
        self.combo_model_mode.currentIndexChanged.connect(self._on_model_mode_changed)
        fl.addWidget(self.combo_model_mode)

        self.custom_api_box = QWidget()
        capi_l = QHBoxLayout(self.custom_api_box)
        capi_l.setContentsMargins(0, 0, 0, 0)
        self.edit_custom_url = QLineEdit()
        self.edit_custom_url.setPlaceholderText("Base URL (如 https://api.openai.com/v1)")
        self.edit_custom_key = QLineEdit()
        self.edit_custom_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_custom_key.setPlaceholderText("API Key")
        self.edit_custom_model = QLineEdit()
        self.edit_custom_model.setPlaceholderText("Model ID (如 gpt-4o-mini)")
        capi_l.addWidget(self.edit_custom_url, stretch=2)
        capi_l.addWidget(self.edit_custom_key, stretch=1)
        capi_l.addWidget(self.edit_custom_model, stretch=1)
        fl.addWidget(self.custom_api_box)

        self.chk_allow_web = QCheckBox("允許聯網搜尋、讀取網頁（查新聞、天氣、價格需開啟）")
        self.chk_allow_mcp = QCheckBox("允許使用 MCP 工具（呼叫本機已啟動的 MCP Server 工具）")
        self.chk_auto_start = QCheckBox("本地模型沒執行時自動啟動")
        self.chk_auto_stop = QCheckBox("自動啟動的模型，跑完後關閉（把顯示卡還給遊戲、畫圖等）")
        self.chk_save_chat = QCheckBox("結果同時儲存到任務結果紀錄")
        self.chk_notify_fail = QCheckBox("失敗時也推送通知")
        for cb in (self.chk_allow_web, self.chk_allow_mcp, self.chk_auto_start, self.chk_auto_stop, self.chk_save_chat, self.chk_notify_fail):
            fl.addWidget(cb)

        # Push target selection box
        push_box = QFrame()
        push_box.setStyleSheet("QFrame { background-color: #101322; border: 1px solid #1E243B; border-radius: 8px; }")
        pl = QVBoxLayout(push_box)
        pl.setContentsMargins(12, 10, 12, 10)
        ph = QHBoxLayout()
        ph.addWidget(self._sec_label("推送到"))
        ph.addStretch()
        btn_manage_ch = QPushButton("管理推送渠道")
        btn_manage_ch.setObjectName("SubPillBtn")
        btn_manage_ch.clicked.connect(self._open_channels_dialog)
        ph.addWidget(btn_manage_ch)
        pl.addLayout(ph)

        self.push_targets_row = QHBoxLayout()
        pl.addLayout(self.push_targets_row)
        self._push_target_buttons: Dict[str, QPushButton] = {}
        fl.addWidget(push_box)
        fl.addStretch()

        scroll.setWidget(form_host)
        outer.addWidget(scroll, stretch=1)

        foot = QHBoxLayout()
        foot.addStretch()
        btn_cancel = QPushButton("取消")
        btn_cancel.setObjectName("SubPillBtn")
        btn_cancel.clicked.connect(lambda: self.stack.setCurrentIndex(0))

        btn_save_run = QPushButton("儲存並立即執行一次")
        btn_save_run.setObjectName("SubPillBtn")
        btn_save_run.clicked.connect(lambda: self._save_task(run_immediately=True))

        btn_save = QPushButton("儲存")
        btn_save.setStyleSheet(_BTN_PRIMARY_QSS)
        btn_save.clicked.connect(lambda: self._save_task(run_immediately=False))

        foot.addWidget(btn_cancel)
        foot.addWidget(btn_save_run)
        foot.addWidget(btn_save)
        outer.addLayout(foot)
        return w

    def _sec_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-weight: bold; color: #E2E8F0; font-size: 12px; border: none;")
        return lbl

    def _on_sched_type_changed(self, stype: str):
        self.combo_weekday.setVisible(stype == "weekly")
        self.edit_time.setVisible(stype != "interval")
        self.spin_interval.setVisible(stype == "interval")

    def _on_model_mode_changed(self):
        self.custom_api_box.setVisible(self.combo_model_mode.currentData() == "custom_openai")

    def _apply_preset(self, preset: Dict[str, Any]):
        self.edit_task_name.setText(preset["name"])
        self.edit_task_prompt.setPlainText(preset["prompt"])
        stype = preset.get("schedule_type", "daily")
        self._sched_type_buttons[stype].setChecked(True)
        self._on_sched_type_changed(stype)
        self.edit_time.setText(preset.get("time_str", "08:30"))
        self.chk_allow_web.setChecked(bool(preset.get("allow_web", True)))
        self.chk_allow_mcp.setChecked(bool(preset.get("allow_mcp", False)))

    def _rebuild_push_target_pills(self, selected_ids: List[str]):
        while self.push_targets_row.count():
            item = self.push_targets_row.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._push_target_buttons.clear()
        channels = self._store.get("channels") or []
        if not channels:
            lbl = QLabel("尚未建立推送渠道（僅儲存結果於本機）")
            lbl.setStyleSheet("color: #64748B; font-size: 11px; border: none;")
            self.push_targets_row.addWidget(lbl)
        else:
            sel = set(selected_ids)
            for ch in channels:
                b = QPushButton(ch["name"])
                b.setCheckable(True)
                b.setChecked(ch["id"] in sel)
                b.setStyleSheet(
                    "QPushButton { background: #141728; color: #94A3B8; border: 1px solid #262C47; border-radius: 13px; padding: 4px 12px; font-size: 11px; }"
                    "QPushButton:checked { background: #0D2B24; color: #00F5D4; border: 1px solid #00F5D4; font-weight: bold; }"
                )
                self._push_target_buttons[ch["id"]] = b
                self.push_targets_row.addWidget(b)
        self.push_targets_row.addStretch()

    def _open_editor(self, task: Optional[Dict[str, Any]]):
        t = dict(task) if task else new_task_dict()
        self._editing_task_id = t["id"] if task else None
        self.lbl_editor_title.setText("編輯定時任務" if task else "新建定時任務")
        self.edit_task_name.setText(str(t.get("name") or ""))
        self.edit_task_prompt.setPlainText(str(t.get("prompt") or ""))

        stype = str(t.get("schedule_type") or "daily")
        if stype in self._sched_type_buttons:
            self._sched_type_buttons[stype].setChecked(True)
        self._on_sched_type_changed(stype)
        self.combo_weekday.setCurrentIndex(int(t.get("weekday") or 0) % 7)
        self.edit_time.setText(str(t.get("time_str") or "08:30"))
        self.spin_interval.setValue(max(5, int(t.get("interval_minutes") or 60)))

        midx = self.combo_model_mode.findData(t.get("model_mode") or "local_current")
        self.combo_model_mode.setCurrentIndex(max(0, midx))
        self.edit_custom_url.setText(str(t.get("custom_base_url") or ""))
        self.edit_custom_key.setText(str(t.get("custom_api_key") or ""))
        self.edit_custom_model.setText(str(t.get("custom_model") or ""))
        self._on_model_mode_changed()

        self.chk_allow_web.setChecked(bool(t.get("allow_web", True)))
        self.chk_allow_mcp.setChecked(bool(t.get("allow_mcp", False)))
        self.chk_auto_start.setChecked(bool(t.get("auto_start_model", True)))
        self.chk_auto_stop.setChecked(bool(t.get("auto_stop_model", False)))
        self.chk_save_chat.setChecked(bool(t.get("save_to_chat", True)))
        self.chk_notify_fail.setChecked(bool(t.get("notify_on_failure", True)))

        self._rebuild_push_target_pills(list(t.get("channel_ids") or []))
        self.stack.setCurrentIndex(1)

    def _save_task(self, *, run_immediately: bool):
        name = self.edit_task_name.text().strip()
        prompt = self.edit_task_prompt.toPlainText().strip()
        if not name or not prompt:
            QMessageBox.warning(self, "欄位未填寫", "請填入「任務名稱」與「讓模型做什麼」。")
            return

        stype = "daily"
        for k, b in self._sched_type_buttons.items():
            if b.isChecked():
                stype = k
                break

        selected_channels = [cid for cid, btn in self._push_target_buttons.items() if btn.isChecked()]
        payload = {
            "name": name,
            "prompt": prompt,
            "schedule_type": stype,
            "weekday": int(self.combo_weekday.currentData() or 0),
            "time_str": self.edit_time.text().strip() or "08:30",
            "interval_minutes": int(self.spin_interval.value()),
            "model_mode": str(self.combo_model_mode.currentData() or "local_current"),
            "custom_base_url": self.edit_custom_url.text().strip(),
            "custom_api_key": self.edit_custom_key.text().strip(),
            "custom_model": self.edit_custom_model.text().strip(),
            "allow_web": self.chk_allow_web.isChecked(),
            "allow_mcp": self.chk_allow_mcp.isChecked(),
            "auto_start_model": self.chk_auto_start.isChecked(),
            "auto_stop_model": self.chk_auto_stop.isChecked(),
            "save_to_chat": self.chk_save_chat.isChecked(),
            "notify_on_failure": self.chk_notify_fail.isChecked(),
            "channel_ids": selected_channels,
        }

        tasks = self._store.setdefault("tasks", [])
        target_task: Dict[str, Any]
        if self._editing_task_id:
            target_task = next((x for x in tasks if x["id"] == self._editing_task_id), None) or new_task_dict()
            target_task.update(payload)
            if target_task not in tasks:
                tasks.append(target_task)
        else:
            target_task = new_task_dict(**payload)
            tasks.append(target_task)

        save_schedule_store(self._store)
        self.stack.setCurrentIndex(0)
        self.refresh_tasks_list()
        if run_immediately:
            self.run_task_now(target_task)

    def _toggle_task_enabled(self, tid: str, enabled: bool):
        for t in self._store.get("tasks") or []:
            if t["id"] == tid:
                t["enabled"] = bool(enabled)
                break
        save_schedule_store(self._store)
        self.refresh_tasks_list()

    def _delete_task(self, tid: str):
        self._store["tasks"] = [t for t in (self._store.get("tasks") or []) if t["id"] != tid]
        save_schedule_store(self._store)
        self.refresh_tasks_list()

    def _open_channels_dialog(self):
        dlg = PushChannelsDialog(self._store.get("channels") or [], parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._store["channels"] = dlg.channels
            save_schedule_store(self._store)
            self.refresh_tasks_list()
            if self.stack.currentIndex() == 1:
                cur_sel = [cid for cid, btn in self._push_target_buttons.items() if btn.isChecked()]
                self._rebuild_push_target_pills(cur_sel)

    # ------------------------------------------------------------------
    # Scheduler & Execution
    # ------------------------------------------------------------------
    def _check_due_tasks(self):
        now = datetime.now()
        for task in list(self._store.get("tasks") or []):
            if is_task_due(task, now=now, catchup_hours=12):
                self.run_task_now(task)

    def run_task_now(self, task: Dict[str, Any]):
        tid = str(task.get("id") or "")
        if any(str(w.task.get("id") or "") == tid and w.isRunning() for w in self._active_workers):
            return

        if task.get("model_mode", "local_current") == "local_current" and task.get("auto_start_model", True):
            started = self.ensure_local_model_running()
            if started:
                self._auto_started_for_task[tid] = True

        api_base, model_name = self.get_local_endpoint()
        self.on_log(f"⏰ [nanobot 定時任務] 開始執行：{task.get('name')} ...")
        worker = ScheduledTaskRunWorker(
            task,
            self._store.get("channels") or [],
            local_api_base=api_base,
            local_model_name=model_name,
        )
        worker.finished_signal.connect(lambda t_id, ok, out, logs, w=worker: self._on_task_finished(t_id, ok, out, logs, w))
        self._active_workers.append(worker)
        worker.start()

    def _on_task_finished(self, tid: str, ok: bool, output: str, push_logs: list, worker: ScheduledTaskRunWorker):
        if worker in self._active_workers:
            self._active_workers.remove(worker)

        now_str = datetime.now().isoformat(timespec="seconds")
        for t in self._store.get("tasks") or []:
            if t["id"] == tid:
                t["last_run_at"] = now_str
                t["last_status"] = "上次成功" if ok else "上次失敗"
                if t.get("schedule_type") == "once":
                    t["enabled"] = False
                if t.get("save_to_chat", True):
                    res = t.setdefault("results", [])
                    res.append({"timestamp": now_str, "ok": ok, "output": output})
                    if len(res) > 30:
                        del res[:-30]
                if t.get("auto_stop_model", False) and self._auto_started_for_task.pop(tid, False):
                    self.stop_auto_started_model()
                break

        save_schedule_store(self._store)
        self.refresh_tasks_list()
        self.on_log(f"{'✅' if ok else '❌'} [nanobot 定時任務] {tid} 完成 | 推播: {', '.join(push_logs) or '無'}")
