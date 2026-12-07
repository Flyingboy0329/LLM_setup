from __future__ import annotations

from email.message import EmailMessage
import json
import smtplib
from typing import Any, Dict, List, Tuple
import urllib.parse

import requests


PUSH_CHANNEL_OPTIONS: List[Tuple[str, str, str]] = [
    # (type_id, display_name, group)
    ("telegram", "Telegram", "即時通訊"),
    ("discord", "Discord Webhook", "即時通訊"),
    ("line", "LINE Messaging API", "即時通訊"),
    ("slack", "Slack Webhook", "即時通訊"),
    ("ntfy", "ntfy.sh (Android / iOS)", "手機推播"),
    ("bark", "Bark (iPhone 通知)", "手機推播"),
    ("email", "Email (Gmail SMTP)", "長文信箱"),
    ("webhook", "自定義 Webhook (JSON)", "開發擴充"),
]

CHANNEL_HELP_TEXT: Dict[str, str] = {
    "telegram": "在 Telegram 找 @BotFather 發 /newbot 建立機器人並複製 Token；先傳任意訊息給機器人，再點「查詢」自動帶入 Chat ID。",
    "discord": "在 Discord 頻道設定 → 整合 → Webhook 建立並複製 Webhook URL，即可直接發送任務報告卡片。",
    "line": "至 LINE Developers 建立 Messaging API Channel，填入 Channel Access Token 與您的 LINE User ID（免費方案每月 200 則推播）。",
    "slack": "在 Slack App 設定 Incoming Webhooks 並複製 Webhook URL。",
    "ntfy": "手機安裝 ntfy App 並訂閱自訂 Topic 名稱即可免費推播，無需註冊帳號（預設伺服器 https://ntfy.sh）。",
    "bark": "iPhone 安裝 Bark App 后複製專屬推播網址（如 https://api.day.app/你的Key/）。",
    "email": "適合長篇日報/週報閱讀。使用 Gmail 時請至 Google 帳戶啟用兩步驟驗證並產生 16 碼「應用程式密碼」。",
    "webhook": "以 HTTP POST 發送 JSON（包含 title、content、timestamp），可串接 n8n、Make 或 Home Assistant。",
}


def channel_display_label(channel_type: str) -> str:
    for tid, name, _grp in PUSH_CHANNEL_OPTIONS:
        if tid == channel_type:
            return name
    return channel_type


def fetch_telegram_chat_id(bot_token: str, api_base: str = "") -> Tuple[bool, str, str]:
    token = (bot_token or "").strip()
    if not token:
        return False, "", "請先填入 Bot Token"
    base = (api_base or "").strip().rstrip("/") or "https://api.telegram.org"
    try:
        resp = requests.get(f"{base}/bot{token}/getUpdates", timeout=10)
        data = resp.json()
        if not resp.ok or not data.get("ok"):
            return False, "", data.get("description") or f"HTTP {resp.status_code}"
        results = data.get("result") or []
        for item in reversed(results):
            msg = item.get("message") or item.get("channel_post") or item.get("my_chat_member") or {}
            chat = msg.get("chat") or {}
            cid = chat.get("id")
            if cid is not None:
                return True, str(cid), f"已取得 Chat ID: {cid}"
        return False, "", "尚無對話紀錄，請先在 Telegram 私訊機器人一句話後再點查詢。"
    except Exception as exc:
        return False, "", str(exc)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 20)] + "\n...(內容過長已截斷)"


def send_push_message(channel: Dict[str, Any], title: str, content: str) -> Tuple[bool, str]:
    ctype = str(channel.get("type") or "").strip().lower()
    cfg = channel.get("config") or {}
    full_text = f"【{title}】\n\n{content}".strip()

    try:
        if ctype == "telegram":
            token = str(cfg.get("bot_token") or "").strip()
            chat_id = str(cfg.get("chat_id") or "").strip()
            base = str(cfg.get("api_base") or "").strip().rstrip("/") or "https://api.telegram.org"
            if not token or not chat_id:
                return False, "Telegram 缺少 Bot Token 或 Chat ID"
            resp = requests.post(
                f"{base}/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": _truncate(full_text, 4000)},
                timeout=15,
            )
            if resp.ok:
                return True, "Telegram 推送成功"
            return False, f"Telegram 失敗 ({resp.status_code}): {resp.text[:160]}"

        if ctype == "discord":
            url = str(cfg.get("webhook_url") or "").strip()
            if not url:
                return False, "Discord 缺少 Webhook URL"
            resp = requests.post(
                url,
                json={
                    "embeds": [
                        {
                            "title": _truncate(title, 240),
                            "description": _truncate(content, 3800),
                            "color": 0x00F5D4,
                        }
                    ]
                },
                timeout=15,
            )
            if 200 <= resp.status_code < 300:
                return True, "Discord 推送成功"
            return False, f"Discord 失敗 ({resp.status_code}): {resp.text[:160]}"

        if ctype == "line":
            token = str(cfg.get("channel_token") or "").strip()
            user_id = str(cfg.get("user_id") or "").strip()
            if not token or not user_id:
                return False, "LINE 缺少 Channel Access Token 或 User ID"
            resp = requests.post(
                "https://api.line.me/v2/bot/message/push",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json={
                    "to": user_id,
                    "messages": [{"type": "text", "text": _truncate(full_text, 4800)}],
                },
                timeout=15,
            )
            if resp.ok:
                return True, "LINE 推送成功"
            return False, f"LINE 失敗 ({resp.status_code}): {resp.text[:160]}"

        if ctype == "slack":
            url = str(cfg.get("webhook_url") or "").strip()
            if not url:
                return False, "Slack 缺少 Webhook URL"
            resp = requests.post(url, json={"text": _truncate(full_text, 3800)}, timeout=15)
            if resp.ok:
                return True, "Slack 推送成功"
            return False, f"Slack 失敗 ({resp.status_code}): {resp.text[:160]}"

        if ctype == "ntfy":
            server = str(cfg.get("server_url") or "https://ntfy.sh").strip().rstrip("/")
            topic = str(cfg.get("topic") or "").strip().lstrip("/")
            if not topic:
                return False, "ntfy 缺少 Topic 名稱"
            resp = requests.post(
                f"{server}/{topic}",
                data=_truncate(content, 3800).encode("utf-8"),
                headers={"Title": title.encode("utf-8")},
                timeout=15,
            )
            if resp.ok:
                return True, "ntfy 推送成功"
            return False, f"ntfy 失敗 ({resp.status_code}): {resp.text[:160]}"

        if ctype == "bark":
            bark_url = str(cfg.get("bark_url") or "").strip().rstrip("/")
            if not bark_url:
                return False, "Bark 缺少推播網址"
            resp = requests.post(
                bark_url,
                json={"title": _truncate(title, 120), "body": _truncate(content, 3500)},
                timeout=15,
            )
            if resp.ok:
                return True, "Bark 推送成功"
            # Fallback GET style
            q_title = urllib.parse.quote(_truncate(title, 120))
            q_body = urllib.parse.quote(_truncate(content, 1800))
            resp2 = requests.get(f"{bark_url}/{q_title}/{q_body}", timeout=15)
            if resp2.ok:
                return True, "Bark 推送成功"
            return False, f"Bark 失敗 ({resp.status_code})"

        if ctype == "email":
            smtp_host = str(cfg.get("smtp_host") or "smtp.gmail.com").strip()
            smtp_port = int(cfg.get("smtp_port") or 465)
            sender = str(cfg.get("sender_email") or "").strip()
            password = str(cfg.get("app_password") or "").strip()
            recipient = str(cfg.get("recipient_email") or sender).strip()
            if not sender or not password or not recipient:
                return False, "Email 缺少寄件信箱、應用程式密碼或收件信箱"
            msg = EmailMessage()
            msg["Subject"] = title
            msg["From"] = sender
            msg["To"] = recipient
            msg.set_content(content)
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15) as server:
                server.login(sender, password)
                server.send_message(msg)
            return True, "Email 寄送成功"

        if ctype == "webhook":
            url = str(cfg.get("webhook_url") or "").strip()
            auth_header = str(cfg.get("auth_header") or "").strip()
            if not url:
                return False, "自定義 Webhook 缺少 URL"
            headers = {"Content-Type": "application/json"}
            if auth_header:
                headers["Authorization"] = auth_header
            payload = {"title": title, "content": content, "text": full_text}
            resp = requests.post(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, timeout=15)
            if 200 <= resp.status_code < 300:
                return True, "Webhook 推送成功"
            return False, f"Webhook 失敗 ({resp.status_code}): {resp.text[:160]}"

        return False, f"不支援的推送類型: {ctype}"
    except Exception as exc:
        return False, f"推送例外: {exc}"
