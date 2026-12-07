from datetime import datetime, timedelta
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.push_channels import PUSH_CHANNEL_OPTIONS, send_push_message
from core.scheduled_agent import (
    compute_next_run,
    execute_task_with_nanobot_or_local,
    format_next_run_label,
    is_task_due,
    new_task_dict,
)
from core.tools import unified_web_search
from gui.schedule_page import EditPushChannelDialog, SchedulePageWidget


class ScheduledAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_taiwan_push_channel_list_excludes_cn_only_services(self):
        types = [t for t, _name, _grp in PUSH_CHANNEL_OPTIONS]
        for expected in ("telegram", "discord", "line", "slack", "ntfy", "bark", "email", "webhook"):
            self.assertIn(expected, types)
        joined = " ".join(name for _t, name, _g in PUSH_CHANNEL_OPTIONS)
        for excluded in ("微信", "QQ", "釘釘", "飛書"):
            self.assertNotIn(excluded, joined)

    def test_schedule_due_and_12h_catchup(self):
        now = datetime(2026, 12, 6, 10, 0, 0)
        t_due = new_task_dict(name="Morning News", prompt="test", schedule_type="daily", time_str="08:30", enabled=True)
        self.assertTrue(is_task_due(t_due, now=now, catchup_hours=12))

        t_ran = dict(t_due, last_run_at="2026-12-06T08:35:00")
        self.assertFalse(is_task_due(t_ran, now=now, catchup_hours=12))

        t_missed_over_12h = new_task_dict(name="Old", prompt="test", schedule_type="daily", time_str="20:00", enabled=True)
        # 20:00 yesterday is 14h ago -> outside 12h catchup window
        self.assertFalse(is_task_due(t_missed_over_12h, now=now, catchup_hours=12))

        nxt = compute_next_run(t_due, now=now)
        self.assertIsNotNone(nxt)
        self.assertIn("明天", format_next_run_label(t_due, now=now))

    def test_send_push_message_telegram_and_discord_mocked(self):
        with patch("core.push_channels.requests.post") as mock_post:
            mock_post.return_value.ok = True
            mock_post.return_value.status_code = 200
            ok1, _ = send_push_message(
                {"type": "discord", "config": {"webhook_url": "https://discord.com/api/webhooks/1/2"}},
                "Title",
                "Body",
            )
            ok2, _ = send_push_message(
                {"type": "line", "config": {"channel_token": "tok", "user_id": "U123"}},
                "Title",
                "Body",
            )
            self.assertTrue(ok1)
            self.assertTrue(ok2)

    def test_schedule_page_and_channel_dialog_smoke(self):
        page = SchedulePageWidget(
            get_local_endpoint=lambda: ("http://127.0.0.1:8080", "local"),
            ensure_local_model_running=lambda: False,
            stop_auto_started_model=lambda: None,
            on_log=lambda _m: None,
        )
        self.assertEqual(page.stack.count(), 2)
        dlg = EditPushChannelDialog()
        self.assertEqual(dlg.combo_type.count(), 8)
        dlg.close()
        page.close()

    def test_execute_task_tool_calling_loop_and_date_injection(self):
        captured_payloads = []

        class _MockResp:
            def __init__(self, status_code, payload):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self._payload = payload
                self.text = ""

            def json(self):
                return self._payload

        def _fake_post(url, headers=None, json=None, timeout=None):
            captured_payloads.append(json)
            if len(captured_payloads) == 1:
                return _MockResp(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "github_search_repos",
                                                "arguments": '{"query": "text-to-cad", "per_page": 2}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            return _MockResp(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "日報完成：找到 1 個專案。",
                            }
                        }
                    ]
                },
            )

        with patch("core.scheduled_agent.requests.post", side_effect=_fake_post), patch(
            "core.scheduled_agent._github_search_repos",
            return_value={"total_count": 1, "items": [{"full_name": "demo/cad", "html_url": "https://github.com/demo/cad"}]},
        ):
            ok, out = execute_task_with_nanobot_or_local(
                {"name": "Radar", "prompt": "找 CAD 專案", "allow_web": True, "allow_mcp": False},
                local_api_base="http://127.0.0.1:8080",
                local_model_name="qwen-test",
            )

        self.assertTrue(ok)
        self.assertIn("日報完成", out)
        self.assertEqual(len(captured_payloads), 2)
        self.assertIn("tools", captured_payloads[0])
        tool_names = [t["function"]["name"] for t in captured_payloads[0]["tools"]]
        self.assertIn("web_search", tool_names)
        self.assertIn("github_search_repos", tool_names)
        self.assertIn("read_webpage", tool_names)
        sys_msg = captured_payloads[0]["messages"][0]["content"]
        self.assertIn("現在系統本機時間", sys_msg)
        tool_msg = captured_payloads[1]["messages"][-1]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertIn("demo/cad", tool_msg["content"])

    def test_unified_web_search_ddg_html_fallback(self):
        html = (
            '<div class="result">'
            '<a class="result__a" href="/l/?uddg=https%3A%2F%2Fgithub.com%2Fdemo%2Frepo">Demo Repo</a>'
            '<a class="result__snippet">A great CAD tool</a>'
            "</div>"
        )

        class _MockHtmlResp:
            text = html

            def raise_for_status(self):
                return None

        with patch("core.tools._api_keys", return_value={}), patch(
            "core.tools.requests.post", return_value=_MockHtmlResp()
        ):
            res = unified_web_search("demo cad", max_results=3)

        self.assertEqual(res["provider"], "ddg_html")
        self.assertIsNone(res["error"])
        self.assertEqual(len(res["results"]), 1)
        self.assertEqual(res["results"][0]["href"], "https://github.com/demo/repo")

    def test_past_github_urls_injected_for_dedup(self):
        captured = []

        class _MockResp:
            status_code = 200
            ok = True
            text = ""

            def json(self):
                return {"choices": [{"message": {"role": "assistant", "content": "OK"}}]}

        def _fake_post(url, headers=None, json=None, timeout=None):
            captured.append(json)
            return _MockResp()

        task = {
            "name": "Radar",
            "prompt": "找有趣專案",
            "allow_web": False,
            "allow_mcp": False,
            "results": [
                {"ok": False, "output": "https://github.com/ignore/failed-run"},
                {"ok": True, "output": "推薦 https://github.com/foo/bar.git 與 https://github.com/trending"},
                {"ok": True, "output": "再推一次 https://github.com/foo/bar)"},
            ],
        }
        with patch("core.scheduled_agent.requests.post", side_effect=_fake_post):
            ok, _ = execute_task_with_nanobot_or_local(
                task, local_api_base="http://127.0.0.1:8080", local_model_name="qwen-test"
            )
        self.assertTrue(ok)
        user_text = captured[0]["messages"][1]["content"]
        self.assertIn("https://github.com/foo/bar", user_text)
        self.assertNotIn("failed-run", user_text)
        self.assertNotIn("https://github.com/trending", user_text)


if __name__ == "__main__":
    unittest.main()
