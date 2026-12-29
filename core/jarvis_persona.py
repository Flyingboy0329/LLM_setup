"""Hard-jailed single-folder Persona & Habit Sandbox inside E:\\Local DataBase\\jarvis_persona."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


PERSONA_MODES: Dict[str, Dict[str, str]] = {
    "companion": {
        "label": "💬 陪伴戰友",
        "directive": "像並肩作戰的真人戰友與夥伴，口語自然、溫暖有默契，禁止官腔或客服語氣。",
    },
    "tactical": {
        "label": "🛠️ 並肩作戰",
        "directive": "專注工程與任務執行，結論先行、節奏俐落，必要時主動提醒風險與下一步。",
    },
    "speed": {
        "label": "⚡ 極速語音",
        "directive": "極度精簡口語回覆（盡量 1~3 句內講完重點），適合高速語音互動與邊做邊聊。",
    },
}

_ALLOWED_FILES = frozenset({"persona_profile.json", "habits.md", "persona_changelog.jsonl"})

DEFAULT_PROFILE: Dict[str, Any] = {
    "active_mode": "companion",
    "user_callname": "",
    "tone_style": "自然口語、像可靠戰友，不使用客服腔與敬語",
    "warmth_level": 8,
    "humor_level": 6,
    "brevity": "balanced",
    "custom_rules": [
        "語音回覆避免念出冗長符號或重複確認廢話",
        "遇見卡關先給直接解法，再補細節",
    ],
}

DEFAULT_HABITS_MD = """# Jarvis 對話語調與互動習慣（Sandboxed）

> 此檔案僅供 Jarvis 記憶你的口癖、節奏與相處偏好；位於專屬沙盒內，無法碰觸資料庫其他檔案。

- 回覆風格：平輩戰友口吻，不講「您好」「為您整理如下」等客服腔。
- 節奏偏好：講重點、口語化，適合直接念出來。
"""


def _is_same_or_child(target: Path, root: Path) -> bool:
    if os.name == "nt":
        t = os.path.normcase(str(target))
        r = os.path.normcase(str(root))
        if t == r:
            return True
        if not r.endswith(("\\", "/")):
            r += "\\"
        return t.startswith(r)
    return target == root or root in target.parents


class PersonaSandbox:
    """Strictly jailed sandbox allowing Jarvis to self-tune tone/habits ONLY in one folder."""

    def __init__(self, sandbox_dir: str | Path = r"E:\Local DataBase\jarvis_persona") -> None:
        self.sandbox_dir = Path(sandbox_dir).expanduser().resolve()

    def _safe_file(self, filename: str) -> Path:
        if filename not in _ALLOWED_FILES:
            raise PermissionError(f"人格沙盒拒絕存取未授權檔名：{filename}")
        candidate = (self.sandbox_dir / filename).resolve()
        if candidate.parent != self.sandbox_dir or not _is_same_or_child(candidate, self.sandbox_dir):
            raise PermissionError(f"路徑跳脫人格沙盒：{candidate}")
        return candidate

    def ensure_initialized(self) -> Dict[str, Any]:
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        prof_path = self._safe_file("persona_profile.json")
        habits_path = self._safe_file("habits.md")
        if not prof_path.exists():
            prof_path.write_text(json.dumps(DEFAULT_PROFILE, indent=4, ensure_ascii=False), encoding="utf-8")
        if not habits_path.exists():
            habits_path.write_text(DEFAULT_HABITS_MD, encoding="utf-8")
        return {
            "ok": True,
            "sandbox_dir": str(self.sandbox_dir),
            "profile_path": str(prof_path),
            "habits_path": str(habits_path),
        }

    def load_profile(self) -> Dict[str, Any]:
        self.ensure_initialized()
        prof_path = self._safe_file("persona_profile.json")
        try:
            raw = json.loads(prof_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = dict(DEFAULT_PROFILE)
                merged.update(raw)
                return merged
        except (OSError, json.JSONDecodeError):
            pass
        return dict(DEFAULT_PROFILE)

    def save_profile(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        self.ensure_initialized()
        prof_path = self._safe_file("persona_profile.json")
        merged = dict(DEFAULT_PROFILE)
        merged.update(profile)
        prof_path.write_text(json.dumps(merged, indent=4, ensure_ascii=False), encoding="utf-8")
        return merged

    def read_habits(self, max_chars: int = 2000) -> str:
        self.ensure_initialized()
        habits_path = self._safe_file("habits.md")
        try:
            return habits_path.read_text(encoding="utf-8")[:max_chars]
        except OSError:
            return DEFAULT_HABITS_MD

    def write_habits(self, content: str) -> None:
        self.ensure_initialized()
        habits_path = self._safe_file("habits.md")
        habits_path.write_text(content, encoding="utf-8")

    def set_mode(self, mode: str) -> Dict[str, Any]:
        if mode not in PERSONA_MODES:
            mode = "companion"
        prof = self.load_profile()
        prof["active_mode"] = mode
        return self.save_profile(prof)

    def update_persona(
        self,
        *,
        tone_style: Optional[str] = None,
        user_callname: Optional[str] = None,
        warmth_level: Optional[int] = None,
        humor_level: Optional[int] = None,
        brevity: Optional[str] = None,
        add_habit: Optional[str] = None,
        active_mode: Optional[str] = None,
        reason: str = "對話即時微調",
    ) -> Dict[str, Any]:
        """Self-tune Jarvis tone and habits inside the sandbox and log audit trail."""
        prof = self.load_profile()
        changes: Dict[str, Any] = {}

        if active_mode and active_mode in PERSONA_MODES:
            prof["active_mode"] = active_mode
            changes["active_mode"] = active_mode
        if tone_style is not None and tone_style.strip():
            prof["tone_style"] = tone_style.strip()
            changes["tone_style"] = prof["tone_style"]
        if user_callname is not None:
            prof["user_callname"] = user_callname.strip()
            changes["user_callname"] = prof["user_callname"]
        if warmth_level is not None:
            prof["warmth_level"] = max(0, min(10, int(warmth_level)))
            changes["warmth_level"] = prof["warmth_level"]
        if humor_level is not None:
            prof["humor_level"] = max(0, min(10, int(humor_level)))
            changes["humor_level"] = prof["humor_level"]
        if brevity in ("short", "balanced", "detailed"):
            prof["brevity"] = brevity
            changes["brevity"] = brevity

        if add_habit and add_habit.strip():
            habit_clean = add_habit.strip()
            habits = self.read_habits(max_chars=12000)
            if habit_clean not in habits:
                stamp = datetime.now().strftime("%Y-%m-%d")
                habits = habits.rstrip() + f"\n- [{stamp}] {habit_clean}\n"
                self.write_habits(habits)
            changes["add_habit"] = habit_clean

        self.save_profile(prof)
        self._append_changelog(reason=reason, changes=changes)
        return {"ok": True, "sandbox_dir": str(self.sandbox_dir), "changes": changes, "profile": prof}

    def _append_changelog(self, *, reason: str, changes: Dict[str, Any]) -> None:
        log_path = self._safe_file("persona_changelog.jsonl")
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "reason": reason,
            "changes": changes,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def render_for_prompt(self) -> str:
        """Render compact live persona & habit directives for system prompt."""
        prof = self.load_profile()
        mode_id = str(prof.get("active_mode") or "companion")
        mode_info = PERSONA_MODES.get(mode_id, PERSONA_MODES["companion"])
        callname = str(prof.get("user_callname") or "").strip()
        call_rule = f"對使用者稱呼：{callname}" if callname else "對使用者稱呼：平輩戰友口吻（不用敬語）"

        habits_lines: List[str] = []
        for line in self.read_habits(max_chars=1400).splitlines():
            s = line.strip()
            if s.startswith("- "):
                habits_lines.append(s)
        habits_block = "\n".join(habits_lines[-6:]) if habits_lines else "- 保持自然口語"

        return (
            f"【互動人格 ({mode_info['label']})】{mode_info['directive']}\n"
            f"- {call_rule}｜語調：{prof.get('tone_style', '')}｜"
            f"溫度 {prof.get('warmth_level', 8)}/10 · 幽默 {prof.get('humor_level', 6)}/10 · 長度 {prof.get('brevity', 'balanced')}\n"
            f"【已養成習慣 (沙盒：{self.sandbox_dir})】\n{habits_block}"
        )
