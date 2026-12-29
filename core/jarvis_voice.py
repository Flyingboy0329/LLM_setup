"""Voice STT (sherpa-onnx SenseVoiceSmall INT8 + Silero VAD), subprocess supervisor, and tag parser."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.jarvis_config import resolve_compute_tier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOICE_MODELS_DIR = PROJECT_ROOT / "voice_models"

SILERO_VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
SENSEVOICE_URLS = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
)

_SENSEVOICE_TAG_RE = re.compile(r"<\|([^|>]+)\|>")
_EMOTION_TOKENS = frozenset({"HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED", "SURPRISED", "LAUGHTER", "SIGH", "CRY", "COUGH"})


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def resolve_voice_python_executable() -> str:
    """Prefer dedicated jarvis_voice Python 3.12 env when present; else current interpreter."""
    candidates = [
        Path(sys.executable).resolve().parent / "envs" / "jarvis_voice" / "python.exe",
        Path.home() / "miniconda3" / "envs" / "jarvis_voice" / "python.exe",
        Path.home() / "anaconda3" / "envs" / "jarvis_voice" / "python.exe",
        Path(sys.executable).resolve().parent / "envs" / "jarvis_voice" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return sys.executable


def _env_has_package(python_exe: str, pkg_dir_name: str) -> bool:
    py = Path(python_exe).resolve()
    if str(py) == str(Path(sys.executable).resolve()):
        return _has_module(pkg_dir_name)
    site_pkg = py.parent / "Lib" / "site-packages"
    if not site_pkg.is_dir():
        site_pkg = py.parent.parent / "lib" / f"python3.12" / "site-packages"
    return (
        (site_pkg / pkg_dir_name).exists()
        or (site_pkg / f"{pkg_dir_name}.py").exists()
        or any(site_pkg.glob(f"{pkg_dir_name}*.pyd"))
    )


def get_voice_model_paths(models_dir: Optional[Path] = None) -> Dict[str, Path]:
    base = Path(models_dir) if models_dir else VOICE_MODELS_DIR
    return {
        "base_dir": base,
        "silero_vad": base / "silero_vad.onnx",
        "sensevoice_dir": base / "sense-voice-int8",
        "sensevoice_model": base / "sense-voice-int8" / "model.int8.onnx",
        "sensevoice_tokens": base / "sense-voice-int8" / "tokens.txt",
    }


def has_sensevoice_models(models_dir: Optional[Path] = None) -> bool:
    paths = get_voice_model_paths(models_dir)
    return (
        paths["silero_vad"].is_file()
        and paths["sensevoice_model"].is_file()
        and paths["sensevoice_tokens"].is_file()
    )


def get_voice_capabilities() -> Dict[str, Any]:
    """Report sherpa-onnx + sounddevice + SenseVoice/Silero readiness."""
    voice_py = resolve_voice_python_executable()
    caps = {
        "sherpa_onnx": _env_has_package(voice_py, "sherpa_onnx"),
        "sounddevice": _env_has_package(voice_py, "sounddevice"),
        "numpy": _env_has_package(voice_py, "numpy"),
        "voice_python": voice_py,
    }
    missing = [k.replace("_", "-") for k in ("sherpa_onnx", "sounddevice", "numpy") if not caps[k]]
    models_ok = has_sensevoice_models()
    caps["stt_ready"] = caps["sherpa_onnx"] and caps["sounddevice"] and caps["numpy"]
    caps["wakeword_ready"] = caps["stt_ready"]
    caps["sensevoice_models_ready"] = models_ok
    caps["silero_vad_ready"] = get_voice_model_paths()["silero_vad"].is_file()
    caps["install_hint"] = (
        f"pip install {' '.join(missing)}" if missing else f"所有語音輸入套件已就緒 (0 VRAM · {Path(voice_py).parent.name})"
    )
    return caps


def ensure_sensevoice_models(
    models_dir: Optional[Path] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Download Silero VAD (~2MB) and SenseVoiceSmall INT8 (~230MB) if missing."""
    paths = get_voice_model_paths(models_dir)
    paths["base_dir"].mkdir(parents=True, exist_ok=True)
    paths["sensevoice_dir"].mkdir(parents=True, exist_ok=True)

    if has_sensevoice_models(models_dir):
        return {"ok": True, "downloaded": False, **{k: str(v) for k, v in paths.items()}}

    try:
        if not paths["silero_vad"].is_file():
            if on_status:
                on_status("📥 正在下載 Silero VAD 模型 (約 2 MB)...")
            _download_file(SILERO_VAD_URL, paths["silero_vad"])

        if not (paths["sensevoice_model"].is_file() and paths["sensevoice_tokens"].is_file()):
            if on_status:
                on_status("📥 正在下載 SenseVoiceSmall INT8 模型 (約 230 MB，0 VRAM)...")
            archive_path = paths["base_dir"] / "sensevoice_int8.tar.bz2"
            last_err: Optional[Exception] = None
            for url in SENSEVOICE_URLS:
                try:
                    _download_file(url, archive_path)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
            if last_err is not None:
                raise last_err

            if on_status:
                on_status("📦 正在解壓縮 SenseVoiceSmall INT8 權重...")
            with tarfile.open(archive_path, "r:bz2") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    fname = Path(member.name).name
                    if fname in ("model.int8.onnx", "tokens.txt"):
                        src = tf.extractfile(member)
                        if src is not None:
                            (paths["sensevoice_dir"] / fname).write_bytes(src.read())
            archive_path.unlink(missing_ok=True)

        ok = has_sensevoice_models(models_dir)
        return {
            "ok": ok,
            "downloaded": True,
            **{k: str(v) for k, v in paths.items()},
            **({} if ok else {"error": "解壓縮後仍找不到 model.int8.onnx 或 tokens.txt"}),
        }
    except Exception as exc:
        return {"ok": False, "error": f"下載語音模型失敗：{exc}"}


def _download_file(url: str, dest: Path) -> None:
    import requests

    with requests.get(url, stream=True, timeout=(10, 120)) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)


def parse_sensevoice_tags(raw_text: str) -> Tuple[str, str]:
    """Strip SenseVoice language/emotion/event tags and return (clean_text, emotion_summary)."""
    if not raw_text:
        return "", ""
    tags = _SENSEVOICE_TAG_RE.findall(raw_text)
    emotions = [t.upper() for t in tags if t.upper() in _EMOTION_TOKENS and t.upper() != "NEUTRAL"]
    clean = _SENSEVOICE_TAG_RE.sub("", raw_text).strip()
    return clean, ", ".join(dict.fromkeys(emotions))


def _normalize_wake_text(s: str) -> str:
    return re.sub(r"[\s,，。:：!！?？、.;；'\"`~\-—_]+", " ", (s or "").lower()).strip()


def _fuzzy_pinyin(py: str) -> str:
    p = (py or "").lower().strip()
    if p.startswith(("zh", "ch", "sh")):
        p = p[0] + p[2:]
    if p.endswith("eng"):
        p = p[:-1]
    elif p.endswith("ing"):
        p = p[:-1]
    return p


def _is_cjk_char(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _match_cjk_homophone(text: str, alias: str) -> Optional[str]:
    """Match >=2-char Chinese wake words by toneless + Taiwanese fuzzy pinyin."""
    alias_cjk = [ch for ch in alias if _is_cjk_char(ch)]
    if len(alias_cjk) < 2:
        return None
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except ImportError:
        return None

    alias_pys = [_fuzzy_pinyin(p) for p in lazy_pinyin("".join(alias_cjk), style=Style.NORMAL)]
    if len(alias_pys) < 2:
        return None

    text_cjk_positions: List[Tuple[int, str]] = []
    for idx, ch in enumerate(text):
        if _is_cjk_char(ch):
            py = lazy_pinyin(ch, style=Style.NORMAL)
            if py:
                text_cjk_positions.append((idx, _fuzzy_pinyin(py[0])))

    n = len(alias_pys)
    for i in range(0, len(text_cjk_positions) - n + 1):
        window = [item[1] for item in text_cjk_positions[i : i + n]]
        if window == alias_pys:
            end_char_idx = text_cjk_positions[i + n - 1][0]
            return text[end_char_idx + 1 :].lstrip(" ,，。:：!！?？、")
    return None


def _match_greeting_variant(text: str, alias_norm: str) -> Optional[str]:
    parts = alias_norm.split()
    if len(parts) == 2 and parts[0] in ("hey", "hi", "hei", "ok"):
        target = re.escape(parts[1])
        pattern = rf"(?:hey|hi|hei|he|ok|嘿|嗨|系|黑)[\s,，。:：!！?？、]*{target}"
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            return text[m.end() :].lstrip(" ,，。:：!！?？、")
    return None


def match_wake_aliases(text: str, aliases: List[str]) -> Optional[str]:
    """Check if spoken text contains any custom wake word (exact, punctuation-free, or homophone)."""
    if not text:
        return None
    low = text.lower().strip()
    norm_text = _normalize_wake_text(text)
    for alias in aliases:
        a = alias.strip().lower()
        if not a:
            continue
        if a in low:
            idx = low.find(a)
            remainder = text.strip()[idx + len(a) :].lstrip(" ,，。:：!！?？、")
            return remainder
        a_norm = _normalize_wake_text(a)
        if a_norm and a_norm in norm_text:
            tokens = [re.escape(tok) for tok in a_norm.split()]
            pattern = r"[\s,，。:：!！?？、.;；'\"`~\-—_]*".join(tokens)
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                return text[m.end() :].lstrip(" ,，。:：!！?？、")
            idx = norm_text.find(a_norm)
            return norm_text[idx + len(a_norm) :].strip()
        if a_norm:
            gv = _match_greeting_variant(text, a_norm)
            if gv is not None:
                return gv
        homo = _match_cjk_homophone(text, a)
        if homo is not None:
            return homo
    return None


def plan_voice_resources(model_size_gb: float, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Plan voice/TTS compute allocation (STT always CPU 0 VRAM)."""
    return resolve_compute_tier(model_size_gb, cfg)


def _find_input_device(sd, keyword: str, device_name: str = "") -> Optional[int]:
    try:
        devs = list(sd.query_devices())
        hostapis = list(sd.query_hostapis())
    except Exception:
        return None

    def _hostapi_rank(dev: Dict[str, Any]) -> int:
        try:
            ha_name = str(hostapis[int(dev.get("hostapi", 0))].get("name", "")).upper()
        except Exception:
            ha_name = ""
        if "MME" in ha_name:
            return 0
        if "WASAPI" in ha_name:
            return 1
        if "DIRECTSOUND" in ha_name:
            return 2
        return 3

    def _matches(needle: str, dev_name: str) -> bool:
        dl = dev_name.strip().lower()
        if not dl:
            return False
        if needle in dl:
            return True
        # Windows MME truncates device names at 31 chars (e.g. 'Microphone (PD200X Podcast Micr').
        return len(dl) >= 20 and needle.startswith(dl)

    for needle in (device_name, keyword):
        n = (needle or "").strip().lower()
        if not n or "系統預設" in n:
            continue
        n_clean = n.split("[")[0].strip()
        if not n_clean:
            continue
        candidates = [
            ( _hostapi_rank(info), idx )
            for idx, info in enumerate(devs)
            if info.get("max_input_channels", 0) > 0 and _matches(n_clean, str(info.get("name", "")))
        ]
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]
    return None


def transcribe_once_mic(
    *,
    duration_sec: float = 5.0,
    device_keyword: str = "Maono",
    device_name: str = "",
    input_gain: float = 1.0,
    models_dir: Optional[Path] = None,
    on_status: Optional[Callable[[str], None]] = None,
    **_unused: Any,
) -> Dict[str, Any]:
    """Record a short push-to-talk clip and transcribe with SenseVoiceSmall INT8 (CPU, 0 VRAM)."""
    caps = get_voice_capabilities()
    if not caps["stt_ready"]:
        return {"ok": False, "error": f"語音套件未齊全（{caps['install_hint']}）"}

    dl = ensure_sensevoice_models(models_dir, on_status=on_status)
    if not dl.get("ok"):
        return {"ok": False, "error": str(dl.get("error") or "找不到 SenseVoice 模型")}

    voice_py = caps["voice_python"]
    cmd = [
        voice_py,
        "-u",
        "-m",
        "core.jarvis_voice_worker",
        "--sensevoice-model",
        dl["sensevoice_model"],
        "--sensevoice-tokens",
        dl["sensevoice_tokens"],
        "--silero-vad",
        dl["silero_vad"],
        "--device-name",
        device_name,
        "--device-keyword",
        device_keyword,
        "--input-gain",
        str(float(input_gain or 1.0)),
        "--once-seconds",
        str(float(duration_sec or 5.0)),
    ]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=max(20, int(duration_sec) + 20),
        env=env,
        creationflags=creationflags,
    )
    text_out, emotion_out, err_out = "", "", ""
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if evt.get("type") == "status" and on_status:
            on_status(str(evt.get("msg") or ""))
        elif evt.get("type") == "transcript":
            text_out = str(evt.get("text") or "")
            emotion_out = str(evt.get("emotion") or "")
        elif evt.get("type") == "error":
            err_out = str(evt.get("msg") or "")
    if err_out:
        return {"ok": False, "error": err_out}
    if proc.returncode != 0 and not text_out:
        return {"ok": False, "error": (proc.stderr or "單次語音辨識失敗").strip()}
    return {"ok": True, "text": text_out, "emotion": emotion_out, "device": "cpu"}


class VoiceSubprocessSupervisor:
    """Runs Silero VAD + SenseVoiceSmall INT8 in an isolated child process for instant kill/free."""

    def __init__(
        self,
        *,
        custom_aliases: Optional[List[str]] = None,
        device_keyword: str = "Maono",
        device_name: str = "",
        input_gain: float = 1.0,
        models_dir: Optional[Path] = None,
        on_wake: Optional[Callable[[], None]] = None,
        on_transcript: Optional[Callable[[str, str], None]] = None,
        on_level: Optional[Callable[[float], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.custom_aliases = list(custom_aliases or ["jarvis", "賈維斯"])
        self.device_keyword = device_keyword
        self.device_name = device_name
        self.input_gain = float(input_gain or 1.0)
        self.models_dir = models_dir
        self.on_wake = on_wake
        self.on_transcript = on_transcript
        self.on_level = on_level
        self.on_status = on_status
        self.on_error = on_error

        self._proc: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stdin_lock = threading.Lock()
        self._stop_requested = False

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def send_control(self, payload: Dict[str, Any]) -> bool:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return False
        try:
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            with self._stdin_lock:
                proc.stdin.write(line)
                proc.stdin.flush()
            return True
        except Exception:
            return False

    def set_tts_active(self, active: bool) -> bool:
        return self.send_control({"cmd": "tts_state", "active": bool(active)})

    def open_followup(self, seconds: float = 12.0) -> bool:
        return self.send_control({"cmd": "followup", "seconds": float(seconds)})

    def start(self) -> None:
        self._stop_requested = False
        threading.Thread(target=self._bootstrap_and_run, daemon=True).start()

    def _bootstrap_and_run(self) -> None:
        caps = get_voice_capabilities()
        if not caps["stt_ready"]:
            if self.on_error:
                self.on_error(f"語音監聽需要安裝套件：{caps['install_hint']}")
            return

        dl = ensure_sensevoice_models(self.models_dir, on_status=self.on_status)
        if not dl.get("ok"):
            if self.on_error:
                self.on_error(str(dl.get("error") or "無法取得 SenseVoice / Silero VAD 模型"))
            return
        if self._stop_requested:
            return

        voice_py = resolve_voice_python_executable()
        cmd = [
            voice_py,
            "-u",
            "-m",
            "core.jarvis_voice_worker",
            "--sensevoice-model",
            dl["sensevoice_model"],
            "--sensevoice-tokens",
            dl["sensevoice_tokens"],
            "--silero-vad",
            dl["silero_vad"],
            "--aliases-json",
            json.dumps(self.custom_aliases, ensure_ascii=False),
            "--device-name",
            self.device_name,
            "--device-keyword",
            self.device_keyword,
            "--input-gain",
            str(self.input_gain),
        ]
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
        except Exception as exc:
            if self.on_error:
                self.on_error(f"啟動語音子行程失敗：{exc}")
            return

        self._read_loop()

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                if self._stop_requested:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    if self.on_status:
                        self.on_status(line)
                    continue

                etype = evt.get("type")
                if etype == "level" and self.on_level:
                    self.on_level(float(evt.get("value") or 0.0))
                elif etype == "status" and self.on_status:
                    self.on_status(str(evt.get("msg") or ""))
                elif etype == "wake" and self.on_wake:
                    self.on_wake()
                elif etype == "transcript" and self.on_transcript:
                    self.on_transcript(str(evt.get("text") or ""), str(evt.get("emotion") or ""))
                elif etype == "error" and self.on_error:
                    self.on_error(str(evt.get("msg") or ""))
        finally:
            if self.on_level:
                self.on_level(0.0)

    def stop(self) -> None:
        self._stop_requested = True
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self.on_level:
            self.on_level(0.0)
        if self.on_status:
            self.on_status("⏹ 語音監聽子行程已終止，RAM 與麥克風已瞬間釋放。")
