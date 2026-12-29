"""All-channel streaming TTS synthesis, multi-accent voice presets, and barge-in queue."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests


# (display_label, edge_tts_voice_id)
EDGE_VOICE_PRESETS: List[Tuple[str, str]] = [
    ("台灣女聲 · 曉臻 (自然親切)", "zh-TW-HsiaoChenNeural"),
    ("台灣男聲 · 雲哲 (沉穩管家)", "zh-TW-YunJheNeural"),
    ("台灣女聲 · 曉雨 (知性俐落)", "zh-TW-HsiaoYuNeural"),
    ("大陸女聲 · 曉曉 (溫暖自然)", "zh-CN-XiaoxiaoNeural"),
    ("大陸男聲 · 雲希 (陽光青年)", "zh-CN-YunxiNeural"),
    ("大陸男聲 · 雲健 (沉穩磁性)", "zh-CN-YunjianNeural"),
    ("大陸男聲 · 雲揚 (專業播報)", "zh-CN-YunyangNeural"),
    ("大陸女聲 · 曉伊 (活潑俏皮)", "zh-CN-XiaoyiNeural"),
    ("英語男聲 · Andrew (英美腔講中文)", "en-US-AndrewMultilingualNeural"),
    ("英語男聲 · Brian (沉穩英美腔講中文)", "en-US-BrianMultilingualNeural"),
    ("英語女聲 · Ava (美式腔講中文)", "en-US-AvaMultilingualNeural"),
    ("英語女聲 · Emma (溫柔美式講中文)", "en-US-EmmaMultilingualNeural"),
]

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_URL_RE = re.compile(r"https?://\S+")
_MD_DECOR_RE = re.compile(r"[`*_~]+")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_LIST_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_MULTI_WS_RE = re.compile(r"\s+")


def clean_text_for_speech(text: str) -> str:
    """Strip Markdown noise and replace code blocks/URLs for natural speech."""
    if not text:
        return ""
    cleaned = _FENCED_CODE_RE.sub(" 程式碼已輸出在畫面上。 ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" 網址 ", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_LIST_RE.sub("", cleaned)
    cleaned = _MD_DECOR_RE.sub("", cleaned)
    cleaned = cleaned.replace(">", " ")
    cleaned = _MULTI_WS_RE.sub(" ", cleaned).strip()
    return cleaned


class SentenceStreamSplitter:
    """Incrementally splits streaming LLM token deltas into speakable sentences."""

    _CJK_ENDERS = frozenset("。！？\n")

    def __init__(self, min_chars: int = 8) -> None:
        self.min_chars = max(2, int(min_chars))
        self._buf = ""

    def feed(self, delta: str) -> List[str]:
        if not delta:
            return []
        self._buf += delta
        sentences: List[str] = []

        while self._buf:
            split_idx = self._find_split_index()
            if split_idx is None:
                break
            chunk = self._buf[: split_idx + 1].strip()
            self._buf = self._buf[split_idx + 1 :]
            if chunk:
                sentences.append(chunk)
        return sentences

    def _find_split_index(self) -> Optional[int]:
        buf = self._buf
        n = len(buf)
        for i, ch in enumerate(buf):
            if ch in self._CJK_ENDERS:
                if i + 1 >= self.min_chars or ch == "\n":
                    if len(buf[: i + 1].strip()) >= 2:
                        return i
            elif ch in ".!?" and i + 1 >= self.min_chars:
                prev_ch = buf[i - 1] if i > 0 else ""
                next_ch = buf[i + 1] if i + 1 < n else ""
                if ch == "." and prev_ch.isdigit() and (not next_ch or next_ch.isdigit()):
                    continue
                if not next_ch or next_ch.isspace() or ord(next_ch) > 127:
                    return i
        return None

    def flush(self) -> Optional[str]:
        rem = self._buf.strip()
        self._buf = ""
        return rem if rem else None


def get_tts_capabilities() -> Dict[str, Any]:
    """Report which local/remote TTS backends are available."""
    edge_ok = False
    onnx_ok = False
    try:
        import edge_tts  # type: ignore # noqa: F401
        edge_ok = True
    except ImportError:
        pass
    try:
        import kokoro_onnx  # type: ignore # noqa: F401
        onnx_ok = True
    except ImportError:
        try:
            import sherpa_onnx  # type: ignore # noqa: F401
            onnx_ok = True
        except ImportError:
            pass
    return {
        "edge_tts": edge_ok,
        "offline_onnx": onnx_ok,
        "gptsovits_http": True,
        "openai_compat": True,
        "fish_audio": True,
    }


def _tcp_probe(url: str, timeout: float = 1.5) -> Tuple[bool, str]:
    parsed = urllib.parse.urlparse(url.strip())
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, f"{host}:{port}"
    except Exception as exc:
        return False, f"{host}:{port} 無法連線 ({exc})"


def probe_tts_channel(audio_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Quick connectivity & config readiness check for the selected TTS channel."""
    cfg = dict(audio_cfg or {})
    mode = str(cfg.get("tts_engine") or "auto").lower()

    if mode == "gptsovits":
        url = str(cfg.get("gptsovits_url") or "http://127.0.0.1:9880/tts").strip()
        ref = str(cfg.get("gptsovits_ref_audio") or "").strip()
        ok, detail = _tcp_probe(url)
        if not ok:
            return {"ok": False, "channel": "gptsovits", "msg": f"GPT-SoVITS API 未啟動：{detail}"}
        if ref and not Path(ref).is_file():
            return {"ok": False, "channel": "gptsovits", "msg": f"API 已連線，但找不到參考音檔：{ref}"}
        return {"ok": True, "channel": "gptsovits", "msg": f"GPT-SoVITS API 已就緒 ({detail})"}

    if mode == "openai_compat":
        url = str(cfg.get("openai_tts_url") or "http://127.0.0.1:8880/v1/audio/speech").strip()
        ok, detail = _tcp_probe(url)
        if not ok:
            return {"ok": False, "channel": "openai_compat", "msg": f"OpenAI 相容端點未啟動：{detail}"}
        return {"ok": True, "channel": "openai_compat", "msg": f"OpenAI 相容 TTS 端點已連線 ({detail})"}

    if mode == "fish_audio":
        key = str(cfg.get("fish_api_key") or "").strip()
        if not key:
            return {"ok": False, "channel": "fish_audio", "msg": "尚未填入 Fish Audio API Key"}
        ok, detail = _tcp_probe("https://api.fish.audio/v1/tts")
        if not ok:
            return {"ok": False, "channel": "fish_audio", "msg": f"無法連線 Fish Audio 雲端：{detail}"}
        return {"ok": True, "channel": "fish_audio", "msg": "Fish Audio Key 已設定且雲端可達"}

    caps = get_tts_capabilities()
    if caps.get("edge_tts"):
        return {"ok": True, "channel": mode, "msg": "Edge-TTS 模組已就緒 (0 VRAM)"}
    return {"ok": False, "channel": mode, "msg": "尚未安裝 edge-tts (pip install edge-tts)"}


class GPTSovitsProcessManager:
    """Lightweight launcher for local GPT-SoVITS API server pinned to a chosen GPU (default cuda:1 / 3060)."""

    def __init__(
        self,
        *,
        on_log: Optional[Callable[[str], None]] = None,
        on_state_changed: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.on_log = on_log
        self.on_state_changed = on_state_changed
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _resolve_launch_command(self, target_path: str, url: str) -> Tuple[List[str], Path]:
        p = Path(target_path.strip())
        if not p.exists():
            raise FileNotFoundError(f"找不到 GPT-SoVITS 目錄或腳本：{target_path}")

        parsed = urllib.parse.urlparse((url or "http://127.0.0.1:9880/tts").strip())
        host = parsed.hostname or "127.0.0.1"
        port = str(parsed.port or 9880)

        if p.is_file():
            work_dir = p.parent
            if p.suffix.lower() in (".bat", ".cmd"):
                return ["cmd.exe", "/c", str(p)], work_dir
            if p.suffix.lower() == ".py":
                py = self._find_python_in_dir(work_dir)
                return [py, "-u", str(p), "-a", host, "-p", port], work_dir
            raise ValueError(f"不支援的啟動檔格式：{p.name}（請選 .bat / .py 或 GPT-SoVITS 資料夾）")

        for bat_name in ("go-api.bat", "api.bat", "start_api.bat"):
            cand = p / bat_name
            if cand.is_file():
                return ["cmd.exe", "/c", str(cand)], p
        for py_name in ("api_v2.py", "api.py"):
            cand = p / py_name
            if cand.is_file():
                py = self._find_python_in_dir(p)
                return [py, "-u", str(cand), "-a", host, "-p", port], p
        raise FileNotFoundError(f"資料夾內找不到 go-api.bat / api_v2.py / api.py：{p}")

    @staticmethod
    def _find_python_in_dir(base_dir: Path) -> str:
        for rel in (
            Path("runtime") / "python.exe",
            Path(".venv") / "Scripts" / "python.exe",
            Path("venv") / "Scripts" / "python.exe",
        ):
            cand = base_dir / rel
            if cand.is_file():
                return str(cand)
        return sys.executable

    def start(self, target_path: str, *, gpu_index: str = "1", url: str = "http://127.0.0.1:9880/tts") -> Dict[str, Any]:
        if self.is_running():
            return {"ok": True, "msg": "GPT-SoVITS 已在運行中"}
        try:
            cmd, work_dir = self._resolve_launch_command(target_path, url)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        gpu = str(gpu_index).strip()
        if gpu.lower() == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        elif gpu != "":
            env["CUDA_VISIBLE_DEVICES"] = gpu

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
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
            return {"ok": False, "error": f"啟動 GPT-SoVITS 失敗：{exc}"}

        with self._lock:
            self._proc = proc
        if self.on_state_changed:
            self.on_state_changed(True)
        if self.on_log:
            self.on_log(f"🚀 已啟動 GPT-SoVITS (GPU={gpu or 'auto'}): {' '.join(cmd)}")
        threading.Thread(target=self._tail_logs, args=(proc,), daemon=True).start()
        return {"ok": True, "msg": "GPT-SoVITS 啟動中..."}

    def _tail_logs(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    txt = line.rstrip()
                    if txt and self.on_log:
                        self.on_log(f"[GPT-SoVITS] {txt}")
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
            if self.on_state_changed:
                self.on_state_changed(False)
            if self.on_log:
                self.on_log("⏹ GPT-SoVITS API 程序已結束。")

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None or proc.poll() is not None:
            if self.on_state_changed:
                self.on_state_changed(False)
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5,
                )
            else:
                proc.terminate()
                proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        if self.on_state_changed:
            self.on_state_changed(False)


def _synthesize_edge(text: str, out_mp3: Path, voice: str, rate: str, pitch: str = "+0Hz") -> Path:
    import edge_tts  # type: ignore

    async def _run() -> None:
        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
        await comm.save(str(out_mp3))

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_run())
    finally:
        loop.close()

    if not out_mp3.exists() or out_mp3.stat().st_size == 0:
        raise RuntimeError("edge-tts 未產生有效音訊檔。")
    return out_mp3


def _synthesize_gptsovits(
    text: str,
    out_wav: Path,
    *,
    url: str,
    ref_audio_path: str = "",
    prompt_text: str = "",
    prompt_lang: str = "zh",
    text_lang: str = "zh",
) -> Path:
    endpoint = (url or "http://127.0.0.1:9880/tts").strip()
    payload: Dict[str, Any] = {
        "text": text,
        "text_lang": text_lang or "zh",
        "media_type": "wav",
        "streaming_mode": False,
    }
    if ref_audio_path.strip():
        payload["ref_audio_path"] = ref_audio_path.strip()
        payload["prompt_lang"] = prompt_lang or "zh"
        if prompt_text.strip():
            payload["prompt_text"] = prompt_text.strip()
    resp = requests.post(endpoint, json=payload, timeout=90)
    resp.raise_for_status()
    if len(resp.content) < 64:
        raise RuntimeError("GPT-SoVITS 回傳音訊為空。")
    out_wav.write_bytes(resp.content)
    return out_wav


def _synthesize_openai_compat(
    text: str,
    out_audio: Path,
    *,
    url: str,
    api_key: str = "",
    model: str = "tts-1",
    voice: str = "alloy",
    speed: float = 1.05,
) -> Path:
    endpoint = (url or "http://127.0.0.1:8880/v1/audio/speech").strip()
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    payload = {
        "model": model or "tts-1",
        "input": text,
        "voice": voice or "alloy",
        "speed": float(speed or 1.0),
        "response_format": "mp3",
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    if len(resp.content) < 64:
        raise RuntimeError("OpenAI 相容 TTS 回傳音訊為空。")
    out_audio.write_bytes(resp.content)
    return out_audio


def _synthesize_fish_audio(
    text: str,
    out_mp3: Path,
    *,
    api_key: str,
    reference_id: str = "",
) -> Path:
    if not api_key.strip():
        raise RuntimeError("未設定 Fish Audio API Key。")
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "text": text,
        "format": "mp3",
        "latency": "balanced",
    }
    if reference_id.strip():
        payload["reference_id"] = reference_id.strip()
    resp = requests.post("https://api.fish.audio/v1/tts", headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    if len(resp.content) < 64:
        raise RuntimeError("Fish Audio 回傳音訊為空。")
    out_mp3.write_bytes(resp.content)
    return out_mp3


def synthesize_speech_file(
    text: str,
    cache_dir: Optional[Path] = None,
    *,
    engine: str = "auto",
    edge_voice: str = "zh-TW-HsiaoChenNeural",
    edge_rate: str = "+14%",
    edge_pitch: str = "+0Hz",
    audio_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Synthesize speech to a local audio file across all supported TTS channels."""
    spoken = clean_text_for_speech(text)
    if not spoken:
        return {"ok": False, "error": "無可念出的純文字內容。"}

    cfg = dict(audio_cfg or {})
    out_dir = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "jarvis_tts_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"tts_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
    mode = str(engine or cfg.get("tts_engine") or "auto").lower()

    if mode == "gptsovits":
        try:
            wav = _synthesize_gptsovits(
                spoken,
                out_dir / f"{stem}.wav",
                url=str(cfg.get("gptsovits_url", "http://127.0.0.1:9880/tts")),
                ref_audio_path=str(cfg.get("gptsovits_ref_audio", "")),
                prompt_text=str(cfg.get("gptsovits_prompt_text", "")),
                prompt_lang=str(cfg.get("gptsovits_prompt_lang", "zh")),
                text_lang=str(cfg.get("gptsovits_text_lang", "zh")),
            )
            return {"ok": True, "backend": "gptsovits", "path": str(wav), "text": spoken}
        except Exception as exc:
            return {"ok": False, "error": f"GPT-SoVITS 合成失敗：{exc}"}

    if mode == "openai_compat":
        try:
            mp3 = _synthesize_openai_compat(
                spoken,
                out_dir / f"{stem}.mp3",
                url=str(cfg.get("openai_tts_url", "http://127.0.0.1:8880/v1/audio/speech")),
                api_key=str(cfg.get("openai_tts_key", "")),
                model=str(cfg.get("openai_tts_model", "tts-1")),
                voice=str(cfg.get("openai_tts_voice", "alloy")),
                speed=float(cfg.get("openai_tts_speed", 1.05) or 1.05),
            )
            return {"ok": True, "backend": "openai-compat", "path": str(mp3), "text": spoken}
        except Exception as exc:
            return {"ok": False, "error": f"OpenAI 相容 TTS 合成失敗：{exc}"}

    if mode == "fish_audio":
        try:
            mp3 = _synthesize_fish_audio(
                spoken,
                out_dir / f"{stem}.mp3",
                api_key=str(cfg.get("fish_api_key", "")),
                reference_id=str(cfg.get("fish_reference_id", "")),
            )
            return {"ok": True, "backend": "fish-audio", "path": str(mp3), "text": spoken}
        except Exception as exc:
            return {"ok": False, "error": f"Fish Audio 合成失敗：{exc}"}

    # auto / edge / edge-tts
    try:
        mp3_path = _synthesize_edge(
            spoken,
            out_dir / f"{stem}.mp3",
            str(cfg.get("edge_voice") or edge_voice),
            str(cfg.get("edge_rate") or edge_rate),
            str(cfg.get("edge_pitch") or edge_pitch),
        )
        return {"ok": True, "backend": "edge-tts", "path": str(mp3_path), "text": spoken}
    except Exception as exc:
        return {"ok": False, "error": f"Edge-TTS 合成失敗：{exc}"}


@dataclass
class TTSJob:
    generation: int
    text: str


class JarvisTTSQueue:
    """Thread-safe synthesis worker supporting all channels and instant barge-in."""

    def __init__(
        self,
        *,
        on_audio_ready: Optional[Callable[[int, str, str, str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
        audio_cfg: Optional[Dict[str, Any]] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.on_audio_ready = on_audio_ready
        self.on_error = on_error
        self.on_stop = on_stop
        self.audio_cfg: Dict[str, Any] = dict(audio_cfg or {})
        self.cache_dir = cache_dir or Path(tempfile.gettempdir()) / "jarvis_tts_cache"

        self._lock = threading.Lock()
        self._generation = 0
        self._queue: "queue.Queue[Optional[TTSJob]]" = queue.Queue()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    @property
    def current_generation(self) -> int:
        with self._lock:
            return self._generation

    def update_audio_config(self, audio_cfg: Dict[str, Any]) -> None:
        with self._lock:
            self.audio_cfg = dict(audio_cfg or {})

    def enqueue(self, text: str) -> int:
        spoken = clean_text_for_speech(text)
        if not spoken:
            return self.current_generation
        with self._lock:
            gen = self._generation
        self._queue.put(TTSJob(generation=gen, text=spoken))
        return gen

    def interrupt(self) -> int:
        """Cancel all queued synthesis jobs and trigger playback stop (Barge-in)."""
        with self._lock:
            self._generation += 1
            new_gen = self._generation
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self.on_stop:
            try:
                self.on_stop()
            except Exception:
                pass
        return new_gen

    def shutdown(self) -> None:
        self._stop_event.set()
        self.interrupt()
        self._queue.put(None)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self._queue.get()
            if job is None:
                break
            if job.generation != self.current_generation:
                continue
            with self._lock:
                cfg_snap = dict(self.audio_cfg)
            res = synthesize_speech_file(
                job.text,
                cache_dir=self.cache_dir,
                engine=str(cfg_snap.get("tts_engine") or "auto"),
                audio_cfg=cfg_snap,
            )
            if job.generation != self.current_generation:
                continue
            if res.get("ok") and self.on_audio_ready:
                self.on_audio_ready(job.generation, str(res["path"]), str(res["text"]), str(res["backend"]))
            elif not res.get("ok") and self.on_error:
                self.on_error(str(res.get("error") or "TTS 合成失敗"))
