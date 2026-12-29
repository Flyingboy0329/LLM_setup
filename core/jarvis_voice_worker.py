"""Standalone child-process voice listener: Silero VAD + SenseVoiceSmall INT8 (0 VRAM)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from typing import Any, Dict, List

_BARGE_IN_STOP_WORDS = frozenset({"停", "停止", "等一下", "等一下啦", "安靜", "閉嘴", "別說了", "stop", "pause", "shut up"})
_BARGE_IN_MIN_RMS = 0.045
_ECHO_COOLDOWN_SEC = 0.45


def _emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensevoice-model", required=True)
    parser.add_argument("--sensevoice-tokens", required=True)
    parser.add_argument("--silero-vad", required=True)
    parser.add_argument("--aliases-json", default="[]")
    parser.add_argument("--device-name", default="")
    parser.add_argument("--device-keyword", default="Maono")
    parser.add_argument("--input-gain", type=float, default=1.0)
    parser.add_argument("--once-seconds", type=float, default=0.0)
    args = parser.parse_args()

    try:
        import numpy as np
        import sherpa_onnx  # type: ignore
        import sounddevice as sd  # type: ignore

        from core.jarvis_voice import _find_input_device, match_wake_aliases, parse_sensevoice_tags
    except Exception as exc:
        _emit({"type": "error", "msg": f"語音子行程載入失敗：{exc}"})
        return 1

    try:
        aliases: List[str] = json.loads(args.aliases_json)
        if not isinstance(aliases, list):
            aliases = ["jarvis", "賈維斯"]
    except Exception:
        aliases = ["jarvis", "賈維斯"]

    try:
        _emit({"type": "status", "msg": "🧠 載入 SenseVoiceSmall (INT8 · CPU 0 VRAM) + Silero VAD..."})
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=args.sensevoice_model,
            tokens=args.sensevoice_tokens,
            num_threads=4,
            use_itn=True,
            language="auto",
            provider="cpu",
        )
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = args.silero_vad
        vad_cfg.silero_vad.threshold = 0.35
        vad_cfg.silero_vad.min_silence_duration = 0.35
        vad_cfg.silero_vad.min_speech_duration = 0.20
        vad_cfg.sample_rate = 16000
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)

        sr = 16000
        win_size = int(vad_cfg.silero_vad.window_size) or 512
        input_dev = _find_input_device(sd, args.device_keyword, args.device_name)
        dev_label = sd.query_devices(input_dev)["name"] if input_dev is not None else "系統預設麥克風"
        gain = float(args.input_gain or 1.0)

        if args.once_seconds and args.once_seconds > 0.0:
            _emit({"type": "status", "msg": f"🎙️ 正在聆聽 ({args.once_seconds:.0f}s)..."})
            frames = sd.rec(
                int(args.once_seconds * sr),
                samplerate=sr,
                channels=1,
                dtype="float32",
                device=input_dev,
            )
            sd.wait()
            audio = np.clip(np.squeeze(frames) * gain, -1.0, 1.0)
            s = recognizer.create_stream()
            s.accept_waveform(sr, audio)
            recognizer.decode_stream(s)
            raw_text = str(s.result.text or "").strip()
            clean_text, emotion = parse_sensevoice_tags(raw_text)
            _emit({"type": "transcript", "text": clean_text, "emotion": emotion, "raw_text": raw_text})
            return 0

        _emit({
            "type": "status",
            "msg": f"🎧 子行程監聽中 [{dev_label}] (0 VRAM)｜喚醒詞：{' / '.join(aliases)}",
        })

        armed_for_command = False
        level_tick = 0
        state_lock = threading.Lock()
        ctl_state: Dict[str, float | bool] = {
            "tts_active": False,
            "tts_ended_at": 0.0,
            "followup_until": 0.0,
            "followup_notified": False,
        }

        def _stdin_loop() -> None:
            for raw_cmd in sys.stdin:
                line = raw_cmd.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cmd_name = str(msg.get("cmd") or "")
                with state_lock:
                    if cmd_name == "tts_state":
                        active = bool(msg.get("active"))
                        was_active = bool(ctl_state["tts_active"])
                        ctl_state["tts_active"] = active
                        if was_active and not active:
                            ctl_state["tts_ended_at"] = time.monotonic()
                    elif cmd_name == "followup":
                        secs = max(0.0, float(msg.get("seconds") or 0.0))
                        ctl_state["followup_until"] = time.monotonic() + secs if secs > 0 else 0.0
                        ctl_state["followup_notified"] = False
                        if secs > 0:
                            _emit({"type": "status", "msg": f"💬 進入 {secs:.0f}s 免喚醒連續對話窗口"})

        threading.Thread(target=_stdin_loop, daemon=True).start()

        with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=win_size, device=input_dev) as stream:
            while True:
                data, _ = stream.read(win_size)
                samples = np.clip(np.squeeze(data).astype(np.float32) * gain, -1.0, 1.0)

                level_tick += 1
                if level_tick % 2 == 0:
                    rms = float(np.sqrt(np.mean(samples ** 2)))
                    _emit({"type": "level", "value": min(1.0, rms * 8.0)})

                now = time.monotonic()
                with state_lock:
                    tts_active = bool(ctl_state["tts_active"])
                    in_echo_guard = tts_active or (now - float(ctl_state["tts_ended_at"]) < _ECHO_COOLDOWN_SEC)
                    followup_until = float(ctl_state["followup_until"])
                    in_followup = now <= followup_until
                    if followup_until > 0.0 and not in_followup and not bool(ctl_state["followup_notified"]):
                        ctl_state["followup_notified"] = True
                        ctl_state["followup_until"] = 0.0
                        _emit({"type": "status", "msg": "💤 連續對話窗口結束，回到喚醒詞待機"})

                vad.accept_waveform(samples)
                while not vad.empty():
                    # Copy samples BEFORE vad.pop() — sherpa-onnx frees the C++ segment on pop().
                    speech_samples = np.array(vad.front.samples, dtype=np.float32)
                    vad.pop()
                    if len(speech_samples) < int(0.20 * sr):
                        continue

                    seg_rms = float(np.sqrt(np.mean(speech_samples ** 2)))
                    if in_echo_guard and seg_rms < _BARGE_IN_MIN_RMS:
                        continue

                    s = recognizer.create_stream()
                    s.accept_waveform(sr, speech_samples)
                    recognizer.decode_stream(s)
                    raw_text = str(s.result.text or "").strip()
                    clean_text, emotion = parse_sensevoice_tags(raw_text)
                    if not clean_text:
                        continue

                    if in_echo_guard:
                        low_clean = clean_text.lower().strip(" ,，。:：!！?？")
                        if low_clean in _BARGE_IN_STOP_WORDS:
                            _emit({"type": "wake"})
                            _emit({"type": "status", "msg": f"🛑 真人插話打斷播報：{clean_text}"})
                            with state_lock:
                                ctl_state["tts_active"] = False
                                ctl_state["followup_until"] = time.monotonic() + 12.0
                                ctl_state["followup_notified"] = False
                            continue
                        rem_barge = match_wake_aliases(clean_text, aliases)
                        if rem_barge is not None or (len(low_clean) >= 2 and seg_rms >= _BARGE_IN_MIN_RMS):
                            _emit({"type": "wake"})
                            out_txt = rem_barge if (rem_barge is not None and rem_barge) else clean_text
                            _emit({"type": "status", "msg": f"⚡ 插話打斷並接聽：{out_txt}"})
                            with state_lock:
                                ctl_state["tts_active"] = False
                                ctl_state["followup_until"] = 0.0
                            _emit({
                                "type": "transcript",
                                "text": out_txt,
                                "emotion": emotion,
                                "raw_text": raw_text,
                            })
                        continue

                    if armed_for_command:
                        armed_for_command = False
                        _emit({
                            "type": "transcript",
                            "text": clean_text,
                            "emotion": emotion,
                            "raw_text": raw_text,
                        })
                        continue

                    rem = match_wake_aliases(clean_text, aliases)
                    if rem is not None:
                        _emit({"type": "wake"})
                        if rem:
                            _emit({
                                "type": "transcript",
                                "text": rem,
                                "emotion": emotion,
                                "raw_text": raw_text,
                            })
                        else:
                            armed_for_command = True
                            _emit({"type": "status", "msg": "🎙️ 已喚醒，請說出指令..."})
                    elif in_followup:
                        with state_lock:
                            ctl_state["followup_until"] = 0.0
                        _emit({
                            "type": "transcript",
                            "text": clean_text,
                            "emotion": emotion,
                            "raw_text": raw_text,
                        })
                    else:
                        _emit({"type": "status", "msg": f"👂 聽見（未含喚醒詞）：{clean_text}"})
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        _emit({"type": "error", "msg": f"語音子行程異常：{exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
