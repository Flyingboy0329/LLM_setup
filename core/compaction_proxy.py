"""Transparent OpenAI & Anthropic AI context compaction proxy for llama.ui / Strata WebUI."""
from __future__ import annotations

import hashlib
import http.client
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB


_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
})


def estimate_text_tokens(text: str) -> int:
    """Estimate token count conservatively for mixed CJK + English text."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 1.1 + other / 3.5))


def _message_text(msg: Any) -> str:
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content or "")


def estimate_messages_tokens(messages: List[Dict[str, Any]], extra_system: Any = None) -> int:
    """Estimate total tokens across a chat messages array (plus optional Anthropic system)."""
    total = 0
    if isinstance(extra_system, str) and extra_system:
        total += estimate_text_tokens(extra_system) + 6
    elif isinstance(extra_system, list):
        total += estimate_text_tokens(_message_text({"content": extra_system})) + 6
    for msg in messages:
        if isinstance(msg, dict):
            total += estimate_text_tokens(_message_text(msg)) + 6
    return total


def _format_messages_for_summary(messages: List[Any]) -> str:
    lines: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").upper()
        text = _message_text(msg).strip()
        if text:
            lines.append(f"[{role}]: {text[:4000]}")
    return "\n\n".join(lines)


def _extract_manual_compact_focus(messages: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """Return (is_manual_compact, optional_focus) if the latest user turn is `/compact ...`."""
    if not messages:
        return False, ""
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return False, ""
    text = _message_text(last).strip()
    if text == "/compact":
        return True, ""
    if text.startswith("/compact "):
        return True, text[len("/compact "):].strip()
    return False, ""


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # Windows SO_REUSEADDR allows silent dual-bind on the same port; disable on win32.
    allow_reuse_address = sys.platform != "win32"


class CompactionProxyServer:
    """Lightweight transparent HTTP proxy that compacts long OpenAI/Anthropic chat histories."""

    def __init__(
        self,
        *,
        listen_host: str = "127.0.0.1",
        listen_port: int = 8080,
        backend_host: str = "127.0.0.1",
        backend_port: int = 18080,
        ctx_size: int = 32768,
        threshold_ratio: float = 0.75,
        keep_recent: int = 4,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.backend_host = backend_host
        self.backend_port = int(backend_port)
        self.ctx_size = max(2048, int(ctx_size))
        self.threshold_ratio = max(0.3, min(0.95, float(threshold_ratio)))
        self.keep_recent = max(2, int(keep_recent))
        self.log_callback = log_callback

        self._summary_cache: Dict[str, str] = {}
        self._cache_lock = threading.Lock()
        self._server: Optional[_ReusableThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _log(self, msg: str) -> None:
        if callable(self.log_callback):
            try:
                self.log_callback(msg)
            except Exception:
                pass

    def _summarize_middle(
        self,
        middle_msgs: List[Dict[str, Any]],
        *,
        model_name: str = "",
        anthropic_mode: bool = False,
        focus: str = "",
        auth_header: Optional[str] = None,
        api_key_header: Optional[str] = None,
    ) -> Optional[str]:
        serialized = json.dumps({"msgs": middle_msgs, "focus": focus}, ensure_ascii=False, sort_keys=True)
        cache_key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        with self._cache_lock:
            if cache_key in self._summary_cache:
                return self._summary_cache[cache_key]

        transcript = _format_messages_for_summary(middle_msgs)
        if not transcript.strip():
            return None

        sys_instruction = (
            "請將以下早期對話精簡壓縮為結構化記憶摘要（條列重點：使用者目標、已確認事實、重要參數/路徑/程式碼決策、未完成事項），"
            "保留所有關鍵細節並盡量精簡，勿加入額外寒暄。"
        )
        if focus:
            sys_instruction += f"\n特別聚焦：{focus}"

        if anthropic_mode:
            endpoint = "/v1/messages"
            req_payload: Dict[str, Any] = {
                "system": sys_instruction,
                "messages": [{"role": "user", "content": transcript}],
                "stream": False,
                "temperature": 0.2,
                "max_tokens": 768,
            }
        else:
            endpoint = "/v1/chat/completions"
            req_payload = {
                "messages": [
                    {"role": "system", "content": sys_instruction},
                    {"role": "user", "content": transcript},
                ],
                "stream": False,
                "temperature": 0.2,
                "max_tokens": 768,
            }
        if model_name:
            req_payload["model"] = model_name

        body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(self.backend_host, self.backend_port, timeout=60)
        try:
            headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
            if auth_header:
                headers["Authorization"] = auth_header
            if anthropic_mode:
                headers["anthropic-version"] = "2023-06-01"
                if api_key_header:
                    headers["x-api-key"] = api_key_header
            conn.request("POST", endpoint, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                return None
            data = json.loads(raw.decode("utf-8", errors="replace"))
            summary = ""
            if anthropic_mode:
                blocks = data.get("content") or []
                summary = "\n".join(
                    b.get("text", "") for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str)
                ).strip()
            else:
                choices = data.get("choices") or []
                if choices:
                    summary = ((choices[0].get("message") or {}).get("content") or "").strip()
            if not summary:
                return None
            with self._cache_lock:
                if len(self._summary_cache) >= 64:
                    self._summary_cache.pop(next(iter(self._summary_cache)))
                self._summary_cache[cache_key] = summary
            return summary
        except Exception:
            return None
        finally:
            conn.close()

    def _build_synthetic_reply(
        self,
        *,
        text: str,
        model_name: str,
        stream: bool,
        anthropic_mode: bool,
    ) -> Tuple[int, str, bytes]:
        if anthropic_mode:
            msg_id = f"msg_{uuid.uuid4().hex[:16]}"
            if stream:
                events = [
                    ("message_start", {"type": "message_start", "message": {"id": msg_id, "type": "message", "role": "assistant", "model": model_name or "local", "content": [], "stop_reason": None}}),
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                sse = "".join(f"event: {ev}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n" for ev, obj in events)
                return 200, "text/event-stream", sse.encode("utf-8")
            payload = {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_name or "local",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
            }
            return 200, "application/json", json.dumps(payload, ensure_ascii=False).encode("utf-8")

        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        if stream:
            chunk1 = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name or "local", "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]}
            chunk2 = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name or "local", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            sse = (
                f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n"
                f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n"
                "data: [DONE]\n\n"
            )
            return 200, "text/event-stream", sse.encode("utf-8")
        payload = {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_name or "local",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        }
        return 200, "application/json", json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def maybe_compact_payload(
        self,
        raw_body: bytes,
        *,
        anthropic_mode: bool = False,
        auth_header: Optional[str] = None,
        api_key_header: Optional[str] = None,
    ) -> Tuple[bytes, Optional[str], Optional[Tuple[int, str, bytes]]]:
        """Inspect chat payload; return (forwarded_body, log_note, optional_direct_response)."""
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            err = json.dumps({"error": "Invalid JSON request body"}).encode("utf-8")
            return raw_body, None, (400, "application/json", err)

        if not isinstance(payload, dict):
            err = json.dumps({"error": "Request body must be a JSON object"}).encode("utf-8")
            return raw_body, None, (400, "application/json", err)

        messages = payload.get("messages")
        if not isinstance(messages, list):
            return raw_body, None, None

        model_name = str(payload.get("model") or "")
        is_stream = bool(payload.get("stream", False))
        manual_compact, focus = _extract_manual_compact_focus(messages)

        if manual_compact:
            prior = messages[:-1]
            if len(prior) < 2:
                reply = self._build_synthetic_reply(
                    text="ℹ️ 目前對話歷史還很短，暫時不需要壓縮。",
                    model_name=model_name,
                    stream=is_stream,
                    anthropic_mode=anthropic_mode,
                )
                return raw_body, None, reply
            before_est = estimate_messages_tokens(prior, payload.get("system") if anthropic_mode else None)
            summary = self._summarize_middle(
                prior,
                model_name=model_name,
                anthropic_mode=anthropic_mode,
                focus=focus,
                auth_header=auth_header,
                api_key_header=api_key_header,
            )
            if not summary:
                reply = self._build_synthetic_reply(
                    text="⚠️ 暫時無法產生對話摘要（後端未回應或內容為空）。",
                    model_name=model_name,
                    stream=is_stream,
                    anthropic_mode=anthropic_mode,
                )
                return raw_body, None, reply
            after_est = estimate_text_tokens(summary)
            note = f"🧠 [Compaction Proxy /compact] 已手動壓縮 {len(prior)} 則歷史（約 {before_est} -> {after_est} tokens）"
            reply_text = (
                f"✅ **已完成手動壓縮（{len(prior)} 則訊息：{before_est} ➔ {after_est} tokens，已寫入快取）**\n\n"
                f"---\n{summary}"
            )
            reply = self._build_synthetic_reply(
                text=reply_text,
                model_name=model_name,
                stream=is_stream,
                anthropic_mode=anthropic_mode,
            )
            return raw_body, note, reply

        if len(messages) <= self.keep_recent + 2:
            return raw_body, None, None

        est_tokens = estimate_messages_tokens(messages, payload.get("system") if anthropic_mode else None)
        threshold = max(1500, int(self.ctx_size * self.threshold_ratio))
        if est_tokens < threshold:
            return raw_body, None, None

        if anthropic_mode:
            if len(messages) <= self.keep_recent + 1:
                return raw_body, None, None
            middle = messages[:-self.keep_recent]
            recent = messages[-self.keep_recent:]
            summary = self._summarize_middle(
                middle,
                model_name=model_name,
                anthropic_mode=True,
                auth_header=auth_header,
                api_key_header=api_key_header,
            )
            if not summary:
                return raw_body, None, None
            existing_sys = payload.get("system")
            summary_block = f"[AI 對話記憶壓縮摘要]\n{summary}"
            if isinstance(existing_sys, str) and existing_sys.strip():
                payload["system"] = f"{existing_sys.strip()}\n\n{summary_block}"
            elif isinstance(existing_sys, list):
                payload["system"] = list(existing_sys) + [{"type": "text", "text": summary_block}]
            else:
                payload["system"] = summary_block
            payload["messages"] = recent
            new_est = estimate_messages_tokens(recent, payload["system"])
        else:
            leading_sys: List[Dict[str, Any]] = []
            idx = 0
            while idx < len(messages) and isinstance(messages[idx], dict) and messages[idx].get("role") == "system":
                leading_sys.append(messages[idx])
                idx += 1
            rest = messages[idx:]
            if len(rest) <= self.keep_recent + 1:
                return raw_body, None, None
            middle = rest[:-self.keep_recent]
            recent = rest[-self.keep_recent:]
            summary = self._summarize_middle(
                middle,
                model_name=model_name,
                anthropic_mode=False,
                auth_header=auth_header,
                api_key_header=api_key_header,
            )
            if not summary:
                return raw_body, None, None
            compacted_messages = (
                leading_sys
                + [{"role": "system", "content": f"[AI 對話記憶壓縮摘要]\n{summary}"}]
                + recent
            )
            payload["messages"] = compacted_messages
            new_est = estimate_messages_tokens(compacted_messages)

        saved = max(0, est_tokens - new_est)
        note = f"🧠 [Compaction Proxy] 已壓縮 {len(middle)} 則早期對話（約 {est_tokens} -> {new_est} tokens，省下 {saved} tokens）"
        return json.dumps(payload, ensure_ascii=False).encode("utf-8"), note, None

    def start(self) -> None:
        if self._server is not None:
            return

        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_error_json(self, status: int, message: str) -> None:
                err = json.dumps({"error": message}, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err)
                    self.wfile.flush()
                except Exception:
                    pass

            def _read_chunked_body(self) -> Tuple[Optional[bytes], Optional[Tuple[int, str]]]:
                chunks = bytearray()
                while True:
                    line = self.rfile.readline(65536)
                    if not line:
                        return None, (400, "Incomplete chunked request body")
                    size_str = line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_str, 16)
                    except ValueError:
                        return None, (400, "Invalid chunk size in Transfer-Encoding: chunked")
                    if chunk_size < 0:
                        return None, (400, "Negative chunk size")
                    if chunk_size == 0:
                        # Consume optional trailing headers until blank line
                        while True:
                            trailer = self.rfile.readline(65536)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        return bytes(chunks), None
                    if len(chunks) + chunk_size > MAX_REQUEST_BODY_BYTES:
                        return None, (413, f"Request body exceeds limit ({MAX_REQUEST_BODY_BYTES} bytes)")
                    data = self.rfile.read(chunk_size)
                    if len(data) < chunk_size:
                        return None, (400, "Truncated chunk data")
                    chunks.extend(data)
                    crlf = self.rfile.readline(4)
                    if crlf not in (b"\r\n", b"\n"):
                        return None, (400, "Malformed chunk terminator")

            def _read_request_body(self) -> Tuple[Optional[bytes], Optional[Tuple[int, str]]]:
                te = str(self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    return self._read_chunked_body()

                cl_raw = self.headers.get("Content-Length")
                if cl_raw is None or str(cl_raw).strip() == "":
                    return b"", None
                try:
                    length = int(str(cl_raw).strip())
                except ValueError:
                    return None, (400, "Invalid Content-Length header")
                if length < 0:
                    return None, (400, "Negative Content-Length header")
                if length > MAX_REQUEST_BODY_BYTES:
                    return None, (413, f"Request body exceeds limit ({MAX_REQUEST_BODY_BYTES} bytes)")
                return (self.rfile.read(length) if length > 0 else b""), None

            def _forward(self) -> None:
                body, read_err = self._read_request_body()
                if read_err is not None:
                    self._send_error_json(read_err[0], read_err[1])
                    return
                assert body is not None

                path_only = self.path.split("?", 1)[0].rstrip("/")
                if self.command == "POST" and path_only in ("/v1/chat/completions", "/v1/messages") and body:
                    is_anthropic = path_only == "/v1/messages"
                    auth_header = self.headers.get("Authorization")
                    api_key_header = self.headers.get("x-api-key")
                    body, note, direct_reply = proxy.maybe_compact_payload(
                        body,
                        anthropic_mode=is_anthropic,
                        auth_header=auth_header,
                        api_key_header=api_key_header,
                    )
                    if note:
                        proxy._log(note)
                    if direct_reply is not None:
                        status, ctype, rbytes = direct_reply
                        self.send_response(status)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(rbytes)))
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(rbytes)
                        self.wfile.flush()
                        return

                fwd_headers: Dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl not in _HOP_BY_HOP_HEADERS:
                        if kl == "origin":
                            fwd_headers[k] = f"http://{proxy.backend_host}:{proxy.backend_port}"
                        else:
                            fwd_headers[k] = v
                fwd_headers["Host"] = f"{proxy.backend_host}:{proxy.backend_port}"
                if body or self.command in ("POST", "PUT", "PATCH"):
                    fwd_headers["Content-Length"] = str(len(body))

                conn = http.client.HTTPConnection(proxy.backend_host, proxy.backend_port, timeout=300)
                headers_sent = False
                try:
                    conn.request(self.command, self.path, body=body if body else None, headers=fwd_headers)
                    resp = conn.getresponse()
                    self.send_response(resp.status, resp.reason)
                    is_stream = False
                    for hk, hv in resp.getheaders():
                        low = hk.lower()
                        if low in ("transfer-encoding", "connection", "keep-alive"):
                            continue
                        if low == "content-type" and "text/event-stream" in hv.lower():
                            is_stream = True
                        self.send_header(hk, hv)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True

                    while True:
                        chunk = resp.readline() if is_stream else resp.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except Exception as exc:
                    if not headers_sent:
                        self._send_error_json(502, f"Compaction proxy backend error: {exc}")
                finally:
                    conn.close()

            def do_GET(self) -> None:
                self._forward()

            def do_POST(self) -> None:
                self._forward()

            def do_PUT(self) -> None:
                self._forward()

            def do_DELETE(self) -> None:
                self._forward()

            def do_OPTIONS(self) -> None:
                self._forward()

            def do_HEAD(self) -> None:
                self._forward()

        self._server = _ReusableThreadingHTTPServer((self.listen_host, self.listen_port), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="ahpan-compaction-proxy",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        srv = self._server
        thr = self._thread
        self._server = None
        self._thread = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if thr is not None and thr.is_alive():
            thr.join(timeout=2.0)
