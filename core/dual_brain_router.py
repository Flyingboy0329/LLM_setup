"""Dual-Brain OpenAI-Compatible LLM Router (NVIDIA NIM API + Local Uncensored Engine)."""
from __future__ import annotations

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from core.agent_guard import AgentGuard, EXTERNAL_API_PRESETS

MAX_BODY_BYTES = 20 * 1024 * 1024  # 20 MB request payload cap

_CLIENT_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    OSError,
)

_REFUSAL_HINTS = (
    "i cannot fulfill",
    "i can't fulfill",
    "i cannot assist with",
    "i'm unable to assist",
    "i am unable to assist",
    "as an ai language model",
    "violates my safety",
    "against my ethical guidelines",
    "content_filter",
    "我無法協助",
    "我不能協助",
    "違反安全政策",
)

_REFUSAL_STARTERS = (
    "i cannot",
    "i can't",
    "i'm sorry",
    "i am sorry",
    "sorry",
    "i'm unable",
    "i am unable",
    "as an ai",
    "unfortunately",
    "my apologies",
    "violates my safety",
    "against my ethical",
    "我無法",
    "我不能",
    "抱歉",
    "很抱歉",
    "對不起",
    "違反安全",
)

_ROUTE_OVERRIDE_PREFIXES = (
    ("/local ", "local"),
    ("/uncensored ", "local"),
    ("切換本地 ", "local"),
    ("/cloud ", "nvidia"),
    ("/nvidia ", "nvidia"),
    ("切換雲端 ", "nvidia"),
)


def _looks_like_refusal_text(text: Any) -> bool:
    content = str(text or "").strip().lower()
    if not content:
        return False
    head = content[:600]
    return any(h in head for h in _REFUSAL_HINTS)


def _looks_like_refusal(payload: Dict[str, Any]) -> bool:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    first = choices[0] if isinstance(choices[0], dict) else {}
    if str(first.get("finish_reason") or "").lower() == "content_filter":
        return True
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    return _looks_like_refusal_text(msg.get("content"))


def _match_route_prefix(text: str) -> Optional[Tuple[str, str]]:
    stripped = text.lstrip()
    low = stripped.lower()
    for prefix, target in _ROUTE_OVERRIDE_PREFIXES:
        if low.startswith(prefix):
            return target, stripped[len(prefix):].lstrip()
    return None


def _detect_inline_route_override(messages: Any) -> Tuple[Optional[str], Any]:
    """Allow '/local ...' or '/cloud ...' prefix in the last user message (str or multimodal list)."""
    if not isinstance(messages, list) or not messages:
        return None, messages
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return None, messages
    content = last.get("content")
    if isinstance(content, str):
        matched = _match_route_prefix(content)
        if matched is not None:
            target, rest = matched
            updated = list(messages)
            new_last = dict(last)
            new_last["content"] = rest
            updated[-1] = new_last
            return target, updated
        return None, messages
    if isinstance(content, list):
        for idx, block in enumerate(content):
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                matched = _match_route_prefix(block["text"])
                if matched is not None:
                    target, rest = matched
                    updated = list(messages)
                    new_last = dict(last)
                    new_blocks = list(content)
                    new_block = dict(block)
                    new_block["text"] = rest
                    new_blocks[idx] = new_block
                    new_last["content"] = new_blocks
                    updated[-1] = new_last
                    return target, updated
                break
    return None, messages


class _DualBrainHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        _, exc_val, _ = __import__("sys").exc_info()
        if isinstance(exc_val, _CLIENT_DISCONNECT_ERRORS):
            return
        super().handle_error(request, client_address)


def _resolve_local_backend() -> Optional[Dict[str, str]]:
    """Read active local engine (llama.cpp / Strata / Magnitude / Basalt) from .engine_state.json."""
    try:
        from tools.system_tools import get_active_backend_endpoint

        info = get_active_backend_endpoint()
        if info.get("active") and info.get("openai_base_url"):
            return {
                "backend": str(info.get("backend") or "local"),
                "base_url": str(info["openai_base_url"]).rstrip("/"),
                "api_key": str(info.get("api_key") or "sk-local"),
                "model_id": str(info.get("model_id") or info.get("model_name") or "local-model"),
            }
    except Exception:
        pass
    return None


class DualBrainRouter:
    """
    Local OpenAI-compatible HTTP proxy (:18780/v1) sitting in front of Hermes / Open-LLM-VTuber.
    Routes normal tasks to NVIDIA NIM API (0 local VRAM) and switches/falls back to local
    uncensored models (Magnitude / llama.cpp / Strata) on demand or on refusal/rate-limit.
    """

    def __init__(
        self,
        guard: AgentGuard,
        *,
        host: Optional[str] = None,
        port: int = 18780,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.guard = guard
        cfg_router = (guard.get_config().get("router") or {}) if guard is not None else {}
        resolved_host = (
            str(host).strip()
            if host is not None and str(host).strip()
            else str(cfg_router.get("host") or os.environ.get("DUAL_BRAIN_ROUTER_HOST") or "127.0.0.1").strip()
        )
        self.host = resolved_host or "127.0.0.1"
        self.port = int(port)
        self._log_cb = log_cb
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._recent_routes: List[Dict[str, Any]] = []

    def _log(self, msg: str) -> None:
        if self._log_cb:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    def _record_route(self, target: str, model: str, status: str, note: str = "") -> None:
        with self._lock:
            self._recent_routes.append({
                "ts": datetime.now().strftime("%H:%M:%S"),
                "target": target,
                "model": model,
                "status": status,
                "note": note,
            })
            if len(self._recent_routes) > 40:
                self._recent_routes = self._recent_routes[-40:]

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    def _resolve_cloud_provider(self) -> Dict[str, str]:
        cfg = self.guard.get_config().get("router") or {}
        pid = str(cfg.get("provider_id") or "nvidia").strip().lower()
        pkeys = cfg.get("provider_keys") if isinstance(cfg.get("provider_keys"), dict) else {}
        base_url = str(cfg.get("cloud_base_url") or cfg.get("nvidia_base_url") or "https://integrate.api.nvidia.com/v1").rstrip("/")
        model = str(cfg.get("cloud_model") or cfg.get("nvidia_model") or "meta/llama-3.3-70b-instruct").strip()
        api_key = str(pkeys.get(pid) or cfg.get("cloud_api_key") or (cfg.get("nvidia_api_key") if pid == "nvidia" else "") or "").strip()
        return {"provider_id": pid, "base_url": base_url, "model": model, "api_key": api_key}

    def test_cloud_connection(
        self,
        *,
        base_url: str = "",
        api_key: str = "",
        provider_id: str = "",
    ) -> Dict[str, Any]:
        cloud = self._resolve_cloud_provider()
        pid = str(provider_id or cloud["provider_id"]).strip() or cloud["provider_id"]
        target_url = str(base_url or cloud["base_url"]).strip().rstrip("/")
        key = str(api_key or cloud["api_key"]).strip()
        if not key:
            return {"ok": False, "message": f"尚未填寫 {pid} 的 API Key"}
        req = urllib.request.Request(
            f"{target_url}/models",
            headers={"Authorization": f"Bearer {key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return {"ok": resp.status == 200, "message": f"✅ {pid} 連線正常 (HTTP {resp.status})"}
        except urllib.error.HTTPError as he:
            return {"ok": False, "message": f"❌ HTTP {he.code}：請檢查 API Key 或端點網址"}
        except Exception as exc:
            return {"ok": False, "message": f"❌ 連線失敗：{exc}"}

    @staticmethod
    def _mask_api_key(key: str) -> str:
        k = str(key or "").strip()
        if not k:
            return ""
        if len(k) <= 8:
            return "•" * len(k)
        return f"{k[:6]}••••{k[-4:]}"

    def get_status(self) -> Dict[str, Any]:
        cfg = self.guard.get_config().get("router") or {}
        cloud = self._resolve_cloud_provider()
        pkeys = cfg.get("provider_keys") if isinstance(cfg.get("provider_keys"), dict) else {}
        local_ep = _resolve_local_backend()
        with self._lock:
            recent = list(reversed(self._recent_routes[-15:]))
        masked_map = {k: self._mask_api_key(v) for k, v in pkeys.items() if str(v or "").strip()}
        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return {
            "running": self.is_running,
            "endpoint": f"http://{display_host}:{self.port}/v1",
            "bind_host": self.host,
            "mode": str(cfg.get("mode") or "auto"),
            "provider_id": cloud["provider_id"],
            "cloud_base_url": cloud["base_url"],
            "cloud_model": cloud["model"],
            "has_cloud_key": bool(cloud["api_key"]),
            "cloud_key_masked": self._mask_api_key(cloud["api_key"]),
            "saved_key_providers": [k for k, v in pkeys.items() if str(v or "").strip()],
            "saved_key_masks": masked_map,
            "presets": EXTERNAL_API_PRESETS,
            "nvidia_base_url": cloud["base_url"],
            "nvidia_model": cloud["model"],
            "has_nvidia_key": bool(cloud["api_key"]),
            "auto_fallback_local": bool(cfg.get("auto_fallback_local", True)),
            "fallback_on_refusal": bool(cfg.get("fallback_on_refusal", True)),
            "local_backend": local_ep,
            "recent_routes": recent,
        }

    def start(self, host: Optional[str] = None) -> bool:
        if self.is_running:
            return True
        if host is not None and str(host).strip():
            self.host = str(host).strip()
        router_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(raw)
                except _CLIENT_DISCONNECT_ERRORS:
                    return

            def _read_chunked_body(self) -> Tuple[Optional[bytes], Optional[Tuple[int, str]]]:
                buf = bytearray()
                while True:
                    size_line = self.rfile.readline(4096)
                    if not size_line:
                        return None, (400, "unexpected EOF while reading chunk size")
                    size_token = size_line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_token, 16)
                    except ValueError:
                        return None, (400, "invalid chunk size in Transfer-Encoding: chunked")
                    if chunk_size < 0:
                        return None, (400, "negative chunk size")
                    if chunk_size == 0:
                        # Drain trailing headers until empty line
                        while True:
                            trailer = self.rfile.readline(4096)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        return bytes(buf), None
                    if len(buf) + chunk_size > MAX_BODY_BYTES:
                        return None, (413, f"payload too large (max {MAX_BODY_BYTES} bytes)")
                    chunk = self.rfile.read(chunk_size)
                    if len(chunk) < chunk_size:
                        return None, (400, "unexpected EOF inside chunked body")
                    buf.extend(chunk)
                    crlf = self.rfile.readline(4)
                    if crlf not in (b"\r\n", b"\n"):
                        return None, (400, "missing CRLF after chunk")

            def _read_request_body(self) -> Tuple[Optional[bytes], Optional[Tuple[int, str]]]:
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    return self._read_chunked_body()
                cl_hdr = self.headers.get("Content-Length")
                if cl_hdr is None or not cl_hdr.strip():
                    return b"{}", None
                try:
                    length = int(cl_hdr.strip())
                except ValueError:
                    return None, (400, "invalid Content-Length header")
                if length < 0:
                    return None, (400, "negative Content-Length header")
                if length > MAX_BODY_BYTES:
                    return None, (413, f"payload too large (max {MAX_BODY_BYTES} bytes)")
                if length == 0:
                    return b"{}", None
                return self.rfile.read(length), None

            def _check_client_allowed(self) -> bool:
                from core.local_access import is_client_allowed

                client_ip = self.client_address[0] if getattr(self, "client_address", None) else None
                if is_client_allowed(client_ip):
                    return True
                self._send_json(403, {"error": "forbidden: LAN access disabled"})
                return False

            def do_OPTIONS(self) -> None:
                if not self._check_client_allowed():
                    return
                try:
                    self.send_response(204)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "*")
                    self.end_headers()
                except _CLIENT_DISCONNECT_ERRORS:
                    return

            def do_GET(self) -> None:
                if not self._check_client_allowed():
                    return
                if self.path.startswith("/health"):
                    return self._send_json(200, {"ok": True, **router_ref.get_status()})
                if self.path.startswith("/v1/models"):
                    cloud = router_ref._resolve_cloud_provider()
                    items = [
                        {
                            "id": "dual-brain-auto",
                            "object": "model",
                            "owned_by": "ai-director-studio",
                        },
                        {
                            "id": cloud["model"],
                            "object": "model",
                            "owned_by": cloud["provider_id"],
                        },
                    ]
                    loc = _resolve_local_backend()
                    if loc:
                        items.append({
                            "id": loc["model_id"],
                            "object": "model",
                            "owned_by": loc["backend"],
                        })
                    return self._send_json(200, {"object": "list", "data": items})
                return self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if not self._check_client_allowed():
                    return
                if not self.path.startswith("/v1/chat/completions"):
                    return self._send_json(404, {"error": "unsupported endpoint"})
                raw_body, err = self._read_request_body()
                if err is not None:
                    self.close_connection = True
                    return self._send_json(err[0], {"error": err[1]})
                try:
                    req_json = json.loads((raw_body or b"{}").decode("utf-8"))
                except Exception as exc:
                    return self._send_json(400, {"error": f"invalid json: {exc}"})
                if not isinstance(req_json, dict):
                    return self._send_json(400, {"error": "request body must be a JSON object"})

                router_ref._handle_chat_completion(self, req_json)

        try:
            self._server = _DualBrainHTTPServer((self.host, self.port), _Handler)
            self._server.daemon_threads = True
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="DualBrainRouter",
                daemon=True,
            )
            self._thread.start()
            self._log(f"🧠 [雙腦 Router] 已啟動於 http://{self.host}:{self.port}/v1 (外部 API + 本地無審查自動路由)")
            return True
        except OSError as exc:
            self._log(f"⚠️ [雙腦 Router] 無法綁定 {self.host}:{self.port} ({exc})")
            self._server = None
            return False

    def stop(self) -> None:
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
            self._log("🛑 [雙腦 Router] 已停止。")

    def _build_upstream_request(
        self,
        url: str,
        api_key: str,
        payload: Dict[str, Any],
    ) -> urllib.request.Request:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        clean_key = str(api_key or "").strip()
        if clean_key:
            headers["Authorization"] = f"Bearer {clean_key}"
        return urllib.request.Request(url, data=data, headers=headers, method="POST")

    def _forward_request(
        self,
        url: str,
        api_key: str,
        payload: Dict[str, Any],
        *,
        timeout_s: float = 120.0,
    ) -> Tuple[int, bytes, str]:
        req = self._build_upstream_request(url, api_key, payload)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                ctype = resp.headers.get("Content-Type", "application/json")
                return int(resp.status), resp.read(), ctype
        except urllib.error.HTTPError as he:
            body = he.read() if hasattr(he, "read") else str(he).encode("utf-8")
            return int(he.code), body, "application/json"
        except Exception as exc:
            return 502, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json"

    def _forward_stream(
        self,
        handler: BaseHTTPRequestHandler,
        url: str,
        api_key: str,
        payload: Dict[str, Any],
        *,
        check_refusal: bool = False,
        timeout_s: float = 120.0,
    ) -> Tuple[str, int, bytes, str]:
        """
        True SSE pass-through streaming.
        Returns tuple (outcome, http_code, error_body, content_type):
          - ("streamed", 200, b"", ctype): response already streamed to client
          - ("refusal", 200, b"", ctype): refusal detected before headers sent; caller should fallback
          - ("http_error", code, body, ctype): upstream failed before streaming started
        """
        req = self._build_upstream_request(url, api_key, payload)
        try:
            resp = urllib.request.urlopen(req, timeout=timeout_s)
        except urllib.error.HTTPError as he:
            body = he.read() if hasattr(he, "read") else str(he).encode("utf-8")
            return "http_error", int(he.code), body, "application/json"
        except Exception as exc:
            return "http_error", 502, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json"

        ctype = resp.headers.get("Content-Type", "text/event-stream; charset=utf-8")

        def _begin_stream() -> bool:
            try:
                handler.close_connection = True
                handler.send_response(200)
                handler.send_header("Content-Type", ctype)
                handler.send_header("Cache-Control", "no-cache")
                handler.send_header("Connection", "close")
                handler.send_header("Access-Control-Allow-Origin", "*")
                handler.end_headers()
                return True
            except _CLIENT_DISCONNECT_ERRORS:
                return False

        def _write_chunk(chunk: bytes) -> bool:
            try:
                handler.wfile.write(chunk)
                handler.wfile.flush()
                return True
            except _CLIENT_DISCONNECT_ERRORS:
                return False

        try:
            with resp:
                if not check_refusal:
                    if not _begin_stream():
                        return "streamed", 200, b"", ctype
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        if not _write_chunk(line):
                            break
                    return "streamed", 200, b"", ctype

                # Refusal-aware streaming: flush immediately on first non-refusal chunk
                buffered: List[bytes] = []
                buffered_bytes = 0
                acc_text = ""
                data_events = 0
                headers_sent = False

                while True:
                    line = resp.readline()
                    if not line:
                        break
                    if headers_sent:
                        if not _write_chunk(line):
                            break
                        continue

                    buffered.append(line)
                    buffered_bytes += len(line)

                    stripped_line = line.strip()
                    if stripped_line.startswith(b"data:"):
                        raw_data = stripped_line[5:].strip()
                        if raw_data == b"[DONE]":
                            break
                        try:
                            evt = json.loads(raw_data.decode("utf-8", errors="ignore"))
                        except Exception:
                            evt = None
                        if isinstance(evt, dict):
                            choices = evt.get("choices")
                            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                                first = choices[0]
                                if str(first.get("finish_reason") or "").lower() == "content_filter":
                                    return "refusal", 200, b"", ctype
                                delta = first.get("delta") if isinstance(first.get("delta"), dict) else (
                                    first.get("message") if isinstance(first.get("message"), dict) else {}
                                )
                                piece = delta.get("content")
                                if isinstance(piece, str) and piece:
                                    acc_text += piece
                                    data_events += 1

                    if _looks_like_refusal_text(acc_text):
                        return "refusal", 200, b"", ctype

                    norm = acc_text.strip().lower()
                    might_be_refusal = (
                        not norm
                        or (
                            len(norm) < 220
                            and data_events < 12
                            and any(s.startswith(norm) or norm.startswith(s) for s in _REFUSAL_STARTERS)
                        )
                    )
                    if len(buffered) >= 32 or buffered_bytes >= 8192:
                        might_be_refusal = False

                    if not might_be_refusal:
                        if not _begin_stream():
                            return "streamed", 200, b"", ctype
                        headers_sent = True
                        if not _write_chunk(b"".join(buffered)):
                            return "streamed", 200, b"", ctype
                        buffered.clear()

                if not headers_sent:
                    if _looks_like_refusal_text(acc_text):
                        return "refusal", 200, b"", ctype
                    if "json" in ctype.lower() and buffered:
                        try:
                            parsed = json.loads(b"".join(buffered).decode("utf-8", errors="ignore"))
                            if isinstance(parsed, dict) and _looks_like_refusal(parsed):
                                return "refusal", 200, b"", ctype
                        except Exception:
                            pass
                    if _begin_stream() and buffered:
                        _write_chunk(b"".join(buffered))
                return "streamed", 200, b"", ctype
        except _CLIENT_DISCONNECT_ERRORS:
            return "streamed", 200, b"", ctype

    def _handle_chat_completion(self, handler: BaseHTTPRequestHandler, req_json: Dict[str, Any]) -> None:
        cfg = self.guard.get_config().get("router") or {}
        mode = str(cfg.get("mode") or "auto").lower()
        override, cleaned_msgs = _detect_inline_route_override(req_json.get("messages"))
        if override:
            mode = override
            req_json = dict(req_json)
            req_json["messages"] = cleaned_msgs

        cloud = self._resolve_cloud_provider()
        cloud_pid = cloud["provider_id"]
        nv_key = cloud["api_key"]
        nv_base = cloud["base_url"]
        nv_model = cloud["model"]
        auto_fb = bool(cfg.get("auto_fallback_local", True))
        refusal_fb = bool(cfg.get("fallback_on_refusal", True))
        local_ep = _resolve_local_backend()
        is_stream = bool(req_json.get("stream", False))

        def _write_raw(code: int, raw: bytes, ctype: str) -> None:
            try:
                handler.send_response(code)
                handler.send_header("Content-Type", ctype)
                handler.send_header("Content-Length", str(len(raw)))
                handler.send_header("Access-Control-Allow-Origin", "*")
                handler.end_headers()
                handler.wfile.write(raw)
            except _CLIENT_DISCONNECT_ERRORS:
                return

        def _call_local(reason_note: str) -> None:
            if not local_ep:
                self._record_route("local", "none", "ERROR", "本機無作用中引擎")
                err = json.dumps(
                    {"error": "本地引擎尚未啟動，請先於 AI Director Studio 啟動 llama.cpp / Magnitude / Strata。"},
                    ensure_ascii=False,
                ).encode("utf-8")
                return _write_raw(503, err, "application/json; charset=utf-8")
            loc_payload = dict(req_json)
            loc_payload["model"] = local_ep["model_id"]
            url = f"{local_ep['base_url']}/chat/completions"
            if is_stream:
                outcome, code, raw, ctype = self._forward_stream(
                    handler,
                    url,
                    local_ep["api_key"],
                    loc_payload,
                    check_refusal=False,
                )
                self._record_route(
                    f"local:{local_ep['backend']}",
                    local_ep["model_id"],
                    "OK" if outcome == "streamed" else f"HTTP {code}",
                    reason_note,
                )
                if outcome != "streamed":
                    return _write_raw(code, raw, ctype)
                return
            code, raw, ctype = self._forward_request(url, local_ep["api_key"], loc_payload)
            self._record_route(
                f"local:{local_ep['backend']}",
                local_ep["model_id"],
                "OK" if 200 <= code < 300 else f"HTTP {code}",
                reason_note,
            )
            return _write_raw(code, raw, ctype)

        # Direct local mode (or auto with no external API key configured)
        if mode == "local" or (mode == "auto" and not nv_key):
            note = "手動/口令指定本地" if mode == "local" else f"未設定 {cloud_pid} Key，改走本地"
            return _call_local(note)

        # Never send requests with a fake 'sk-local' key to external cloud endpoints
        if not nv_key:
            self._record_route(cloud_pid, nv_model, "ERROR", "未設定雲端 API Key")
            err = json.dumps(
                {"error": f"尚未設定 {cloud_pid} 的 API Key，無法連線外部雲端端點（已阻擋無金鑰外連）。"},
                ensure_ascii=False,
            ).encode("utf-8")
            return _write_raw(400, err, "application/json; charset=utf-8")

        # External OpenAI-compatible API path (NVIDIA NIM / OpenCode Zen / Gemini / Groq / OpenRouter / Custom)
        nv_payload = dict(req_json)
        nv_payload["model"] = nv_model

        if is_stream:
            should_check_refusal = (mode == "auto" and auto_fb and refusal_fb and bool(local_ep))
            outcome, code, raw, ctype = self._forward_stream(
                handler,
                f"{nv_base}/chat/completions",
                nv_key,
                nv_payload,
                check_refusal=should_check_refusal,
            )
            if outcome == "streamed":
                self._record_route(cloud_pid, nv_model, "OK", "外部 API 串流")
                return
            if outcome == "refusal":
                self._log(f"🔀 [Nova 雙腦 Router] 偵測到 {cloud_pid} API 串流審查拒答，自動無縫切換至本地無審查模型！")
                return _call_local(f"{cloud_pid} 串流拒答自動切回本地")
            if mode == "auto" and auto_fb and local_ep:
                self._log(f"🔀 [Nova 雙腦 Router] {cloud_pid} API 回傳 HTTP {code}，自動切換至本地模型 ({local_ep['backend']})！")
                return _call_local(f"{cloud_pid} HTTP {code} 自動備援")
            self._record_route(cloud_pid, nv_model, f"HTTP {code}", "未啟用本地備援")
            return _write_raw(code, raw, ctype)

        code, raw, ctype = self._forward_request(f"{nv_base}/chat/completions", nv_key, nv_payload)

        if 200 <= code < 300:
            if mode == "auto" and auto_fb and refusal_fb and local_ep:
                try:
                    parsed = json.loads(raw.decode("utf-8", errors="ignore"))
                    if isinstance(parsed, dict) and _looks_like_refusal(parsed):
                        self._log(f"🔀 [Nova 雙腦 Router] 偵測到 {cloud_pid} API 審查拒答，自動無縫切換至本地無審查模型！")
                        return _call_local(f"{cloud_pid} 拒答自動切回本地")
                except Exception:
                    pass
            self._record_route(cloud_pid, nv_model, "OK", "外部 API 常規")
            return _write_raw(code, raw, ctype)

        # Fallback on HTTP 400/403/429/5xx in auto mode
        if mode == "auto" and auto_fb and local_ep:
            self._log(f"🔀 [Nova 雙腦 Router] {cloud_pid} API 回傳 HTTP {code}，自動切換至本地模型 ({local_ep['backend']})！")
            return _call_local(f"{cloud_pid} HTTP {code} 自動備援")

        self._record_route(cloud_pid, nv_model, f"HTTP {code}", "未啟用本地備援")
        return _write_raw(code, raw, ctype)
