"""Local HTTP servers for isolated attobot evals: MockTelegramServer and MeteredLLMProxy."""
import http.server
import json
import pathlib
import secrets
import socketserver
import threading
import time
import urllib.parse

import requests


def _estimate_tokens(obj):
    try:
        raw = json.dumps(obj, ensure_ascii=False)
    except Exception:
        raw = str(obj)
    return max(1, len(raw) // 4)


class _QuietThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockTelegramServer:
    """In-process Telegram Bot API mock that serves getUpdates and logs outbound messages."""

    def __init__(self, log_path=None, chat_id="1001", token=None):
        self.chat_id = str(chat_id)
        self.token = token or f"eval-{secrets.token_hex(12)}"
        self.log_path = pathlib.Path(log_path) if log_path else None
        self._lock = threading.Lock()
        self._updates = []
        self._next_update_id = 1
        self._next_msg_id = 1
        self.sent_messages = []
        self._server = None
        self._thread = None

    @property
    def base_url(self):
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self):
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send_json(self, code, payload):
                body = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _handle_get_updates(self, offset, timeout):
                wait_s = min(float(timeout), 0.5)
                deadline = time.time() + wait_s
                while True:
                    with parent._lock:
                        ready = [u for u in parent._updates if u["update_id"] >= offset]
                    if ready or time.time() >= deadline:
                        self._send_json(200, {"ok": True, "result": ready})
                        return
                    time.sleep(0.05)

            def _check_token(self, path):
                return path.startswith(f"/bot{parent.token}/")

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                if not self._check_token(parsed.path):
                    self._send_json(401, {"ok": False, "description": "Unauthorized"})
                    return
                if parsed.path.endswith("/getUpdates"):
                    qs = urllib.parse.parse_qs(parsed.query)
                    offset = int(qs.get("offset", ["0"])[0])
                    timeout = int(qs.get("timeout", ["1"])[0])
                    self._handle_get_updates(offset, timeout)
                    return
                self._send_json(200, {"ok": True, "result": []})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                ctype = self.headers.get("Content-Type") or ""
                parsed = urllib.parse.urlparse(self.path)
                if not self._check_token(parsed.path):
                    self._send_json(401, {"ok": False, "description": "Unauthorized"})
                    return
                if parsed.path.endswith("/getUpdates"):
                    offset = 0
                    timeout = 1
                    if "application/x-www-form-urlencoded" in ctype:
                        form = urllib.parse.parse_qs(raw.decode("utf-8", errors="replace"))
                        offset = int((form.get("offset") or ["0"])[0])
                        timeout = int((form.get("timeout") or ["1"])[0])
                    elif "application/json" in ctype:
                        try:
                            data = json.loads(raw.decode("utf-8", errors="replace"))
                            offset = int(data.get("offset") or 0)
                            timeout = int(data.get("timeout") or 1)
                        except ValueError:
                            pass
                    self._handle_get_updates(offset, timeout)
                    return

                endpoint = parsed.path.rsplit("/", 1)[-1]
                if endpoint not in ("sendMessage", "sendDocument", "sendPhoto", "sendVideo", "sendVoice", "sendAudio"):
                    # Acknowledge non-message endpoints (e.g. setMessageReaction) without counting them as outbound messages
                    self._send_json(200, {"ok": True, "result": True})
                    return
                text = ""
                caption = ""
                if "application/x-www-form-urlencoded" in ctype:
                    form = urllib.parse.parse_qs(raw.decode("utf-8", errors="replace"))
                    text = (form.get("text") or [""])[0]
                    caption = (form.get("caption") or [""])[0]
                elif "application/json" in ctype:
                    try:
                        data = json.loads(raw.decode("utf-8", errors="replace"))
                        text = str(data.get("text") or "")
                        caption = str(data.get("caption") or "")
                    except ValueError:
                        pass
                else:
                    # multipart/form-data (e.g. sendDocument)
                    decoded = raw.decode("utf-8", errors="replace")
                    caption = decoded[:300]

                endpoint = self.path.rsplit("/", 1)[-1]
                body_text = text or caption
                rec = {
                    "ts": time.time(),
                    "endpoint": endpoint,
                    "text": body_text,
                    "is_subc_mirror": "[trigger subconscious-" in body_text,
                    "is_escalation": "[trigger escalate-" in body_text,
                }
                with parent._lock:
                    msg_id = parent._next_msg_id
                    parent._next_msg_id += 1
                    rec["message_id"] = msg_id
                    parent.sent_messages.append(rec)
                    if parent.log_path:
                        parent.log_path.parent.mkdir(parents=True, exist_ok=True)
                        with parent.log_path.open("a") as f:
                            f.write(json.dumps(rec) + "\n")
                self._send_json(200, {"ok": True, "result": {"message_id": msg_id}})

        self._server = _QuietThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="mock-telegram")
        self._thread.start()
        return self

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def inject_user_message(self, text):
        with self._lock:
            uid = self._next_update_id
            self._next_update_id += 1
            msg_id = self._next_msg_id
            self._next_msg_id += 1
            self._updates.append({
                "update_id": uid,
                "message": {
                    "message_id": msg_id,
                    "chat": {"id": int(self.chat_id)},
                    "text": text,
                },
            })
            return msg_id

    def snapshot_sent(self):
        with self._lock:
            return list(self.sent_messages)


class MeteredLLMProxy:
    """OpenAI-compatible proxy that meters primary vs subconscious LLM calls.

    Routes:
      POST /primary/v1/chat/completions
      POST /subconscious/v1/chat/completions

    Supports live upstream forwarding (e.g. DeepSeek) or a deterministic mock_handler.
    """

    def __init__(
        self,
        mode="mock",
        upstream_base="https://api.deepseek.com/v1",
        api_key="",
        model_override="",
        mock_handler=None,
        log_path=None,
    ):
        self.mode = mode
        self.upstream_base = upstream_base.rstrip("/")
        self.api_key = api_key
        self.model_override = model_override
        self.mock_handler = mock_handler
        self.log_path = pathlib.Path(log_path) if log_path else None
        self.proxy_token = f"proxy-{secrets.token_hex(16)}"
        self._lock = threading.Lock()
        self.calls = []
        self._role_counts = {"primary": 0, "subconscious": 0}
        self._server = None
        self._thread = None

    def base_url_for(self, role):
        host, port = self._server.server_address
        return f"http://{host}:{port}/{role}/v1"

    def start(self):
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send_json(self, code, payload):
                body = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def do_POST(self):
                auth = self.headers.get("Authorization") or ""
                if auth != f"Bearer {parent.proxy_token}":
                    self._send_json(401, {"error": {"message": "Unauthorized"}})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    req_body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    self._send_json(400, {"error": "invalid json"})
                    return

                parts = [p for p in self.path.split("/") if p]
                role = parts[0] if parts and parts[0] in ("primary", "subconscious") else "primary"
                with parent._lock:
                    call_idx = parent._role_counts[role]
                    parent._role_counts[role] += 1

                t0 = time.time()
                status = 200
                if parent.mode == "mock":
                    try:
                        resp_msg = parent.mock_handler(
                            role=role,
                            messages=req_body.get("messages") or [],
                            tools=req_body.get("tools"),
                            call_idx=call_idx,
                        )
                        prompt_tok = _estimate_tokens(req_body.get("messages") or [])
                        comp_tok = _estimate_tokens(resp_msg)
                        resp_body = {
                            "id": f"mock-{role}-{call_idx}",
                            "object": "chat.completion",
                            "model": req_body.get("model") or "mock-model",
                            "choices": [{"index": 0, "message": resp_msg, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": prompt_tok,
                                "completion_tokens": comp_tok,
                                "total_tokens": prompt_tok + comp_tok,
                            },
                        }
                    except Exception as exc:
                        status = 500
                        resp_body = {"error": {"message": f"mock handler error: {exc}"}}
                else:
                    fwd = dict(req_body)
                    if parent.model_override:
                        fwd["model"] = parent.model_override
                    # DeepSeek chat endpoints reject empty/unsupported reasoning_effort
                    if not fwd.get("reasoning_effort"):
                        fwd.pop("reasoning_effort", None)
                    try:
                        r = requests.post(
                            f"{parent.upstream_base}/chat/completions",
                            headers={"Authorization": f"Bearer {parent.api_key}"},
                            json=fwd,
                            timeout=300,
                        )
                        status = r.status_code
                        try:
                            resp_body = r.json()
                        except ValueError:
                            resp_body = {"error": {"message": r.text[:500]}}
                    except Exception as exc:
                        status = 502
                        resp_body = {"error": {"message": str(exc)}}

                elapsed = time.time() - t0
                usage = resp_body.get("usage") if isinstance(resp_body, dict) else None
                if isinstance(usage, dict) and usage.get("total_tokens") is not None:
                    p_tok = int(usage.get("prompt_tokens") or 0)
                    c_tok = int(usage.get("completion_tokens") or 0)
                    t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
                else:
                    p_tok = _estimate_tokens(req_body.get("messages") or [])
                    c_tok = _estimate_tokens(resp_body)
                    t_tok = p_tok + c_tok

                tool_names = []
                if isinstance(resp_body, dict) and resp_body.get("choices"):
                    msg = resp_body["choices"][0].get("message") or {}
                    for tc in msg.get("tool_calls") or []:
                        fn = (tc.get("function") or {}).get("name")
                        if fn:
                            tool_names.append(fn)

                rec = {
                    "ts": t0,
                    "role": role,
                    "call_idx": call_idx,
                    "status": status,
                    "latency_s": round(elapsed, 3),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                    "tool_calls": tool_names,
                }
                with parent._lock:
                    parent.calls.append(rec)
                    if parent.log_path:
                        parent.log_path.parent.mkdir(parents=True, exist_ok=True)
                        with parent.log_path.open("a") as f:
                            f.write(json.dumps(rec) + "\n")

                self._send_json(status, resp_body)

        self._server = _QuietThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="metered-llm-proxy")
        self._thread.start()
        return self

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def snapshot_calls(self):
        with self._lock:
            return list(self.calls)

    def summarize(self):
        calls = self.snapshot_calls()
        out = {}
        for role in ("primary", "subconscious"):
            rc = [c for c in calls if c["role"] == role]
            out[role] = {
                "calls": len(rc),
                "prompt_tokens": sum(c["prompt_tokens"] for c in rc),
                "completion_tokens": sum(c["completion_tokens"] for c in rc),
                "total_tokens": sum(c["total_tokens"] for c in rc),
                "tool_calls": sum(len(c["tool_calls"]) for c in rc),
                "errors": sum(1 for c in rc if c["status"] >= 400),
            }
        out["total_tokens"] = out["primary"]["total_tokens"] + out["subconscious"]["total_tokens"]
        return out
