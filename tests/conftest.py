"""Shared fixtures: a fake OpenAI-compatible + Ollama HTTP server and sample images."""

from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image


class MockState:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.auth_headers: list[str | None] = []
        self.openai_models = ["mock-vl", "other-model"]
        self.ollama_models = [{"name": "mock-ollama-vl", "size": 2_000_000,
                               "details": {"family": "qwen", "parameter_size": "2B", "quantization_level": "Q4"}}]

    @property
    def last(self) -> dict:
        return self.requests[-1]

    @property
    def last_path(self) -> str:
        return self.requests[-1]["path"]


def _make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003
            pass

        def _send(self, code: int, obj) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/v1/models":
                state.auth_headers.append(self.headers.get("Authorization"))
                self._send(200, {"object": "list", "data": [{"id": m, "owned_by": "mock"} for m in state.openai_models]})
            elif self.path == "/api/tags":
                self._send(200, {"models": state.ollama_models})
            elif self.path == "/big.png":
                self._send_bytes(200, b"\x89PNG" + bytes(300 * 1024), "image/png")
            elif self.path == "/image.png":
                im = Image.new("RGB", (64, 48), (200, 30, 30))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                self._send_bytes(200, buf.getvalue(), "image/png")
            else:
                self._send(404, {"error": {"message": "not found: " + self.path}})

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                payload = None
            state.requests.append({"path": self.path, "payload": payload})
            state.auth_headers.append(self.headers.get("Authorization"))
            if self.path == "/v1/chat/completions":
                self._openai(payload)
            elif self.path == "/api/chat":
                self._ollama(payload)
            else:
                self._send(404, {"error": {"message": "no route " + self.path}})

        def _openai(self, payload):
            model = (payload or {}).get("model", "")
            if model == "http-500":
                self._send(500, {"error": {"message": "mock explosion"}})
                return
            if model == "thinking-only":
                self._send(200, {"model": model, "choices": [{"message": {"role": "assistant", "content": "",
                                                                         "reasoning_content": "THOUGHT ANSWER"},
                                                              "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
                return
            if model == "empty":
                self._send(200, {"model": model, "choices": [{"message": {"role": "assistant", "content": ""},
                                                              "finish_reason": "length"}]})
                return
            if model == "list-content":
                self._send(200, {"model": model, "choices": [{"message": {"role": "assistant",
                                                                           "content": [{"type": "text", "text": "PART1 "},
                                                                                       {"type": "text", "text": "PART2"}]},
                                                              "finish_reason": "stop"}]})
                return
            prompt_text = ""
            messages = (payload or {}).get("messages", [])
            user_msgs = [m for m in messages if m.get("role") == "user"] or messages
            c = user_msgs[-1].get("content") if user_msgs else ""
            if isinstance(c, str):
                prompt_text = c
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and p.get("type") == "text":
                        prompt_text += p.get("text", "")
            self._send(200, {
                "model": model,
                "choices": [{"message": {"role": "assistant", "content": "MOCK ANSWER: " + prompt_text[:120]},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            })

        def _ollama(self, payload):
            model = (payload or {}).get("model", "")
            if model == "ollama-err":
                self._send(500, {"error": "boom from ollama"})
                return
            text = (payload or {}).get("messages", [{}])[-1].get("content", "")
            self._send(200, {
                "model": model, "done_reason": "stop",
                "message": {"role": "assistant", "content": "OLLAMA ANSWER: " + text[:80]},
                "prompt_eval_count": 11, "eval_count": 7,
            })

    return Handler


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # noqa: D401
        # clients abort large downloads on purpose (MAX_DOWNLOAD_MB test) - keep test output clean
        import sys
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionAbortedError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


@pytest.fixture()
def mock_server():
    state = MockState()
    httpd = QuietServer(("127.0.0.1", 0), _make_handler(state))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state.base_url = f"http://127.0.0.1:{port}"
    state.port = port
    yield state
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture()
def sample_image(tmp_path):
    im = Image.new("RGB", (200, 100), (20, 200, 20))
    p = tmp_path / "sample.png"
    im.save(p)
    return p


@pytest.fixture()
def sample_image2(tmp_path):
    im = Image.new("RGB", (120, 240), (30, 30, 220))
    p = tmp_path / "sample2.png"
    im.save(p)
    return p


def b64_png(size=(8, 8), color=(255, 0, 0)):
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
