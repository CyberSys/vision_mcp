"""HTTP client for OpenAI-compatible vision servers and Ollama's native API."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Config
from .images import PreparedImage


class VisionError(Exception):
    """A user-facing error talking to the vision server."""


@dataclass
class VisionReply:
    text: str
    model: str
    elapsed: float
    api_format: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    used_thinking: bool = False
    usage: dict = field(default_factory=dict)


def _error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001
        return (resp.text or "").strip()[:500]
    if isinstance(data, dict):
        for key in ("error", "detail", "message"):
            v = data.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()[:500]
            if isinstance(v, dict):
                for k2 in ("message", "msg", "detail", "type"):
                    if isinstance(v.get(k2), str) and v[k2].strip():
                        return v[k2].strip()[:500]
        return str(data)[:500]
    return str(data)[:500]


def _network_hint(url: str) -> str:
    return (
        f"Could not reach the vision server at {url}. Check that LM Studio's local server (Developer > Start Server) "
        f"or Ollama (ollama serve) is running, and that BASE_URL points at it (e.g. http://127.0.0.1:1234 for LM Studio, "
        f"http://127.0.0.1:11434 for Ollama)."
    )


def _join_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                for key in ("text", "content", "value"):
                    v = p.get(key)
                    if isinstance(v, str) and v:
                        parts.append(v)
                        break
        return "".join(parts)
    return ""


def _first_thinking(msg: dict) -> str:
    for key in ("reasoning_content", "thinking", "reasoning"):
        v = msg.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, list):
            s = _join_content(v)
            if s.strip():
                return s.strip()
    return ""


class VisionClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    # ------------------------------------------------------------------ http
    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "vision_mcp/0.1"}
        if self.cfg.api_key:
            h["Authorization"] = f"Bearer {self.cfg.api_key}"
        return h

    def _timeout(self, timeout: float | None = None) -> httpx.Timeout:
        t = float(timeout if timeout is not None else self.cfg.timeout)
        return httpx.Timeout(t, connect=min(10.0, t))

    def _get_json(self, url: str, timeout: float = 15.0) -> Any:
        try:
            with httpx.Client(timeout=self._timeout(timeout), headers=self._headers(), follow_redirects=True) as client:
                resp = client.get(url)
        except httpx.TimeoutException as exc:
            raise VisionError(f"Timed out contacting {url} (after {timeout:g}s).") from exc
        except httpx.HTTPError as exc:
            raise VisionError(_network_hint(url)) from exc
        if resp.status_code >= 400:
            raise VisionError(f"HTTP {resp.status_code} from {url}: {_error_detail(resp)}")
        try:
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            raise VisionError(f"{url} returned a non-JSON response: {(resp.text or '')[:200]}") from exc

    # ------------------------------------------------------------------ models
    def _models_from(self, fmt: str) -> list[dict]:
        if fmt == "ollama":
            root = self.cfg.base_url[:-3] if self.cfg.base_url.endswith("/v1") else self.cfg.base_url
            if not root.endswith("/api"):
                root += "/api"
            url = root + "/tags"
            data = self._get_json(url)
            out = []
            for m in data.get("models", []) if isinstance(data, dict) else []:
                if not isinstance(m, dict):
                    continue
                det = m.get("details") if isinstance(m.get("details"), dict) else {}
                out.append({
                    "id": m.get("name") or m.get("model"),
                    "family": det.get("family"),
                    "parameter_size": det.get("parameter_size"),
                    "quantization": det.get("quantization_level"),
                    "size_mb": round((m.get("size") or 0) / (1024 * 1024), 1) if m.get("size") else None,
                })
            return out
        from urllib.parse import urlparse
        p = self.cfg.base_url
        u = urlparse(p)
        root = p + "/v1" if u.path in ("", "/") else p
        url = root + "/models"
        data = self._get_json(url)
        out = []
        items = data.get("data", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for m in items:
            if not isinstance(m, dict):
                continue
            out.append({"id": m.get("id") or m.get("name"), "owned_by": m.get("owned_by")})
        return out

    def list_models(self) -> dict:
        primary = self.cfg.resolved_format()
        order = [primary] + [f for f in ("openai", "ollama") if f != primary]
        errors = []
        for fmt in order:
            try:
                models = self._models_from(fmt)
                return {"api_format": fmt, "models": models}
            except VisionError as exc:
                errors.append(f"{fmt}: {exc}")
                if self.cfg.api_format != "auto":
                    break
        raise VisionError("Could not list models. " + " | ".join(errors))

    def status(self) -> dict:
        info = self.cfg.public_dict()
        info["warnings"] = list(self.cfg.warnings)
        try:
            res = self.list_models()
            info["reachable"] = True
            info["detected_api_format"] = res["api_format"]
            ids = [m["id"] for m in res["models"] if m.get("id")]
            info["models"] = ids[:80]
            info["model_count"] = len(ids)
            if self.cfg.model and ids and self.cfg.model not in ids:
                info["model_note"] = f"VISION_MODEL={self.cfg.model!r} is not in the server's model list"
            info["error"] = None
        except VisionError as exc:
            info["reachable"] = False
            info["models"] = []
            info["error"] = str(exc)
        return info

    # ---------------------------------------------------------------- complete
    def _resolve_model(self, model: str | None) -> str:
        m = (model or "").strip() or self.cfg.model
        if not m:
            raise VisionError(
                "No vision model configured: set the VISION_MODEL environment variable (or pass the `model` argument). "
                "Call list_models to see what the server offers."
            )
        return m

    def _build_openai_payload(self, prompt: str, images: list[PreparedImage], system: str, model: str,
                              temperature: float, max_tokens: int, detail: str | None) -> dict:
        content: list[dict] = []
        if prompt:
            content.append({"type": "text", "text": prompt})
        for im in images:
            image_url: dict[str, Any] = {"url": im.data_url}
            if detail and detail in ("low", "high") and detail != "auto":
                image_url["detail"] = detail
            content.append({"type": "image_url", "image_url": image_url})
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content if images else prompt})
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        for k, v in self.cfg.extra_body.items():
            payload[k] = v
        return payload

    def _build_ollama_payload(self, prompt: str, images: list[PreparedImage], system: str, model: str,
                              temperature: float, max_tokens: int) -> dict:
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        user: dict[str, Any] = {"role": "user", "content": prompt or "Describe the image."}
        if images:
            user["images"] = [im.b64 for im in images]
        messages.append(user)
        options = {"temperature": temperature, "num_predict": max_tokens}
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": bool(self.cfg.ollama_think),
            "options": options,
        }
        extra = dict(self.cfg.extra_body)
        if isinstance(extra.get("options"), dict):
            options.update(extra.pop("options"))
        payload.update(extra)
        return payload

    def _parse_openai(self, data: dict, model: str) -> VisionReply:
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            err = data.get("error") if isinstance(data, dict) else None
            raise VisionError(f"Unexpected response from the vision server: {str(err or data)[:400]}")
        ch = choices[0] if isinstance(choices[0], dict) else {}
        msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
        text = _join_content(msg.get("content")).strip()
        used_thinking = False
        if not text:
            th = _first_thinking(msg)
            if th:
                text, used_thinking = th, True
        finish = ch.get("finish_reason")
        if not text:
            raise VisionError(
                "The model returned no text"
                + (f" (finish_reason={finish!r})" if finish else "")
                + ". If it is a reasoning model, increase MAX_TOKENS, lower thinking (EXTRA_BODY_JSON), or use "
                  "Ollama with OLLAMA_THINK=false."
            )
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return VisionReply(
            text=text,
            model=str(data.get("model") or model),
            elapsed=0.0,
            api_format="openai",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            finish_reason=finish,
            used_thinking=used_thinking,
            usage=usage,
        )

    def _parse_ollama(self, data: dict, model: str) -> VisionReply:
        if not isinstance(data, dict):
            raise VisionError(f"Unexpected response from Ollama: {str(data)[:300]}")
        if data.get("error"):
            raise VisionError(f"Ollama error: {data['error']}")
        msg = data.get("message") if isinstance(data.get("message"), dict) else {}
        text = _join_content(msg.get("content")).strip()
        used_thinking = False
        if not text:
            th = _first_thinking(msg)
            if th:
                text, used_thinking = th, True
        if not text:
            raise VisionError(
                "Ollama returned no text (finish_reason=%r). Set OLLAMA_THINK=false, increase MAX_TOKENS, "
                "or make sure the model supports images." % (data.get("done_reason"),)
            )
        pt = data.get("prompt_eval_count")
        ct = data.get("eval_count")
        return VisionReply(
            text=text,
            model=str(data.get("model") or model),
            elapsed=0.0,
            api_format="ollama",
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=(pt + ct) if isinstance(pt, int) and isinstance(ct, int) else None,
            finish_reason=data.get("done_reason"),
            used_thinking=used_thinking,
            usage={"prompt_eval_count": pt, "eval_count": ct},
        )

    def complete(self, prompt: str, images: list[PreparedImage] | None = None, *, system: str | None = None,
                 model: str | None = None, temperature: float | None = None, max_tokens: int | None = None,
                 detail: str = "auto") -> VisionReply:
        images = images or []
        mdl = self._resolve_model(model)
        sys_prompt = self.cfg.system_prompt if system is None else system
        temp = self.cfg.temperature if temperature is None else float(temperature)
        mtok = self.cfg.max_tokens if max_tokens is None else int(max_tokens)
        fmt = self.cfg.resolved_format()
        url = self.cfg.chat_endpoint()
        if fmt == "ollama":
            payload = self._build_ollama_payload(prompt, images, sys_prompt, mdl, temp, mtok)
        else:
            payload = self._build_openai_payload(prompt, images, sys_prompt, mdl, temp, mtok, detail)
        t0 = time.time()
        try:
            with httpx.Client(timeout=self._timeout(), headers=self._headers(), follow_redirects=True) as client:
                resp = client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise VisionError(
                f"Vision server at {url} did not answer within {self.cfg.timeout:g}s (REQUEST_TIMEOUT). "
                "A local model may still be loading the first time; retry or raise REQUEST_TIMEOUT."
            ) from exc
        except httpx.HTTPError as exc:
            raise VisionError(_network_hint(url)) from exc
        elapsed = time.time() - t0
        if resp.status_code >= 400:
            raise VisionError(f"HTTP {resp.status_code} from {url}: {_error_detail(resp)}")
        try:
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise VisionError(f"{url} returned a non-JSON response: {(resp.text or '')[:300]}") from exc
        reply = self._parse_ollama(data, mdl) if fmt == "ollama" else self._parse_openai(data, mdl)
        reply.elapsed = elapsed
        return reply

    # convenience
    def analyze(self, images: list[PreparedImage], prompt: str, **kw) -> VisionReply:
        return self.complete(prompt, images, **kw)
