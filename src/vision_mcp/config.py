"""Configuration for vision_mcp, read from environment variables (see .env.example / README)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlparse

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise vision assistant. Look carefully at the images you are given and answer the request "
    "accurately and concretely. State where things are (top/bottom/left/right/centre, regions). Quote visible "
    "text verbatim when it matters. Never invent details you cannot see; if something is unclear, say so."
)


def load_dotenv_file(path: str | None = None) -> None:
    """Load KEY=VALUE lines from a .env file (project root by default) without overriding real env vars."""
    candidates = [path] if path else [
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"),
        os.path.join(os.getcwd(), ".env"),
    ]
    for p in candidates:
        if not p or not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    if line.startswith("export "):
                        line = line[7:].strip()
                    key, _, val = line.partition("=")
                    key, val = key.strip(), val.strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1]
                    if key and key not in os.environ:
                        os.environ[key] = val
        except OSError:
            pass


def normalize_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return u
    if "://" not in u:
        u = "http://" + u
    return u.rstrip("/")


def _raw(env: Mapping[str, str], name: str) -> str | None:
    v = env.get(name)
    return v.strip() if v is not None else None


def _env_str(env: Mapping[str, str], name: str, default: str = "") -> str:
    v = _raw(env, name)
    return default if v is None else v


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    v = _raw(env, name)
    if not v:
        return default
    try:
        return int(float(v))
    except ValueError:
        return default


def _env_float(env: Mapping[str, str], name: str, default: float, warnings: list[str] | None = None) -> float:
    v = _raw(env, name)
    if not v:
        return default
    try:
        return float(v)
    except ValueError:
        if warnings is not None:
            warnings.append(f"{name}={v!r} is not a number; using {default}")
        return default


def _env_int_w(env: Mapping[str, str], name: str, default: int, warnings: list[str] | None = None) -> int:
    v = _raw(env, name)
    if not v:
        return default
    try:
        return int(float(v))
    except ValueError:
        if warnings is not None:
            warnings.append(f"{name}={v!r} is not a number; using {default}")
        return default


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    v = _raw(env, name)
    if v is None or v == "":
        return default
    return v.lower() in ("1", "true", "yes", "on", "y")


@dataclass
class Config:
    base_url: str = "http://127.0.0.1:11434"
    api_key: str = ""
    model: str = ""
    api_format: str = "auto"  # auto | openai | ollama
    temperature: float = 0.2
    max_tokens: int = 1200
    timeout: float = 180.0
    max_image_side: int = 1280
    image_format: str = "jpeg"
    jpeg_quality: int = 88
    max_images: int = 6
    max_download_mb: float = 25.0
    allow_urls: bool = True
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    extra_body: dict = field(default_factory=dict)
    ollama_think: bool = False
    include_meta: bool = True
    api_key_source: str | None = None  # name of the environment variable the key came from (never the key)
    warnings: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ env
    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Config":
        if env is None:
            load_dotenv_file()
        e: Mapping[str, str] = os.environ if env is None else env
        warnings: list[str] = []
        extra: dict = {}
        raw_extra = _raw(e, "EXTRA_BODY_JSON")
        if raw_extra:
            try:
                parsed = json.loads(raw_extra)
                if isinstance(parsed, dict):
                    extra = parsed
                else:
                    warnings.append("EXTRA_BODY_JSON must be a JSON object; ignored")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"EXTRA_BODY_JSON is not valid JSON ({exc}); ignored")
        sp = e.get("SYSTEM_PROMPT")
        system_prompt = DEFAULT_SYSTEM_PROMPT if sp is None else sp.strip()
        fmt = (_env_str(e, "API_FORMAT", "auto") or "auto").lower()
        if fmt not in ("auto", "openai", "ollama"):
            warnings.append(f"Unknown API_FORMAT={fmt!r}; using auto")
            fmt = "auto"
        img_fmt = (_env_str(e, "IMAGE_FORMAT", "jpeg") or "jpeg").lower()
        if img_fmt == "jpg":
            img_fmt = "jpeg"
        if img_fmt not in ("jpeg", "png"):
            warnings.append(f"Unknown IMAGE_FORMAT={img_fmt!r}; using jpeg")
            img_fmt = "jpeg"
        temperature = _env_float(e, "TEMPERATURE", 0.2, warnings)
        max_tokens = _env_int_w(e, "MAX_TOKENS", 1200, warnings)
        timeout = _env_float(e, "REQUEST_TIMEOUT", 180.0, warnings)
        max_image_side = _env_int_w(e, "MAX_IMAGE_SIDE", 1280, warnings)
        jpeg_quality = _env_int_w(e, "JPEG_QUALITY", 88, warnings)
        max_images = _env_int_w(e, "MAX_IMAGES", 6, warnings)
        max_download_mb = _env_float(e, "MAX_DOWNLOAD_MB", 25.0, warnings)
        # API key: API_KEY wins; otherwise fall back to common provider variables (LM Studio, etc.)
        api_key = _env_str(e, "API_KEY", "")
        api_key_source = "API_KEY" if api_key else None
        if not api_key:
            for var in ("LMSTUDIO_API_KEY", "LMSTODIO_API_KEY", "LM_API_TOKEN", "OPENAI_API_KEY"):
                v = _env_str(e, var, "")
                if v:
                    api_key, api_key_source = v, var
                    break
        return cls(
            base_url=normalize_url(_env_str(e, "BASE_URL", "http://127.0.0.1:11434") or "http://127.0.0.1:11434"),
            api_key=api_key,
            api_key_source=api_key_source,
            model=_env_str(e, "VISION_MODEL", ""),
            api_format=fmt,
            temperature=temperature,
            max_tokens=max(1, max_tokens),
            timeout=max(1.0, timeout),
            max_image_side=max(0, max_image_side),
            image_format=img_fmt,
            jpeg_quality=min(100, max(1, jpeg_quality)),
            max_images=max(1, max_images),
            max_download_mb=max(0.1, max_download_mb),
            allow_urls=_env_bool(e, "ALLOW_URLS", True),
            system_prompt=system_prompt,
            extra_body=extra,
            ollama_think=_env_bool(e, "OLLAMA_THINK", False),
            include_meta=_env_bool(e, "INCLUDE_META", True),
            warnings=warnings,
        )

    # -------------------------------------------------------------- endpoints
    def resolved_format(self) -> str:
        """'openai' or 'ollama'."""
        if self.api_format in ("openai", "ollama"):
            return self.api_format
        try:
            p = urlparse(self.base_url)
            host = (p.hostname or "").lower()
            if p.port == 11434 or "ollama" in host:
                return "ollama"
        except Exception:  # noqa: BLE001
            pass
        return "openai"

    def _ollama_root(self) -> str:
        u = self.base_url
        if u.endswith("/v1"):
            u = u[:-3]
        if not u.endswith("/api"):
            u += "/api"
        return u

    def _openai_root(self) -> str:
        u = self.base_url
        p = urlparse(u)
        if p.path in ("", "/"):
            u += "/v1"
        return u

    def chat_endpoint(self) -> str:
        if self.resolved_format() == "ollama":
            return self._ollama_root() + "/chat"
        return self._openai_root() + "/chat/completions"

    def models_endpoint(self) -> str:
        if self.resolved_format() == "ollama":
            return self._ollama_root() + "/tags"
        return self._openai_root() + "/models"

    def public_dict(self) -> dict:
        """Config summary safe to show (no API key)."""
        return {
            "base_url": self.base_url,
            "api_format": self.resolved_format(),
            "chat_endpoint": self.chat_endpoint(),
            "models_endpoint": self.models_endpoint(),
            "model": self.model or None,
            "api_key_configured": bool(self.api_key),
            "api_key_source": self.api_key_source,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_s": self.timeout,
            "max_image_side": self.max_image_side,
            "image_format": self.image_format,
            "max_images": self.max_images,
            "allow_urls": self.allow_urls,
            "ollama_think": self.ollama_think,
            "extra_body_keys": sorted(self.extra_body.keys()),
        }
