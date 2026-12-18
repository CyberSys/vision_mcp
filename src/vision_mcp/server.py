"""MCP server: image understanding through an OpenAI-compatible or Ollama vision model."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

from mcp.server.mcpserver import MCPServer

from .client import VisionClient, VisionError, VisionReply
from .config import Config
from .images import ImageError, PreparedImage, prepare_image
from .screen import capture_screen as _capture_screen

ANALYZE_PROMPT = (
    "Describe this image accurately and concretely. Cover: the main subject(s) and what is happening; the layout "
    "and composition, with locations (top/bottom/left/right/centre); any visible text (quote it verbatim); colours, "
    "lighting and materials; and any anomalies, defects or artifacts, stating where they are. Do not invent details "
    "you cannot see; if something is unclear or unreadable, say so."
)
OCR_PROMPT = (
    "Transcribe all visible text in this image exactly as written, preserving line breaks and reading order as much "
    "as possible. Put code, terminal output or tables inside code blocks. Mark unreadable parts as [unclear]. "
    "Do not add commentary beyond a brief note about the layout if it matters."
)
QA_PROMPT = (
    "You are inspecting a screenshot (of a game, 3D editor or application) for quality control. Describe concisely:\n"
    "1. What is shown: application/scene/subject, camera view, character/object pose.\n"
    "2. Visible defects and exactly where each one is: stretched, collapsed, exploded or misplaced geometry; "
    "disconnected or floating parts; deformation that looks like wrong bone weights; missing, wrong or plain-grey "
    "textures; black/white/broken patches; clipping; z-fighting; UI errors or overlapping widgets.\n"
    "3. What looks correct.\n"
    "Be specific about locations (top/bottom/left/right, e.g. 'right arm near the shoulder'). Do not invent defects "
    "that are not visible; if you are unsure, say so. Reply in the same language as the focus text if one is given."
)
COMPARE_PROMPT = (
    "Compare the provided images, in order. Explain in detail: what is the same, what is different, and where each "
    "difference is located. If these are before/after, reference/result or A/B images, list the concrete differences "
    "and any remaining defects. Do not invent details that are not visible."
)

server = MCPServer(
    name="vision",
    version="0.1.0",
    instructions=(
        "Image understanding through a vision-language model (local LM Studio / Ollama, or any OpenAI-compatible "
        "endpoint). Use analyze_image / ask_image for one image, analyze_images / compare_images for several, "
        "ocr_image for text, qa_screenshot for game/3D/UI quality checks, capture_screen to grab the screen (and "
        "optionally analyse it), and vision_status / list_models to check the connection. Image arguments accept a "
        "local path, file:// URL, http(s) URL or data: URL; region=[left, top, right, bottom] (fractions 0..1) "
        "crops to a part of the image."
    ),
)


# --------------------------------------------------------------------------- helpers
def _client() -> tuple[Config, VisionClient]:
    cfg = Config.from_env()
    return cfg, VisionClient(cfg)


def _err(exc: Exception) -> str:
    return f"Error: {exc}"


def _format_reply(reply: VisionReply, cfg: Config, images: list[PreparedImage] | None = None,
                  extra: list[str] | None = None) -> str:
    text = reply.text.strip()
    if cfg.include_meta:
        bits = [f"model: {reply.model}"]
        if images:
            imgs = []
            for im in images:
                dims = f"{im.orig_width}×{im.orig_height}"
                if im.cropped or im.resized:
                    dims += f"→{im.width}×{im.height}"
                imgs.append(dims)
            bits.append("image" + ("s" if len(images) > 1 else "") + ": " + ", ".join(imgs))
        bits.append(f"{reply.elapsed:.1f}s")
        tok = reply.total_tokens
        if tok:
            bits.append(f"tokens: {tok}")
        if reply.finish_reason and reply.finish_reason not in ("stop", "STOP", "end_turn", "EOS"):
            bits.append(f"finish: {reply.finish_reason}")
        if reply.used_thinking:
            bits.append("(from reasoning output; content was empty)")
        for e in extra or []:
            bits.append(e)
        text += "\n\n---\nvision_mcp · " + " · ".join(bits)
    return text


def _prepare_list(images: list[str], cfg: Config, region=None, max_side: int = 0) -> list[PreparedImage]:
    if not images:
        raise ImageError("No images given")
    if len(images) > cfg.max_images:
        raise ImageError(f"Too many images ({len(images)}); MAX_IMAGES={cfg.max_images}")
    return [prepare_image(src, cfg, region=region, max_side=max_side) for src in images]


def _run(prompt: str, images: list[str], *, model: str = "", detail: str = "auto", system: Optional[str] = None,
         region: Optional[list[float]] = None, max_tokens: int = 0, temperature: Optional[float] = None,
         extra: list[str] | None = None) -> str:
    try:
        cfg, client = _client()
        prepared = _prepare_list(images, cfg, region=region)
        reply = client.complete(
            prompt, prepared, system=system, model=model or None, detail=detail or "auto",
            max_tokens=(max_tokens if max_tokens and max_tokens > 0 else None),
            temperature=temperature,
        )
        return _format_reply(reply, cfg, prepared, extra=extra)
    except (ImageError, VisionError, ValueError) as exc:
        return _err(exc)
    except Exception as exc:  # noqa: BLE001
        return f"Error: unexpected failure: {type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- tools
@server.tool(structured_output=False)
def vision_status() -> str:
    """Check the vision MCP configuration and connection: BASE_URL, API format/endpoint, model, whether an API key
    is configured, whether the server is reachable and which models it lists. Call this first if requests fail."""
    try:
        cfg, client = _client()
        return json.dumps(client.status(), ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@server.tool(structured_output=False)
def list_models() -> str:
    """List the models the configured vision server offers (useful to pick VISION_MODEL / the `model` argument)."""
    try:
        cfg, client = _client()
        res = client.list_models()
        lines = [f"api_format: {res['api_format']}"]
        for m in res["models"]:
            extra = ", ".join(f"{k}={v}" for k, v in m.items() if k != "id" and v not in (None, ""))
            lines.append(f"- {m.get('id')}" + (f"  ({extra})" if extra else ""))
        if not res["models"]:
            lines.append("(the server returned an empty model list)")
        if cfg.model and cfg.model not in [m.get("id") for m in res["models"]]:
            lines.append(f"\nNote: VISION_MODEL={cfg.model!r} is not in the list.")
        return "\n".join(lines)
    except VisionError as exc:
        return _err(exc)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@server.tool(structured_output=False)
def analyze_image(image: str, prompt: str = "", model: str = "", detail: str = "auto",
                  system: Optional[str] = None, region: Optional[list[float]] = None,
                  max_tokens: int = 0) -> str:
    """Describe and analyse one image with the vision model.

    Args:
        image: Local file path, file:// URL, http(s) URL or data: URL (png/jpg/webp/bmp/gif/tiff).
        prompt: What to analyse or ask. Empty = a general detailed description.
        model: Override VISION_MODEL for this call (empty = configured model).
        detail: "auto", "low" or "high" (OpenAI-compatible servers; ignored by Ollama native).
        system: Optional system prompt (empty string disables the default one).
        region: Optional [left, top, right, bottom] crop as fractions 0..1, e.g. [0.3, 0.05, 0.7, 0.95].
        max_tokens: Optional answer length limit (0 = MAX_TOKENS).
    """
    return _run(prompt.strip() or ANALYZE_PROMPT, [image], model=model, detail=detail, system=system,
                region=region, max_tokens=max_tokens)


@server.tool(structured_output=False)
def ask_image(image: str, question: str, model: str = "", detail: str = "auto",
              system: Optional[str] = None, region: Optional[list[float]] = None,
              max_tokens: int = 0) -> str:
    """Ask a specific question about one image (yes/no, counting, reading a value, identifying a defect, etc.).

    Args:
        image: Local file path, file:// URL, http(s) URL or data: URL.
        question: The question to answer using the image. Answer language follows the question's language.
        model: Override VISION_MODEL for this call.
        detail: "auto", "low" or "high".
        system: Optional system prompt (empty string disables the default one).
        region: Optional [left, top, right, bottom] crop as fractions 0..1.
        max_tokens: Optional answer length limit (0 = MAX_TOKENS).
    """
    if not question.strip():
        return "Error: question is empty"
    return _run(question.strip(), [image], model=model, detail=detail, system=system, region=region,
                max_tokens=max_tokens)


@server.tool(structured_output=False)
def analyze_images(images: list[str], prompt: str = "", model: str = "", detail: str = "auto",
                   system: Optional[str] = None, region: Optional[list[float]] = None,
                   max_tokens: int = 0) -> str:
    """Analyse several images together in one request (e.g. screenshots of the same scene, a set of assets).

    Args:
        images: List of image sources (local paths, URLs or data: URLs); up to MAX_IMAGES (default 6).
        prompt: What to do with the images. Empty = describe each and note similarities/differences.
        model: Override VISION_MODEL for this call.
        detail: "auto", "low" or "high".
        system: Optional system prompt (empty string disables the default one).
        region: Optional [left, top, right, bottom] crop (fractions 0..1) applied to every image.
        max_tokens: Optional answer length limit (0 = MAX_TOKENS).
    """
    if not images:
        return "Error: no images given"
    p = prompt.strip() or ("Describe each image in order (label them Image 1, Image 2, ...), then note the main "
                           "similarities and differences. " + ANALYZE_PROMPT)
    return _run(p, images, model=model, detail=detail, system=system, region=region, max_tokens=max_tokens)


@server.tool(structured_output=False)
def compare_images(images: list[str], question: str = "", model: str = "", detail: str = "auto",
                   region: Optional[list[float]] = None, max_tokens: int = 0) -> str:
    """Compare two or more images (before/after, reference/result, A/B screenshots) and report the differences.

    Args:
        images: At least two image sources, in the order to compare them.
        question: Optional extra focus for the comparison (e.g. "what changed in the character's right hand?").
        model: Override VISION_MODEL for this call.
        detail: "auto", "low" or "high".
        region: Optional [left, top, right, bottom] crop (fractions 0..1) applied to every image.
        max_tokens: Optional answer length limit (0 = MAX_TOKENS).
    """
    if len(images) < 2:
        return "Error: compare_images needs at least two images"
    p = COMPARE_PROMPT + (f"\n\nFocus: {question.strip()}" if question.strip() else "")
    return _run(p, images, model=model, detail=detail, region=region, max_tokens=max_tokens)


@server.tool(structured_output=False)
def ocr_image(image: str, language_hint: str = "", model: str = "", region: Optional[list[float]] = None,
              system: Optional[str] = None) -> str:
    """Extract (transcribe) all visible text from an image, preserving reading order and line breaks.

    Args:
        image: Local file path, file:// URL, http(s) URL or data: URL.
        language_hint: Optional hint, e.g. "Russian", "English", "code".
        model: Override VISION_MODEL for this call.
        region: Optional [left, top, right, bottom] crop as fractions 0..1.
        system: Optional system prompt (empty string disables the default one).
    """
    p = OCR_PROMPT + (f"\nLanguage hint: {language_hint.strip()}." if language_hint.strip() else "")
    return _run(p, [image], model=model, system=system, region=region)


@server.tool(structured_output=False)
def qa_screenshot(image: str, focus: str = "", model: str = "", region: Optional[list[float]] = None,
                  detail: str = "high") -> str:
    """Quality-check a game / 3D editor / UI screenshot: what is shown, visible defects and exactly where they are
    (stretched or exploded geometry, wrong-looking bone weights, texture problems, missing/black areas, UI errors).

    Args:
        image: Local file path, file:// URL, http(s) URL or data: URL of the screenshot.
        focus: Optional focus, e.g. "the character's arms and the weapon in the right hand" (answer follows its language).
        model: Override VISION_MODEL for this call.
        region: Optional [left, top, right, bottom] crop as fractions 0..1 (e.g. zoom into part of a screenshot).
        detail: "auto", "low" or "high".
    """
    p = QA_PROMPT + (f"\nFocus: {focus.strip()}" if focus.strip() else "")
    return _run(p, [image], model=model, detail=detail, region=region)


@server.tool(structured_output=False)
def capture_screen(save_path: str = "", all_screens: bool = False, monitor: int = -1,
                   region: Optional[list[int]] = None, prompt: str = "", model: str = "",
                   detail: str = "auto") -> str:
    """Capture the screen (primary monitor by default) to a PNG and, if `prompt` is given, analyse it right away.

    Args:
        save_path: Where to save the PNG (empty = a timestamped file in the system temp folder under vision_mcp/).
        all_screens: Capture the whole virtual desktop (all monitors).
        monitor: 0-based monitor index to capture (-1 = primary monitor). Windows only for multi-monitor.
        region: Optional [left, top, right, bottom] in screen pixels (virtual-screen coordinates) to crop the capture.
        prompt: If non-empty, run the vision model on the saved screenshot with this prompt and return the analysis
                together with the saved path.
        model: Override VISION_MODEL for the analysis.
        detail: "auto", "low" or "high".
    """
    try:
        info = _capture_screen(save_path=save_path or None, all_screens=all_screens, monitor=monitor, region=region)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)
    if not prompt.strip():
        return json.dumps({"saved": info["path"], "width": info["width"], "height": info["height"],
                           "monitors": info["monitors"]}, ensure_ascii=False, indent=2)
    out = _run(prompt.strip(), [info["path"]], model=model, detail=detail, extra=[f"saved: {info['path']}"])
    return out


@server.tool(structured_output=False)
def analyze_clipboard(prompt: str = "", model: str = "", detail: str = "auto") -> str:
    """Analyse an image currently on the clipboard (a copied screenshot / picture) with the vision model.

    Args:
        prompt: What to analyse or ask. Empty = general description.
        model: Override VISION_MODEL for this call.
        detail: "auto", "low" or "high".
    """
    try:
        from PIL import ImageGrab
    except Exception as exc:  # noqa: BLE001
        return _err(exc)
    try:
        data = ImageGrab.grabclipboard()
    except Exception as exc:  # noqa: BLE001
        return _err(f"Could not read the clipboard: {exc}")
    tmp_dir = Path(tempfile.gettempdir()) / "vision_mcp"
    if data is None:
        return "Error: the clipboard does not contain an image"
    try:
        if isinstance(data, list) and data:
            first = Path(str(data[0]))
            return _run(prompt.strip() or ANALYZE_PROMPT, [str(first)], model=model, detail=detail)
        if hasattr(data, "save"):
            tmp_dir.mkdir(parents=True, exist_ok=True)
            p = tmp_dir / "clipboard.png"
            data.save(p, format="PNG")
            return _run(prompt.strip() or ANALYZE_PROMPT, [str(p)], model=model, detail=detail,
                        extra=[f"clipboard image saved: {p}"])
    except (ImageError, VisionError, ValueError) as exc:
        return _err(exc)
    return "Error: the clipboard does not contain a readable image"


# --------------------------------------------------------------------------- entry point
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="vision-mcp", description="MCP server for image understanding via a vision model")
    ap.add_argument("--transport", default=os.environ.get("MCP_TRANSPORT", "stdio"),
                    choices=["stdio", "sse", "streamable-http"])
    ap.add_argument("--host", default=os.environ.get("MCP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MCP_PORT", "8765") or 8765))
    args = ap.parse_args(argv)
    cfg = Config.from_env()
    # stderr only: stdout is the MCP stdio channel
    print(f"[vision_mcp] {cfg.resolved_format()} | base_url={cfg.base_url} | model={cfg.model or '(VISION_MODEL not set)'} "
          f"| api_key={'set' if cfg.api_key else 'not set'} | transport={args.transport}", file=sys.stderr, flush=True)
    for w in cfg.warnings:
        print(f"[vision_mcp] warning: {w}", file=sys.stderr, flush=True)
    if args.transport == "stdio":
        server.run(transport="stdio")
    elif args.transport == "sse":
        server.run(transport="sse", host=args.host, port=args.port)
    else:
        server.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
