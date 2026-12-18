import json
import sys

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

EXPECTED_TOOLS = {
    "vision_status", "list_models", "analyze_image", "ask_image", "analyze_images", "compare_images",
    "ocr_image", "qa_screenshot", "capture_screen", "analyze_clipboard",
}


def _env(mock_server, **extra):
    env = {
        "BASE_URL": mock_server.base_url,
        "API_KEY": "",
        "VISION_MODEL": "mock-vl",
        "API_FORMAT": "openai",
        "REQUEST_TIMEOUT": "30",
    }
    env.update(extra)
    return env


async def _call(env, tool, arguments=None):
    params = StdioServerParameters(command=sys.executable, args=["-m", "vision_mcp"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await session.call_tool(tool, arguments or {})


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


def _sent_prompt(mock_server) -> str:
    """The text part of the last user message the mock server received."""
    content = mock_server.last["payload"]["messages"][-1]["content"]
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


@pytest.mark.asyncio
async def test_mcp_stdio_tools_and_analysis(mock_server, sample_image, sample_image2):
    params = StdioServerParameters(command=sys.executable, args=["-m", "vision_mcp"], env=_env(mock_server))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            assert EXPECTED_TOOLS <= names, names
            for t in tools.tools:
                assert t.description, f"tool {t.name} has no description"

            res = await session.call_tool("vision_status", {})
            st = json.loads(_text(res))
            assert st["reachable"] is True and st["model"] == "mock-vl" and st["api_format"] == "openai"
            assert st["models"] == ["mock-vl", "other-model"]

            res = await session.call_tool("list_models", {})
            assert "mock-vl" in _text(res) and "other-model" in _text(res)

            res = await session.call_tool("analyze_image", {"image": str(sample_image), "prompt": "hello there"})
            txt = _text(res)
            assert "MOCK ANSWER: hello there" in txt
            assert "model: mock-vl" in txt and "image: 200×100" in txt and "tokens: 120" in txt

            res = await session.call_tool("analyze_image", {"image": str(sample_image)})
            assert "Describe this image accurately" in _sent_prompt(mock_server)

            res = await session.call_tool("analyze_image", {"image": str(sample_image), "prompt": "zoom",
                                                             "region": [0.0, 0.0, 0.5, 0.5]})
            assert "200×100→100×50" in _text(res)

            res = await session.call_tool("ask_image", {"image": str(sample_image), "question": "Which colour?"})
            assert "MOCK ANSWER: Which colour?" in _text(res)
            res = await session.call_tool("ask_image", {"image": str(sample_image), "question": "  "})
            assert _text(res).startswith("Error: question is empty")

            res = await session.call_tool("analyze_images", {"images": [str(sample_image), str(sample_image2)], "prompt": "both"})
            assert "MOCK ANSWER: both" in _text(res)
            payload = mock_server.last["payload"]
            imgs = [p for p in payload["messages"][-1]["content"] if p.get("type") == "image_url"]
            assert len(imgs) == 2

            res = await session.call_tool("compare_images", {"images": [str(sample_image), str(sample_image2)],
                                                             "question": "what changed?"})
            prompt_sent = _sent_prompt(mock_server)
            assert "Compare the provided images" in prompt_sent and "Focus: what changed?" in prompt_sent
            assert "MOCK ANSWER: Compare the provided images" in _text(res)
            res = await session.call_tool("compare_images", {"images": [str(sample_image)]})
            assert _text(res).startswith("Error: compare_images needs at least two images")

            res = await session.call_tool("ocr_image", {"image": str(sample_image), "language_hint": "Russian"})
            prompt_sent = _sent_prompt(mock_server)
            assert "Transcribe all visible text" in prompt_sent and "Language hint: Russian" in prompt_sent
            res = await session.call_tool("qa_screenshot", {"image": str(sample_image), "focus": "the right arm"})
            prompt_sent = _sent_prompt(mock_server)
            assert "quality control" in prompt_sent and "Focus: the right arm" in prompt_sent

            res = await session.call_tool("analyze_image", {"image": "C:/nope/missing.png", "prompt": "x"})
            assert _text(res).startswith("Error:") and "not found" in _text(res)

            res = await session.call_tool("analyze_image", {"image": str(sample_image), "prompt": "x", "model": "thinking-only"})
            assert "THOUGHT ANSWER" in _text(res) and "reasoning output" in _text(res)


@pytest.mark.asyncio
async def test_mcp_stdio_ollama_and_no_meta(mock_server, sample_image):
    env = _env(mock_server, BASE_URL=f"http://127.0.0.1:{mock_server.port}", API_FORMAT="ollama",
               VISION_MODEL="mock-ollama-vl", INCLUDE_META="false")
    res = await _call(env, "analyze_image", {"image": str(sample_image), "prompt": "hi"})
    txt = _text(res)
    assert txt.startswith("OLLAMA ANSWER: hi") and "---" not in txt and "vision_mcp" not in txt
    assert mock_server.last_path == "/api/chat"


@pytest.mark.asyncio
async def test_mcp_stdio_capture_screen(mock_server, tmp_path):
    env = _env(mock_server)
    out = tmp_path / "shot.png"
    try:
        res = await _call(env, "capture_screen", {"save_path": str(out)})
        txt = _text(res)
    except Exception as exc:  # headless CI without a desktop
        pytest.skip(f"screen capture unavailable: {exc}")
        return
    if txt.startswith("Error:"):
        pytest.skip(f"screen capture unavailable: {txt}")
        return
    data = json.loads(txt)
    assert data["saved"] == str(out.resolve()) and out.is_file()
    assert data["width"] > 0 and data["height"] > 0
    # capture + analyse in one call
    res = await _call(env, "capture_screen", {"save_path": str(tmp_path / "shot2.png"), "prompt": "what is on screen?"})
    assert "MOCK ANSWER: what is on screen?" in _text(res)
    assert "saved:" in _text(res)
