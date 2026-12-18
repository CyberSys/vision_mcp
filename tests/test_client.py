import pytest

from vision_mcp.client import VisionClient, VisionError
from vision_mcp.config import Config
from vision_mcp.images import prepare_image


def _cfg(mock_server, **kw):
    base = dict(base_url=mock_server.base_url, model="mock-vl", api_key="", api_format="openai", timeout=30.0)
    base.update(kw)
    return Config(**base)


def test_openai_complete_payload(mock_server, sample_image):
    cfg = _cfg(mock_server)
    client = VisionClient(cfg)
    img = prepare_image(str(sample_image), cfg)
    reply = client.complete("What is this?", [img])
    assert reply.text.startswith("MOCK ANSWER: What is this?")
    assert reply.api_format == "openai" and reply.total_tokens == 120
    assert reply.finish_reason == "stop" and reply.used_thinking is False
    assert mock_server.last_path == "/v1/chat/completions"
    p = mock_server.last["payload"]
    assert p["model"] == "mock-vl" and p["stream"] is False and p["max_tokens"] == 1200
    assert p["messages"][0]["role"] == "system" and "vision assistant" in p["messages"][0]["content"]
    user = p["messages"][1]["content"]
    assert user[0] == {"type": "text", "text": "What is this?"}
    assert user[1]["type"] == "image_url"
    assert user[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "detail" not in user[1]["image_url"]
    assert mock_server.auth_headers[-1] is None


def test_openai_options(mock_server, sample_image):
    cfg = _cfg(mock_server, api_key="secret", system_prompt="SYS", extra_body={"seed": 1}, temperature=0.7, max_tokens=333)
    client = VisionClient(cfg)
    img = prepare_image(str(sample_image), cfg)
    client.complete("q", [img], detail="high")
    p = mock_server.last["payload"]
    assert p["seed"] == 1 and p["temperature"] == 0.7 and p["max_tokens"] == 333
    assert p["messages"][0] == {"role": "system", "content": "SYS"}
    assert mock_server.auth_headers[-1] == "Bearer secret"
    assert p["messages"][1]["content"][1]["image_url"]["detail"] == "high"
    # system="" disables it, text-only request has a plain string content
    client.complete("q2", [], system="")
    p = mock_server.last["payload"]
    assert len(p["messages"]) == 1 and p["messages"][0]["content"] == "q2"


def test_openai_special_responses(mock_server, sample_image):
    cfg = _cfg(mock_server)
    client = VisionClient(cfg)
    img = prepare_image(str(sample_image), cfg)
    r = client.complete("q", [img], model="thinking-only")
    assert r.text == "THOUGHT ANSWER" and r.used_thinking is True
    r = client.complete("q", [img], model="list-content")
    assert r.text == "PART1 PART2"
    with pytest.raises(VisionError, match="no text"):
        client.complete("q", [img], model="empty")
    with pytest.raises(VisionError, match="HTTP 500"):
        client.complete("q", [img], model="http-500")
    with pytest.raises(VisionError, match="mock explosion"):
        client.complete("q", [img], model="http-500")


def test_openai_errors_no_model_and_unreachable(sample_image):
    cfg = Config(base_url="http://127.0.0.1:1", model="", api_format="openai", timeout=3.0)
    client = VisionClient(cfg)
    with pytest.raises(VisionError, match="VISION_MODEL"):
        client.complete("q", [])
    cfg2 = Config(base_url="http://127.0.0.1:1", model="m", api_format="openai", timeout=3.0)
    with pytest.raises(VisionError, match="Could not reach the vision server"):
        VisionClient(cfg2).complete("q", [])


def test_list_models_and_status(mock_server, sample_image):
    client = VisionClient(_cfg(mock_server))
    res = client.list_models()
    assert res["api_format"] == "openai"
    assert [m["id"] for m in res["models"]] == ["mock-vl", "other-model"]
    st = client.status()
    assert st["reachable"] is True and st["model_count"] == 2 and st["error"] is None
    assert "secret" not in str(st) and "model_note" not in st
    st2 = VisionClient(_cfg(mock_server, model="not-there", api_key="k")).status()
    assert st2["api_key_configured"] is True and "not in the server" in st2["model_note"]
    st3 = VisionClient(_cfg(mock_server, base_url="http://127.0.0.1:1")).status()
    assert st3["reachable"] is False and st3["error"]


def test_ollama_native(mock_server, sample_image):
    cfg = _cfg(mock_server, base_url=f"http://127.0.0.1:{mock_server.port}", api_format="ollama", model="mock-ollama-vl")
    client = VisionClient(cfg)
    img = prepare_image(str(sample_image), cfg)
    reply = client.complete("describe", [img])
    assert mock_server.last_path == "/api/chat"
    p = mock_server.last["payload"]
    assert p["model"] == "mock-ollama-vl" and p["stream"] is False and p["think"] is False
    assert p["options"]["num_predict"] == 1200 and p["options"]["temperature"] == 0.2
    user = p["messages"][-1]
    assert user["images"] == [img.b64] and user["content"] == "describe"
    assert reply.text.startswith("OLLAMA ANSWER: describe") and reply.api_format == "ollama"
    assert reply.total_tokens == 18 and reply.finish_reason == "stop"
    res = client.list_models()
    assert res["api_format"] == "ollama" and res["models"][0]["id"] == "mock-ollama-vl"
    st = client.status()
    assert st["detected_api_format"] == "ollama" and st["models"] == ["mock-ollama-vl"]
    with pytest.raises(VisionError, match="boom from ollama"):
        client.complete("q", [img], model="ollama-err")


def test_ollama_extra_options_merge(mock_server):
    cfg = _cfg(mock_server, base_url=f"http://127.0.0.1:{mock_server.port}", api_format="ollama",
               model="mock-ollama-vl", extra_body={"options": {"seed": 7}, "keep_alive": "5m"})
    VisionClient(cfg).complete("q", [])
    p = mock_server.last["payload"]
    assert p["options"]["seed"] == 7 and p["options"]["num_predict"] == 1200
    assert p["keep_alive"] == "5m"
