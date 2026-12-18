from vision_mcp.config import Config, normalize_url


def test_normalize_url():
    assert normalize_url("127.0.0.1:1234") == "http://127.0.0.1:1234"
    assert normalize_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert normalize_url("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1"


def test_endpoints_openai_lmstudio():
    cfg = Config(base_url="http://127.0.0.1:1234", api_format="auto")
    assert cfg.resolved_format() == "openai"
    assert cfg.chat_endpoint() == "http://127.0.0.1:1234/v1/chat/completions"
    assert cfg.models_endpoint() == "http://127.0.0.1:1234/v1/models"


def test_endpoints_openai_with_v1_and_cloud():
    cfg = Config(base_url="http://127.0.0.1:1234/v1")
    assert cfg.chat_endpoint() == "http://127.0.0.1:1234/v1/chat/completions"
    cfg = Config(base_url="https://openrouter.ai/api/v1")
    assert cfg.chat_endpoint() == "https://openrouter.ai/api/v1/chat/completions"
    cfg = Config(base_url="http://localhost:11434/v1", api_format="openai")
    assert cfg.chat_endpoint() == "http://localhost:11434/v1/chat/completions"


def test_endpoints_ollama_auto():
    cfg = Config(base_url="http://127.0.0.1:11434", api_format="auto")
    assert cfg.resolved_format() == "ollama"
    assert cfg.chat_endpoint() == "http://127.0.0.1:11434/api/chat"
    assert cfg.models_endpoint() == "http://127.0.0.1:11434/api/tags"
    # with /v1 still resolves to the native API when forced / detected
    cfg = Config(base_url="http://127.0.0.1:11434/v1", api_format="ollama")
    assert cfg.chat_endpoint() == "http://127.0.0.1:11434/api/chat"
    cfg = Config(base_url="http://my-ollama.lan:8080")
    assert cfg.resolved_format() == "ollama"
    assert cfg.chat_endpoint() == "http://my-ollama.lan:8080/api/chat"


def test_from_env_parsing():
    env = {
        "BASE_URL": "127.0.0.1:1234/",
        "API_KEY": "secret",
        "VISION_MODEL": "qwen/qwen3-vl-4b",
        "API_FORMAT": "openai",
        "TEMPERATURE": "0.5",
        "MAX_TOKENS": "2000",
        "REQUEST_TIMEOUT": "60",
        "MAX_IMAGE_SIDE": "800",
        "IMAGE_FORMAT": "jpg",
        "JPEG_QUALITY": "90",
        "MAX_IMAGES": "3",
        "ALLOW_URLS": "false",
        "OLLAMA_THINK": "true",
        "INCLUDE_META": "false",
        "EXTRA_BODY_JSON": '{"reasoning_effort": "none"}',
        "SYSTEM_PROMPT": "",
    }
    cfg = Config.from_env(env)
    assert cfg.base_url == "http://127.0.0.1:1234"
    assert cfg.api_key == "secret"
    assert cfg.model == "qwen/qwen3-vl-4b"
    assert cfg.api_format == "openai"
    assert cfg.temperature == 0.5 and cfg.max_tokens == 2000 and cfg.timeout == 60
    assert cfg.max_image_side == 800 and cfg.image_format == "jpeg" and cfg.jpeg_quality == 90
    assert cfg.max_images == 3 and cfg.allow_urls is False and cfg.ollama_think is True and cfg.include_meta is False
    assert cfg.extra_body == {"reasoning_effort": "none"}
    assert cfg.system_prompt == ""
    assert not cfg.warnings


def test_from_env_bad_values_warn_and_fall_back():
    env = {
        "TEMPERATURE": "hot",
        "MAX_TOKENS": "lots",
        "EXTRA_BODY_JSON": "[1, 2]",
        "API_FORMAT": "weird",
        "IMAGE_FORMAT": "bmp",
        "SYSTEM_PROMPT": "Be brief.",
    }
    cfg = Config.from_env(env)
    assert cfg.temperature == 0.2 and cfg.max_tokens == 1200
    assert cfg.extra_body == {}
    assert cfg.api_format == "auto"
    assert cfg.image_format == "jpeg"
    assert cfg.system_prompt == "Be brief."
    assert len(cfg.warnings) == 5


def test_public_dict_hides_key():
    cfg = Config(base_url="http://127.0.0.1:1234", api_key="secret", model="m")
    d = cfg.public_dict()
    assert d["api_key_configured"] is True
    assert "secret" not in str(d)
    assert d["chat_endpoint"].endswith("/v1/chat/completions")


def test_dotenv_file_loading(tmp_path, monkeypatch):
    from vision_mcp.config import load_dotenv_file
    env_file = tmp_path / ".env"
    env_file.write_text('BASE_URL=127.0.0.1:1234\nVISION_MODEL="some/model"\n# comment\n', encoding="utf-8")
    monkeypatch.delenv("BASE_URL", raising=False)
    monkeypatch.delenv("VISION_MODEL", raising=False)
    load_dotenv_file(str(env_file))
    assert __import__("os").environ["BASE_URL"] == "127.0.0.1:1234"
    assert __import__("os").environ["VISION_MODEL"] == "some/model"
    cfg = Config.from_env()
    assert cfg.base_url == "http://127.0.0.1:1234" and cfg.model == "some/model"


def test_api_key_fallbacks(monkeypatch):
    for var in ("API_KEY", "LMSTUDIO_API_KEY", "LMSTODIO_API_KEY", "LM_API_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    cfg = Config.from_env({})
    assert cfg.api_key == "" and cfg.api_key_source is None
    cfg = Config.from_env({"LMSTUDIO_API_KEY": "lm-key"})
    assert cfg.api_key == "lm-key" and cfg.api_key_source == "LMSTUDIO_API_KEY"
    assert cfg.public_dict()["api_key_configured"] is True
    assert "lm-key" not in str(cfg.public_dict())
    # API_KEY wins over the fallbacks
    cfg = Config.from_env({"API_KEY": "explicit", "LMSTUDIO_API_KEY": "lm-key"})
    assert cfg.api_key == "explicit" and cfg.api_key_source == "API_KEY"
    # typo spelling and the LM_API_TOKEN name are tolerated too
    assert Config.from_env({"LMSTODIO_API_KEY": "typo-key"}).api_key == "typo-key"
    assert Config.from_env({"LM_API_TOKEN": "tok"}).api_key == "tok"
