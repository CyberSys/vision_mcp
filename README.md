# vision_mcp

MCP server for **image understanding** through any OpenAI-compatible vision endpoint or Ollama's native API.
Point it at a local model (LM Studio, Ollama) or a remote API (OpenRouter, OpenAI, etc.) with environment
variables; an agent connected over MCP can then describe, question, compare, OCR and quality-check images
(screenshots, Blender viewport renders, game captures, UI shots, diagrams, photos…).

Everything lives in this folder: sources in `src/vision_mcp/`, tests in `tests/`, the virtualenv in `.venv/`.

## Quick start

```powershell
cd F:\Tools\MCPs\vision_mcp
uv sync --extra dev                     # creates .venv and installs mcp, httpx, pillow, pytest
copy .env.example .env                  # edit, or set the variables in the MCP client config
.\.venv\Scripts\python.exe -m vision_mcp            # stdio MCP server
.\.venv\Scripts\vision-mcp.exe --transport streamable-http --port 8765   # optional HTTP transport
```

Run a quick self-check without an MCP client:

```powershell
$env:BASE_URL="http://127.0.0.1:11434"; $env:VISION_MODEL="qwen3.5:4b"
.\.venv\Scripts\python.exe -c "from vision_mcp.server import vision_status, analyze_image; print(vision_status()); print(analyze_image(r'C:\path\shot.png','What is wrong on this screenshot?'))"
```

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `BASE_URL` | `http://127.0.0.1:11434` | Root URL of the vision server. `http://127.0.0.1:1234` (LM Studio) or `http://127.0.0.1:11434` (Ollama) work with or without `/v1`. Also `https://openrouter.ai/api/v1`, `https://api.openai.com/v1`, etc. |
| `API_KEY` | empty | Bearer token if the server needs one (leave empty for local Ollama without auth). If empty, the server falls back to `LMSTUDIO_API_KEY` (or `LMSTODIO_API_KEY`, `LM_API_TOKEN`, `OPENAI_API_KEY`) from its environment. |
| `VISION_MODEL` | empty (required) | Model id as the server lists it: `qwen3.5:4b` (Ollama), `qwen/qwen3-vl-4b` (LM Studio), `zai-org/glm-4.6v-flash`, `openai/gpt-4o-mini`, … Tools also accept a per-call `model` override. |
| `API_FORMAT` | `auto` | `auto` = Ollama native `/api/chat` when the URL is port 11434 or the host contains `ollama`, otherwise OpenAI-compatible `/v1/chat/completions`. Force with `openai` or `ollama`. |
| `TEMPERATURE` | `0.2` | Sampling temperature. |
| `MAX_TOKENS` | `1200` | Max answer tokens. Raise for reasoning models. |
| `REQUEST_TIMEOUT` | `180` | Seconds to wait for a generation (first load of a local model can be slow). |
| `SYSTEM_PROMPT` | built-in | System prompt; set to an empty string to disable it. |
| `EXTRA_BODY_JSON` | `{}` | JSON object merged into the request body (e.g. `{"reasoning_effort":"none"}`, `{"chat_template_kwargs":{"enable_thinking":false}}`). For Ollama native, `{"options":{...}}` is merged into `options`. |
| `OLLAMA_THINK` | `false` | Sends `"think": false` to Ollama native (stops qwen3.x/deepseek-style reasoning from spending all tokens on thinking; the content, when present, is returned instead). |
| `MAX_IMAGE_SIDE` | `1280` | Images are downscaled so the longest side is at most this many pixels (`0` = never resize). |
| `IMAGE_FORMAT` | `jpeg` | `jpeg` or `png` encoding of the image sent to the model. |
| `JPEG_QUALITY` | `88` | JPEG quality. |
| `MAX_IMAGES` | `6` | Max images per `analyze_images` / `compare_images` call. |
| `MAX_DOWNLOAD_MB` | `25` | Max size of an image downloaded from an http(s) URL. |
| `ALLOW_URLS` | `true` | Allow `http(s)` image URLs. |
| `INCLUDE_META` | `true` | Append the `vision_mcp · model: … · image: … · 12.3s · tokens: …` footer to answers. |
| `MCP_TRANSPORT` | `stdio` | `stdio`, `sse` or `streamable-http`. |
| `MCP_HOST` / `MCP_PORT` | `127.0.0.1` / `8765` | HTTP transports' bind address. |

### Examples

**Ollama** (native API; `qwen3.5:4b` supports vision):
```json
"environment": { "BASE_URL": "http://127.0.0.1:11434", "API_KEY": "", "VISION_MODEL": "qwen3.5:4b" }
```

**LM Studio** (Developer → Start Server; if API authentication is enabled, provide the token — the server
also picks up `LMSTUDIO_API_KEY` from its own environment automatically):
```json
"environment": { "BASE_URL": "http://127.0.0.1:1234", "API_KEY": "{env:LMSTUDIO_API_KEY}", "VISION_MODEL": "qwen/qwen3-vl-4b" }
```
(another good option on this machine: `zai-org/glm-4.6v-flash`; LM Studio loads a model on demand if JIT loading is on).

**OpenRouter / OpenAI-compatible cloud**:
```json
"environment": {
  "BASE_URL": "https://openrouter.ai/api/v1",
  "API_KEY": "sk-or-...",
  "VISION_MODEL": "zai-org/glm-4.6v-flash"
}
```

## MCP tools

| Tool | What it does |
|---|---|
| `vision_status()` | JSON: config (no key), resolved format/endpoints, reachability, model list, warnings. Call first when something fails. |
| `list_models()` | Lists models on the configured server (helps pick `VISION_MODEL`). |
| `analyze_image(image, prompt="", model="", detail="auto", system=null, region=null, max_tokens=0)` | Detailed description / free-form analysis of one image. `region=[l,t,r,b]` fractions 0..1 crops to a part of the image (zoom in on a detail). |
| `ask_image(image, question, …)` | Ask a specific question about one image; answers in the question's language. |
| `analyze_images(images, prompt="", …)` | Several images in one request. |
| `compare_images(images, question="", …)` | Before/after, reference/result, A/B comparison. |
| `ocr_image(image, language_hint="", …)` | Transcribe visible text. |
| `qa_screenshot(image, focus="", region=null, …)` | Preset for game / 3D editor / UI quality checks: what is shown, visible defects and where (deformed geometry, wrong weights, texture problems, UI errors). |
| `capture_screen(save_path="", all_screens=false, monitor=-1, region=null, prompt="", …)` | Grab the screen to PNG; if `prompt` is given, analyse it in the same call. |
| `analyze_clipboard(prompt="", …)` | Analyse an image copied to the clipboard. |

`image` sources: local path, `file://` URL, `http(s)` URL, or `data:` URL. `detail`: `auto` / `low` / `high`
(OpenAI-compatible servers). Images are EXIF-rotated, transparency is flattened onto white, resized and encoded
as JPEG (or PNG) before sending.

## Wiring it into MCP clients

**OpenCode** (global `~/.config/opencode/opencode.jsonc` or project `opencode.json`, under `"mcp"`):

```json
"vision": {
  "type": "local",
  "command": ["F:\\Tools\\MCPs\\vision_mcp\\.venv\\Scripts\\python.exe", "-m", "vision_mcp"],
  "enabled": true,
  "environment": {
    "BASE_URL": "http://127.0.0.1:11434",
    "API_KEY": "",
    "VISION_MODEL": "qwen3.5:4b"
  }
}
```

**Claude Desktop / Claude Code** (`claude_desktop_config.json` / `.mcp.json`):

```json
{
  "mcpServers": {
    "vision": {
      "command": "F:\\Tools\\MCPs\\vision_mcp\\.venv\\Scripts\\python.exe",
      "args": ["-m", "vision_mcp"],
      "env": { "BASE_URL": "http://127.0.0.1:11434", "API_KEY": "", "VISION_MODEL": "qwen3.5:4b" }
    }
  }
}
```

New MCP servers are picked up after the client restarts/reloads its MCP configuration.

## Behaviour notes & troubleshooting

- **Model returns no text**: reasoning models may spend `MAX_TOKENS` on hidden thinking. With Ollama native the
  server already sends `"think": false`; if the content is still empty it falls back to the model's reasoning text
  and marks it in the footer. For OpenAI-compatible servers pass `EXTRA_BODY_JSON` such as
  `{"reasoning_effort": "none"}` or raise `MAX_TOKENS`.
- **"Could not reach the vision server"** — start the server (LM Studio: Developer → Start Server; Ollama:
  `ollama serve`), confirm `BASE_URL`, and use `vision_status` to see the resolved endpoints.
- **Model does not support images** — the server returns the provider's error message; pick a vision-capable
  model id from `list_models`.
- **Slow first call** — loading a local model into memory can take a while; raise `REQUEST_TIMEOUT`.
- **Images are large** — they are resized to `MAX_IMAGE_SIDE`; use `region` to zoom into a specific area of a
  4K screenshot so the model sees the detail.

## Development

```powershell
uv sync --extra dev
.\.venv\Scripts\python.exe -m pytest -q
```

Tests spin up a fake OpenAI-compatible/Ollama HTTP server and a real MCP client over stdio, so no model is needed.
Project layout: `config.py` (env), `images.py` (load/crop/resize/encode), `client.py` (HTTP + payload/response
handling), `screen.py` (capture), `server.py` (MCPServer tools + CLI), `tests/`.
