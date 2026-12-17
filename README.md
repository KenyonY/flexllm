<h1 align="center">flexllm</h1>

<p align="center">
    <strong>High-Performance LLM Client for Production</strong><br>
    <em>Batch processing with checkpoint recovery, response caching, load balancing, and cost tracking</em>
</p>

<p align="center">
    <a href="https://pypi.org/project/flexllm/">
        <img src="https://img.shields.io/pypi/v/flexllm?color=brightgreen&style=flat-square" alt="PyPI version">
    </a>
    <a href="https://github.com/KenyonY/flexllm/blob/main/LICENSE">
        <img alt="License" src="https://img.shields.io/github/license/KenyonY/flexllm.svg?color=blue&style=flat-square">
    </a>
    <a href="https://pypistats.org/packages/flexllm">
        <img alt="pypi downloads" src="https://img.shields.io/pypi/dm/flexllm?style=flat-square">
    </a>
</p>

---

## Why flexllm?

**Built for production batch processing at scale.**

```python
from flexllm import LLMClient

client = LLMClient(base_url="https://api.openai.com/v1", model="gpt-4", api_key="...")

# Process 100k requests with automatic checkpoint recovery
# Interrupted at 50k? Just restart - it continues from 50,001
results = await client.chat_batch(
    messages_list,
    output_jsonl="results.jsonl",  # Progress saved here
    show_progress=True,
    track_cost=True,  # Real-time cost display
)
```

**Scale out across multiple endpoints with zero code change.**

```python
from flexllm import LLMClient

# Same LLMClient API, just pass endpoints for multi-node
client = LLMClient(
    endpoints=[
        {"base_url": "http://gpu1:8000/v1", "model": "qwen", "concurrency_limit": 50},
        {"base_url": "http://gpu2:8000/v1", "model": "qwen", "concurrency_limit": 20},
        {"base_url": "http://gpu3:8000/v1", "model": "qwen"},
    ],
    fallback=True,  # Auto-switch on endpoint failure
)

results = await client.chat_batch(messages_list, output_jsonl="results.jsonl")
```

---

## Features

| Feature                          | Description                                                                     |
| -------------------------------- | ------------------------------------------------------------------------------- |
| **Checkpoint Recovery**    | Batch jobs auto-resume from interruption - process millions of requests safely  |
| **Multi-Endpoint Pool**   | Distribute tasks across GPU nodes with shared-queue dynamic balancing and automatic failover |
| **Response Caching**       | Built-in caching with TTL and IPC multi-process sharing                         |
| **Cost Tracking**          | Real-time cost monitoring with budget control                                   |
| **High-Performance Async** | Fine-grained concurrency control, QPS limiting, and streaming                   |
| **Multi-Provider**         | Supports OpenAI-compatible APIs, Gemini, Claude, Vertex AI                      |
| **Speech**                 | Audio transcription (text/SRT, batch) and text-to-speech via `flexllm transcribe` / `flexllm speak` |
| **Proxy Support**          | HTTP/HTTPS and SOCKS4/SOCKS5 forward proxies for all API calls                  |
| **Multimodal Preprocessing** | Auto-convert local files/URLs to base64 for `image_url`, `video_url`, `audio_url`, `input_audio` |
| **Reasoning**              | [Unified policy and per-endpoint model capabilities](docs/reasoning.md), with explicit effort, enable/disable, and token budgets |

---

## Installation

```bash
pip install flexllm

# With all features
pip install flexllm[all]
```

### Agent Skill Integration

Install the bundled skill for Claude Code or Codex:

```bash
flexllm install-skill                 # Claude Code (default)
flexllm install-skill --target codex  # Codex
```

The skill is then available across all projects for the selected agent.

---

## Quick Start

### Basic Usage

```python
from flexllm import LLMClient

# Recommended: use context manager for proper resource cleanup
async with LLMClient(
    model="gpt-4",
    base_url="https://api.openai.com/v1",
    api_key="your-api-key"
) as client:
    result = await client.chat([{"role": "user", "content": "Hello!"}])
    print(result.content)
    print(result.usage)          # {'prompt_tokens': 10, 'completion_tokens': 5, ...}
    print(result.finish_reason)  # "stop" / "length" / "tool_calls" ...

# Sync version (also supports context manager)
with LLMClient(model="gpt-4", base_url="...", api_key="...") as client:
    result = client.chat_sync([{"role": "user", "content": "Hello!"}])
```

`chat()` 总是返回 `ChatCompletionResult`（`content` / `usage` / `tool_calls` /
`reasoning_content` / `finish_reason` / `raw_response`），失败抛出结构化
`LLMRequestError`（带 `status_code`、`response_data`、`retryable`）。

批量则相反——单条失败是数据不是控制流，`chat_batch()` 不抛异常，返回等长同构的
`BatchResult`，失败项是 `content=None` 且带 `.error` 的同一种结果对象：

```python
results = await client.chat_batch(messages_list)

for r in results:                      # 可直接迭代/索引，与 list 写法一致
    if r.ok:
        print(r.content)
    elif r.error.retryable:
        ...                            # r.error 是 typed error，带 status_code
print(results.success_count, results.failed_count, results.errors)  # errors: {index: error}
results.raise_for_errors()             # 需要 fail-fast 时显式调用
```

旧入口（`chat_completions` / `chat_completions_batch` 等，完整清单见文末）的返回形状
（`str` / `RequestResult` / 失败项 `None`）保持不变，但会发出 `LegacyResponseWarning`，
将在 **0.18.0** 移除。

### Batch Processing with Checkpoint Recovery

Process millions of requests safely. If interrupted, just restart - it continues from where it left off.

```python
messages_list = [
    [{"role": "user", "content": f"Question {i}"}]
    for i in range(100000)
]

# Interrupted at 50,000? Re-run and it continues from 50,001.
results = await client.chat_batch(
    messages_list,
    output_jsonl="results.jsonl",  # Progress saved here
    show_progress=True,
)
```

### Multi-Endpoint Pool

Distribute batch tasks across multiple GPU nodes / API endpoints. Faster endpoints automatically handle more tasks via a shared queue model, with automatic failover and health monitoring.

> Single endpoint: pass `model`/`base_url`. Multiple endpoints: pass `endpoints`. Same `LLMClient`, same API.

```python
from flexllm import LLMClient

client = LLMClient(
    endpoints=[
        # Each endpoint can have independent rate limits
        {"base_url": "http://gpu1:8000/v1", "model": "qwen", "concurrency_limit": 50, "max_qps": 100},
        {"base_url": "http://gpu2:8000/v1", "model": "qwen", "concurrency_limit": 20, "max_qps": 50},
        {"base_url": "http://gpu3:8000/v1", "model": "qwen"},
    ],
    fallback=True,               # Auto-switch on endpoint failure
    failure_threshold=3,         # Mark unhealthy after 3 consecutive failures
    recovery_time=60.0,          # Try to recover after 60 seconds
)

# Single request — automatic failover across endpoints
result = await client.chat(messages)

# Distributed batch — shared queue, dynamic load balancing, checkpoint recovery
results = await client.chat_batch(
    messages_list,
    distribute=True,
    output_jsonl="results.jsonl",
    track_cost=True,
)

# Streaming with failover (only before the first event; a started stream never restarts)
async for event in client.chat_stream(messages):
    if event["type"] == "content":
        print(event["content"], end="", flush=True)
```

**Highlights:**
- **Shared Queue**: Faster endpoints automatically pull more tasks — no manual tuning needed
- **Automatic Failover**: Failed requests retry on healthy endpoints; unhealthy nodes auto-recover
- **Per-Endpoint Config**: Independent `concurrency_limit` and `max_qps` for each endpoint
- **Full Feature Support**: Checkpoint recovery, caching, cost tracking all work with Pool

Pools can also be named in `~/.flexllm/config.yaml` using `models[].endpoints`, then selected
with `flexllm ask/chat/batch -m <name>` or `LLMClient.from_config(model="<name>")`.
See [model-level endpoint configuration](docs/advanced.md#模型级-endpoints-配置).

### Response Caching

```python
from flexllm import LLMClient, ResponseCacheConfig

client = LLMClient(
    model="gpt-4",
    base_url="https://api.openai.com/v1",
    api_key="your-api-key",
    cache=ResponseCacheConfig(enabled=True, ttl=3600),  # 1 hour TTL
)

# First call: API request (~2s, ~$0.01)
result1 = await client.chat(messages)

# Second call: Cache hit (~0.001s, $0)
result2 = await client.chat(messages)   # result2.cached is True
```

### Cost Tracking

```python
# Cost report comes with the batch result — no extra return-shape flag
results = await client.chat_batch(messages_list)
print(f"Total cost: ${results.cost.total_cost:.4f}")

# Real-time cost display in progress bar
results = await client.chat_batch(
    messages_list,
    track_cost=True,  # Shows 💰 $0.0012 in progress bar
)
```

### Streaming

```python
# Token-by-token streaming: dict events, then one final "result"
async for event in client.chat_stream(messages):
    if event["type"] == "content":
        print(event["content"], end="", flush=True)
    elif event["type"] == "result":
        result = event["result"]  # ChatCompletionResult, same shape as chat()

# Batch streaming - each (index, result) as soon as it completes; same execution as chat_batch()
async for index, result in client.chat_batch_iter(messages_list):
    process(index, result)
```

### Thinking Mode (Reasoning Models)

Unified interface for DeepSeek-R1, Qwen3, Claude extended thinking, Gemini thinking.

```python
result = await client.chat(
    messages,
    thinking=True,      # Enable where the provider supports a thinking toggle
)

# Unified parsing across all providers
parsed = client.parse_thoughts(result.raw_response)
print("Thinking:", parsed["thought"])
print("Answer:", parsed["answer"])
```

Strength controls: on the OpenAI-compatible client `thinking="low"` is sent as
`reasoning_effort="low"` (valid levels depend on the model and deployment; the backend
rejects unsupported ones), and `thinking=False` on api.openai.com and Ollama (default port 11434) is sent as
`reasoning_effort="none"` (Ollama's `/v1` ignores other off switches; pass
`reasoning_effort="none"` yourself when Ollama runs on another port). Claude accepts that same convenience argument (or
`thinking="low"`), translating it to adaptive thinking on 4.6+ and to a token
budget on Claude 3.7/4.0-4.5. Claude 3.5 does not support extended thinking;
4.7+ rejects manual integer budgets. Current Fable/Mythos 5 variants keep adaptive
thinking always on, so lower `reasoning_effort` instead of disabling it. Gemini uses
`thinking="low"`. Provider-native
structured values such as `thinking={"type": "enabled"}` are passed through
unchanged by the OpenAI-compatible client.

With `return_usage=True`, tool-call results also carry `assistant_message`, the
provider-native continuation payload. Replay it unchanged before the tool result;
this preserves DeepSeek `reasoning_content`, Claude signed thinking blocks and
Gemini 3 `thoughtSignature` parts (Gemini rejects unsigned current-turn function calls).

### Multimodal Preprocessing

Automatically convert local file paths and URLs to base64 data URIs. Supports images, videos, and audio — just pass local paths in your messages:

```python
from flexllm.msg_processors import messages_preprocess

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "/path/to/image.png"}},
            {"type": "video_url", "video_url": {"url": "/path/to/video.mp4"}},
            {"type": "input_audio", "input_audio": {"data": "/path/to/audio.wav", "format": "wav"}},
            {"type": "text", "text": "Describe what you see and hear."},
        ],
    }
]

# All local paths → base64 data URIs (async)
processed = await messages_preprocess(messages)
result = await client.chat(processed)
```

| Content type   | Source field       | Output format             |
|----------------|--------------------|---------------------------|
| `image_url`    | `image_url.url`    | `data:image/...;base64,…` (with resize support) |
| `video_url`    | `video_url.url`    | `data:video/...;base64,…` |
| `audio_url`    | `audio_url.url`    | `data:audio/...;base64,…` |
| `input_audio`  | `input_audio.data` | Raw base64 (no `data:` prefix, OpenAI format) |

Supported sources: local file paths, `file://` URIs, HTTP/HTTPS URLs, existing `data:` URIs (passthrough).
Claude and Gemini clients automatically convert these to their native formats.

### Tool Calls (Function Calling)

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather information",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    },
}]

result = await client.chat(
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
    tools=tools,
)

if result.tool_calls:
    for call in result.tool_calls:
        print(f"Call: {call.function['name']}({call.function['arguments']})")
```

---

## CLI

```bash
# Quick ask
flexllm ask "What is Python?"
flexllm ask "List 3 languages" --schema json     # Structured JSON output
flexllm ask "Write a quicksort" -x               # Extract code block from response
flexllm ask -f code.py "Explain this code"       # Attach file content to prompt
flexllm ask -f a.py -f b.py "Compare these"      # Multiple files

# Interactive chat
flexllm chat
flexllm chat -f data.csv "Analyze this data"
flexllm chat-web           # Web chat interface (browser)

# Batch processing with cost tracking
flexllm batch input.jsonl -o output.jsonl --track-cost
flexllm batch input.jsonl -o output.jsonl -n 5           # First 5 records only
flexllm batch input.jsonl -o output.jsonl --schema @schema.json  # Structured output
flexllm batch data.jsonl -o out.jsonl -uf text -sf sys   # Custom field names

# Model management
flexllm list              # Configured models
flexllm models            # Remote available models
flexllm set-model gpt-4   # Set default model
flexllm test              # Test connection
flexllm init              # Initialize config file

# Speech - transcription and synthesis
flexllm transcribe a.wav -m glm-asr             # Audio to text
flexllm transcribe a.wav -m glm-asr -f srt      # SRT subtitles
flexllm transcribe *.wav -m glm-asr -c 10       # Batch, concurrent
flexllm speak "你好" -m glm-tts -v tongtong      # Text to speech

# Serve - wrap LLM as HTTP API (for fine-tuned model deployment)
flexllm serve -m qwen-finetuned -s "You are an assistant"
flexllm serve --thinking true -p 8000 -v  # With thinking mode + request logging

# Utilities
flexllm pricing gpt-4     # Query model pricing
flexllm credits           # Check API key balance
flexllm mock              # Start mock LLM server for testing
```

### Configuration

Config file location: `~/.flexllm/config.yaml`

See [flexllm_config.example.yaml](flexllm_config.example.yaml) for a comprehensive configuration example with all available options, or [flexllm_config.quickstart.yaml](flexllm_config.quickstart.yaml) for a minimal quick-start template.

```yaml
# Default model
default: "gpt-4"

# Global system prompt (applied to all commands unless overridden)
system: "You are a helpful assistant."

# Global user content template (applied to all user messages unless overridden)
# Use {content} as placeholder for original user content
# user_template: "{content}/detail"

# Model list
models:
  - id: gpt-4
    name: gpt-4
    provider: openai
    base_url: https://api.openai.com/v1
    api_key: your-api-key
    system: "You are a GPT-4 assistant."  # Model-specific system prompt (optional)

  - id: local-finetuned
    name: local-finetuned
    provider: openai
    base_url: http://localhost:8000/v1
    api_key: EMPTY
    user_template: "{content}/detail"  # Model-specific user template for fine-tuned models (optional)
    # Model params: any field beyond meta fields (id/name/provider/base_url/api_key/system/user_template)
    # is automatically passed through to the LLM API
    max_tokens: 512
    temperature: 0.3

  - id: local-ollama
    name: local-ollama
    provider: openai
    base_url: http://localhost:11434/v1
    api_key: EMPTY

# Batch command config (optional)
batch:
  concurrency: 20
  cache: true
  track_cost: true
  system: "You are a batch processing assistant."  # Batch-specific system prompt (optional)
  # user_template: "[INST]{content}[/INST]"  # Batch-specific user template (optional)
```

**Model params priority** (higher priority overrides lower):
1. CLI argument (e.g., `-t 0.5`, `--max-tokens 100`)
2. Batch config (batch command only, e.g., `batch.temperature`)
3. Model config (e.g., `models[].temperature`, `models[].max_tokens`)
4. Command defaults (e.g., chat/chat-web defaults: temperature=0.7, max_tokens=2048)

Any field in model config beyond the meta fields (`id`, `name`, `provider`, `base_url`, `api_key`, `system`, `user_template`) is treated as a model call parameter and automatically passed through to the LLM API.

**System prompt priority** (higher priority overrides lower):
1. CLI argument (`-s/--system`)
2. Batch config (`batch.system`)
3. Model config (`models[].system`)
4. Global config (`system`)

**User template priority** (higher priority overrides lower):
1. CLI argument (`--user-template`)
2. Batch config (`batch.user_template`)
3. Model config (`models[].user_template`)
4. Global config (`user_template`)

User template uses `{content}` as placeholder for original user content. Useful for fine-tuned models requiring specific prompt formats (e.g., `"{content}/detail"`, `"[INST]{content}[/INST]"`).

Environment variables (higher priority than config file):

- `FLEXLLM_BASE_URL` / `OPENAI_BASE_URL`
- `FLEXLLM_API_KEY` / `OPENAI_API_KEY`
- `FLEXLLM_MODEL` / `OPENAI_MODEL`

---

## Architecture

```
flexllm/
├── clients/           # All client implementations
│   ├── base.py        # Abstract base class (LLMClientBase)
│   ├── llm.py         # Unified entry point (LLMClient)
│   ├── openai.py      # OpenAI-compatible backend
│   ├── gemini.py      # Google Gemini backend
│   ├── claude.py      # Anthropic Claude backend
│   ├── pool.py        # Multi-endpoint load balancer
│   ├── router.py      # Provider routing strategies
│   ├── mllm.py        # Multimodal client (image/video/audio input)
│   └── chain_of_thought.py  # Chain-of-thought client
├── batch_tools/       # Table/folder batch processors
├── cli/               # CLI commands and helpers
├── pricing/           # Cost estimation and tracking
├── serve.py           # HTTP API server (flexllm serve)
├── cache/             # Response caching with IPC
├── async_api/         # High-performance async engine
└── msg_processors/    # Multi-modal message processing
```

The architecture follows a simple layered design:

```
LLMClient (single endpoint or multi-endpoint)
            │                                  │
            │                                  ├── ProviderRouter (round_robin)
            │                                  ├── Health Monitor (failure threshold + auto recovery)
            │                                  └── Shared Task Queue (dynamic load balancing)
            │                                  │
            └──────────── Backend Clients ─────┘
                            ├── OpenAIClient
                            ├── GeminiClient
                            └── ClaudeClient
                                    │
                                    └── LLMClientBase (Abstract - 4 methods to implement)
                                            │
                                            ├── ConcurrentRequester (Async engine)
                                            ├── ResponseCache (Caching layer)
                                            └── CostTracker (Cost monitoring)
```

---

## API Reference

### LLMClient

```python
LLMClient(
    provider: str = "auto",        # "auto", "openai", "gemini", "claude"
    model: str,                    # Model name
    base_url: str = None,          # API base URL (required for openai)
    api_key: str = "EMPTY",        # API key
    cache: ResponseCacheConfig,    # Cache config
    concurrency_limit: int = 10,   # Max concurrent requests
    max_qps: float = None,         # Max requests per second
    retry_times: int | None = None,  # Single endpoint defaults to 3 attempts including the first
    timeout: int = 120,            # Request timeout (seconds)
    proxy: str = None,             # Forward proxy: http(s):// or socks4/socks5/socks5h://
                                   # (SOCKS requires: pip install "flexllm[socks]")
    use_vertex_ai: bool = False,   # Vertex AI mode (Gemini provider; also: project_id, location, credentials)
    vision: bool = True,           # False: replace image blocks with a text placeholder before sending
    video: bool = True,            # False: replace video_url blocks with a text placeholder before sending
    missing_local_media: str = "passthrough",  # preprocess_msg: unreadable local file -> send path as-is,
                                   # or "placeholder" to replace the block with "[video unavailable: ...]"
)
```

### Main Methods

| Method                           | Description                                            |
| -------------------------------- | ------------------------------------------------------ |
| `chat(messages)`                 | Single async request → `ChatCompletionResult`          |
| `chat_sync(messages)`            | Single sync request                                    |
| `chat_batch(messages_list)`      | Batch async with checkpoint → `BatchResult`            |
| `chat_batch_sync(messages_list)` | Batch sync                                             |
| `chat_batch_iter(messages_list)` | Batch, yields `(index, ChatCompletionResult)` as done |
| `chat_stream(messages)`          | Streaming events + final `ChatCompletionResult`        |

上一代接口 `chat_completions` / `chat_completions_sync` / `chat_completions_or_raise` /
`chat_completions_batch` / `chat_completions_batch_sync` / `chat_completions_stream` /
`iter_chat_completions_batch` 返回形状不变但已弃用，0.18.0 移除（替代关系见 [docs/api.md](docs/api.md)）。

---

## License

Apache 2.0
