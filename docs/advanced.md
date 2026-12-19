# 高级用法

## 多模态处理

### 消息预处理

`messages_preprocess` 自动将消息中的本地文件路径和 URL 转换为 base64，支持图片、视频和音频：

```python
from flexllm.msg_processors import messages_preprocess

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "/path/to/image.png"}},
            {"type": "video_url", "video_url": {"url": "/path/to/video.mp4"}},
            {"type": "input_audio", "input_audio": {"data": "/path/to/audio.wav", "format": "wav"}},
            {"type": "text", "text": "描述你看到和听到的内容"},
        ],
    }
]

# 预处理：本地路径/URL → base64
processed = await messages_preprocess(messages)
result = await client.chat(processed)
```

**支持的内容类型和处理方式：**

| `type` 字段 | 数据字段 | 处理方式 | 输出格式 |
|---|---|---|---|
| `image_url` | `image_url.url` | PIL/OpenCV 管道（支持缩放） | `data:image/...;base64,...` |
| `video_url` | `video_url.url` | 原始字节 base64 | `data:video/...;base64,...` |
| `audio_url` | `audio_url.url` | 原始字节 base64 | `data:audio/...;base64,...` |
| `input_audio` | `input_audio.data` | 原始字节 base64 | 纯 base64（无 data: 前缀，OpenAI 格式） |

**支持的来源：** 本地路径、`file://` URI、HTTP/HTTPS URL、`data:` URI（直接透传）。`file://` 按标准做百分号解码，`Path.as_uri()` 生成的带空格/中文路径可直接使用。

**本地文件读取失败**：由客户端参数 `missing_local_media`（或配置项）决定，HTTP(S) URL 失败时始终保留原 URL：
- `"passthrough"`（默认）：原样发送路径，交给后端读取——后端可能读得到（如 vLLM 开了
  `--allowed-local-media-path` 且文件在服务端）。
- `"placeholder"`：整块替换为文本 `[video unavailable: /abs/path/d.mp4: No such file or directory]`
  （按块类型写 image/video/audio）。适合把 `file://` 引用存进会话历史的调用方：文件被移走后，
  透传会让之后每轮请求都失败。

```python
client = LLMClient(model="...", base_url="...", missing_local_media="placeholder")
await client.chat_completions(messages, preprocess_msg=True)
```

**跨 Provider 格式转换：** Claude 和 Gemini 客户端会自动将 OpenAI 格式转换为各自原生格式：
- Claude: Anthropic Messages API 没有音视频内容块，`video_url`/`audio_url`/`input_audio` 一律替换为占位文本（`[video omitted: ...]` / `[audio omitted: ...]`），与 `video` 开关无关
- Gemini: 统一转换为 `inline_data` 格式

### 工具结果带图

`role=tool` 的 `content` 可以是块列表，工具（读截图、生成图表、MCP 返回图片）直接把图随结果交给模型，
不必在业务层伪造 user 消息：

```python
{"role": "tool", "tool_call_id": "call_1", "content": [
    {"type": "text", "text": "Read image file /x/shot.png"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
]}
```

各协议在发送时转换，不改写调用方传入的 messages：

| Provider | 发出的请求 |
|---|---|
| Claude | `tool_result.content = [text, image]`；只有图时补占位文本 `(see attached image)` |
| OpenAI 兼容 | Chat Completions 的 tool 消息只收文本：tool 消息只留文本，图片挪到**整串** tool 消息之后的一条 user 消息（`Attached image(s) from tool result:` + 图，按工具结果顺序） |
| Gemini | tool 结果作为 user turn 发送，图片转 `inline_data` |

纯字符串或纯文本块的 tool content 原样发送，与之前一致。

**不支持视觉/视频的模型**：在模型配置里加 `vision: false` / `video: false`（或
`LLMClient(..., vision=False, video=False)`）。所有消息（user 与 tool）里的图片块在发送前替换为
`[image omitted: model does not support vision]`，`video_url` 块替换为
`[video omitted: model does not support video]`，而不是让请求 400——否则媒体一旦进入会话历史，
之后每次请求都会失败。调用方可读 `client.vision` / `client.video` 提前告诉模型当前能力。
模型不接收的块（含 Claude 协议下的音视频）在 `preprocess_msg=True` 时不会被读取和编码，大视频不再白读。`placeholder` 模式下仍会检查这些本地文件能否打开（不读内容），缺失时照常显示 `[<kind> unavailable: ...]`；文件存在但已损坏时不再解码，显示 `[<kind> omitted: ...]`。

```yaml
models:
  - name: deepseek
    id: deepseek-chat
    base_url: https://api.deepseek.com/v1
    vision: false
```

### 通用媒体编码

对于单个文件的 base64 编码，可直接使用 `encode_media_to_base64`：

```python
from flexllm.msg_processors import encode_media_to_base64

# 本地文件 → data URI
data_uri = await encode_media_to_base64("/path/to/video.mp4")
# "data:video/mp4;base64,..."

# 不带 MIME 前缀（适用于 input_audio.data）
raw_b64 = await encode_media_to_base64("/path/to/audio.wav", return_with_mime=False)
# "UklGRiT6AABX..."
```

### MllmClient

处理图文混合内容的高级客户端：

```python
from flexllm import MllmClient

client = MllmClient(
    base_url="https://api.openai.com/v1",
    api_key="your-key",
    model="gpt-4o",
)

# 构建多模态消息
messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "描述这张图片"},
            {"type": "image_url", "image_url": {"url": "/path/to/image.jpg"}}
        ]
    }
]

# 单条调用（call_llm 返回列表）
results = await client.call_llm([messages])
result = results[0]

# 批量调用
messages_list = [[msg1], [msg2], ...]  # 每个元素是一组消息
results = await client.call_llm(messages_list)
```

### 图像处理器

```python
from flexllm.msg_processors import (
    encode_image_to_base64,
    unified_batch_process_messages,
)

# 单张图片编码（支持本地路径/URL，支持缩放）
base64_data = await encode_image_to_base64("/path/to/image.jpg", max_width=1024)

# 批量消息预处理（高性能）
processed = await unified_batch_process_messages(
    messages_list,
    show_progress=True,
)
```

---

## 表格和文件夹处理

### MllmTableProcessor

处理 CSV/Excel 表格数据：

```python
from flexllm import MllmClient, MllmTableProcessor

client = MllmClient(base_url="...", api_key="...", model="gpt-4o")
processor = MllmTableProcessor(client)

# 加载数据
df = processor.load_dataframe("data.xlsx", sheet_name=0, max_num=100)

# 方式1：直接处理表格文件（推荐）
results = await processor.call_table(
    table_path="data.xlsx",
    text_col="question",      # 文本列名
    image_col="image_path",   # 图像列名（可选，None 表示纯文本）
)

# 方式2：处理 DataFrame
results = await processor.call_dataframe(
    df,
    text_col="question",
    image_col=None,  # 纯文本模式
)

# 方式3：批量处理表格中的图像
results = await processor.call_table_images(
    table_path="images.xlsx",
    image_col="image_path",
    text_prompt="描述这张图片",
)
```

### MllmFolderProcessor

批量处理文件夹中的图像：

```python
from flexllm import MllmClient, MllmFolderProcessor

client = MllmClient(base_url="...", api_key="...", model="gpt-4o")
processor = MllmFolderProcessor(client)

# 扫描图像
images = processor.scan_folder_images(
    "/path/to/images",
    recursive=True,
    max_num=100,
    extensions={'.jpg', '.png'},
)

# 批量处理文件夹中的图像
results = await processor.call_folder_images(
    "/path/to/images",
    text_prompt="描述这张图片",
    system_prompt="你是一个图像分析助手",
    recursive=True,
)

# 或处理指定的图像文件列表
results = await processor.call_image_files(
    image_files=["/path/to/img1.jpg", "/path/to/img2.png"],
    text_prompt="这张图片中有什么？",
)
```

---

## 链式推理

### ChainOfThoughtClient

多步骤推理任务：

```python
from flexllm import OpenAIClient
from flexllm.clients.chain_of_thought import ChainOfThoughtClient, Step

# 创建底层客户端
base_client = OpenAIClient(base_url="...", api_key="...", model="gpt-4")

# 创建链式推理客户端
client = ChainOfThoughtClient(openai_client=base_client)

# 定义推理步骤
steps = [
    Step(
        name="分析问题",
        prepare_messages_fn=lambda ctx: [
            {"role": "user", "content": f"分析问题: {ctx.query}"}
        ],
        get_next_step_fn=lambda response, ctx: "综合" if "需要" in response else None,
    ),
    Step(
        name="综合",
        prepare_messages_fn=lambda ctx: [
            {"role": "user", "content": f"基于分析给出答案: {ctx.get('analysis')}"}
        ],
        get_next_step_fn=lambda response, ctx: None,  # 返回 None 表示结束
    ),
]

# 注册步骤
client.add_steps(steps)

# 执行推理链
context = await client.execute_chain(
    initial_step_name="分析问题",
    initial_context={"query": "复杂问题"},
)
print(context.final_response)
```

---

## 负载均衡策略

### 多 Endpoint 配置

```python
from flexllm import LLMClientPool

pool = LLMClientPool(
    endpoints=[
        {
            "base_url": "http://fast-host:8000/v1",
            "api_key": "key1",
            "model": "qwen",
            "concurrency_limit": 50,  # endpoint 级别并发（可选）
            "max_qps": 500,           # endpoint 级别 QPS（可选）
        },
        {
            "base_url": "http://slow-host:8000/v1",
            "api_key": "key2",
            "model": "qwen",
            "concurrency_limit": 5,   # 较慢服务使用更低的并发
            "max_qps": 50,
        },
    ],
    fallback=True,
    failure_threshold=3,   # 连续失败 3 次标记为不健康
    recovery_time=60.0,    # 60 秒后尝试恢复
    concurrency_limit=10,  # 全局默认值（未指定 endpoint 级别配置时使用）
    max_qps=100,           # 全局默认值
)
```

选路策略：

- **单条调用**（`chat_completions`）：延迟感知 + 容量感知，两者分工明确——

  - 容量：饱和（`in_flight >= concurrency_limit`）的 endpoint 直接出局，全部饱和时退回轮询（此时排队是正确行为）
  - 延迟：在剩下的候选（未饱和，即新请求无需排队）里选延迟估计最低者

  这样**并发度为 1 的逐条调用也能避开慢 endpoint**——in-flight 在那里恒为 0，提供不了任何信息，只能靠延迟。并发升高后饱和过滤接手，回到容量感知。

  没有设 `concurrency_limit` 的 endpoint 无从判断饱和，改用 `cost = 延迟估计 × (in_flight + 1)`，让 in-flight 直接进入比较。

- **批量调用**（`distribute=True`）按各 endpoint 的并发上限交错分配首轮请求。新建池时随机选择起点，之后每批轮换首个 endpoint。这样能减少多个独立客户端的首批流量倾斜，不保证少数几个批次恰好均分。首轮之后，空闲的 worker 从共享队列领取新请求，处理快的 endpoint 能领取更多任务。

  启用 `fallback=True` 后，失败项按配置顺序转交给下一个 endpoint，到末尾后从头继续。每条最多尝试 `max_fallback_attempts` 个 endpoint（含首次，默认全部），每个 endpoint 最多轮到一次。节点内重试与切换节点共享每条请求的重试次数。尝试耗尽后返回最后一次错误。

- **流式调用**（`chat_stream`）：容量感知选路，但不采集延迟样本——流的总耗时受调用方消费 chunk 的速度影响，不能代表 endpoint 的服务能力。故障转移只发生在首个 chunk 之前，流已开始输出后失败直接抛异常（已送出的内容收不回来）。

延迟感知的行为细节：

- **样本**来自成功的单条调用，取 `服务耗时 = result.latency − result.queue_time`。用结果自带的 `latency`（只覆盖真实请求）而不是在调用侧拿秒表计时，是因为秒表会把消息预处理（图片下载转 base64）也算进去，那不是 endpoint 的耗时；`queue_time` 是 semaphore 与 QPS 漏桶造成的本地排队，同样不算在 endpoint 头上。两类结果不计入，否则 endpoint 会显得比实际快而吸走流量：
  - **失败**：往往返回得更快，计入会让坏 endpoint 显得更优；处理失败是健康检查（`failure_threshold`）的职责
  - **缓存命中**：没有真实请求（`latency` 为 `None`），而且缓存跨 endpoint 共享，命中与否和是哪个 endpoint 无关
- **没有样本的 endpoint 按最乐观处理**，优先探测还没有样本的 endpoint。单条请求、流式请求和 `distribute=False` 的批量请求选路时，预计耗时相同就依次比较负载率和在途请求数，仍然并列时随机选择。
- **闲置衰减**（`latency_decay_calls`，默认 10）：一个 endpoint 每被跳过 N 次选路，其延迟估计就衰减到约 37%，慢节点借此周期性地重新获得探测机会，恢复后无需人工干预即可回到轮换。慢 K 倍的节点大约每 `N·ln(K)` 次调用被探测一次——默认值下，慢 30 倍的节点约占 3% 的流量。调大则探测更稀疏（省掉慢请求的代价），调小则恢复更快。

  ```python
  pool = LLMClientPool(endpoints=[...], latency_decay_calls=40)
  ```

  衰减的单位是**选路次数**而不是秒，这一点很关键：endpoint 的快慢不会因为没人调用就改变，而探测的代价恰恰是按请求计的。按墙上时间衰减时，稀疏或交互式调用（每次调用时所有 endpoint 都已闲置很久）下衰减量由"谁最久没被选中"主导，延迟信息被完全抹掉，选路退化成轮询——慢节点照样吃到 `1/n` 的流量。用次数衡量后，密集批处理与每小时调一次的交互式使用有完全一致的探测频率。

  跳过次数多到估计值浮点下溢时（默认值下约 7000 次）退回冷启动，重新探测——那时信息确实已经完全过期。
- 各 endpoint 的当前估计可以从 `pool.stats` 读到（秒；`None` 表示还没有样本）。用它来确认池子里是不是混进了明显拖后腿的节点：

  ```python
  for p in pool.stats["router_stats"]["providers"]:
      print(p["base_url"], p["ewma_latency"], p["in_flight"], p["healthy"])
  ```
- 池子的协议与模型名：所有 endpoint 一致时，`pool.provider` 和 `pool.stats["provider"]` / `pool.stats["model"]` 直接报出该值（与单 endpoint 相同）；不一致时 provider 为 `"multi"`、model 为 `None`。多 endpoint 模式判断请用 `pool.stats["mode"]`。

### 模型级 endpoints 配置

在 `~/.flexllm/config.yaml`（或项目目录的 `flexllm_config.yaml`）中，
可以给一个具名模型配置多个副本：

```yaml
default: qwen-pool
models:
  - name: qwen-pool
    id: qwen
    provider: openai
    api_key: EMPTY
    fallback: true
    temperature: 0.3
    endpoints:
      - base_url: http://gpu1:8000/v1
        concurrency_limit: 10
      - base_url: http://gpu2:8000/v1
        concurrency_limit: 10
      - base_url: http://gpu3:8000/v1
        concurrency_limit: 10
```

```bash
flexllm ask -m qwen-pool "你好"
flexllm chat -m qwen-pool "你好"             # 默认流式
flexllm batch input.jsonl -m qwen-pool -o output.jsonl
```

```python
from flexllm import LLMClient

async with LLMClient.from_config(model="qwen-pool") as client:
    response = await client.chat("你好")
    async for event in client.chat_stream("你好"):
        if event["type"] == "content":
            print(event["content"], end="", flush=True)
```

- `endpoints` 必须是非空列表，每个条目必须有 `base_url`；模型顶层的 `base_url`
  与 `endpoints` 二选一。
- 每个 endpoint 的 `model`、`api_key`、`provider` 默认继承模型顶层的
  `id`、`api_key`、`provider`；endpoint 内显式配置的值优先。顶层 `proxy`
  作为代理默认值，endpoint 的 `proxy` 可单独覆盖。
- `fallback` 默认为 `true`，设为 `false` 后失败请求不切换副本；负载分配仍生效。
- `await client.chat(...)` 支持单地址和 pool：选路及故障转移完成后，若请求仍失败
  则抛出 `LLMRequestError`，保留 `status_code`、`response_data` 与 `retryable`。
- `await client.chat_batch(...)` 在 pool 上同样不抛异常：某条在所有 endpoint 上都
  失败时，它在返回的 `BatchResult` 里是带 `.error` 的失败项，其余结果照常返回，
  checkpoint 也照常写入（失败项下次重跑）。
- 旧入口（`chat_completions` / `chat_completions_sync` / `chat_completions_or_raise` / `chat_completions_batch` / `chat_completions_batch_sync` / `chat_completions_stream` / `iter_chat_completions_batch`）返回形状不变但已弃用，发出 `LegacyResponseWarning`，0.18.0 移除。
- `system`、`user_template`、生成参数仍按具名模型读取，`endpoints`、`fallback`
  和 `proxy` 不会作为生成参数发给模型。
- CLI 的显式 `--base-url`（或 `from_config(base_url=...)`）会替换整个地址池，
  用于固定网关或临时单地址调用。显式 `--api-key` / `from_config(api_key=...)`
  覆盖所有 endpoint 的密钥。
- `batch.model: qwen-pool` 和顶层 `default: qwen-pool` 同样支持；原有
  `batch.endpoints` 配置继续有效。`batch.model` 与 `batch.endpoints` 不能同时设置。
- 本配置入口支持 Python `from_config()` 和 CLI `ask`、`chat`、`batch`。
  `serve`、`chat-web` 等仍要求单个地址。其他使用 flexllm 的应用需要将
  `endpoints` 传给客户端或使用 `from_config()`；仅依赖 flexllm 不会自动接入地址池。

### Endpoint 级别 Rate Limit

每个 endpoint 可以独立配置 `concurrency_limit` 和 `max_qps`，以适应异构 endpoint 场景（不同服务性能差异大）：

```python
from flexllm import LLMClientPool, EndpointConfig

# 方式1：使用 EndpointConfig（推荐）
pool = LLMClientPool(
    endpoints=[
        EndpointConfig(
            base_url="http://fast-api.com/v1",
            api_key="key1",
            model="qwen",
            concurrency_limit=50,  # 高性能服务
            max_qps=500,
        ),
        EndpointConfig(
            base_url="http://slow-api.com/v1",
            api_key="key2",
            model="qwen",
            concurrency_limit=5,   # 低性能服务
            max_qps=50,
        ),
    ],
)

# 方式2：使用 dict 配置
pool = LLMClientPool(
    endpoints=[
        {"base_url": "http://fast.com/v1", "concurrency_limit": 50, "max_qps": 500},
        {"base_url": "http://slow.com/v1", "concurrency_limit": 5, "max_qps": 50},
    ],
    concurrency_limit=10,  # 全局默认值
    max_qps=100,           # 全局默认值
)
```

**配置优先级**：endpoint 级别配置 > 全局配置 > 默认值

### Pool 级全局硬上限（total_concurrency_limit / total_max_qps）

per-endpoint 限制是**叠加**的：3 个 endpoint 各 `concurrency_limit=30`，峰值并发可达 90。
当 API 配额按总 QPS 计费、或下游系统有总并发上限时，用 pool 级参数设全局硬上限：

```python
pool = LLMClientPool(
    endpoints=[...],              # 3 个 endpoint
    concurrency_limit=30,         # 每 endpoint 软上限（单点保护）
    total_concurrency_limit=50,   # 跨所有 endpoint 的并发硬上限
    total_max_qps=100,            # 跨所有 endpoint 的 QPS 硬上限
)
```

两层同时生效，哪个先触发就卡在哪（类比 K8s 的 LimitRange + ResourceQuota）。语义细节：

- **不传时行为完全不变**；单 endpoint 模式下同样生效（total 小于 endpoint 限制时以 total 为准）
- 全局闸门在底层请求执行点生效，获取顺序为 endpoint 并发 → 全局并发 → endpoint QPS → 全局 QPS。
  等全局 slot 的请求不占任何全局稀缺资源，不存在"慢 endpoint 拖住快 endpoint"的队头阻塞
- QPS 令牌按 wire 请求计：fallback 换 endpoint 重试会再取一次令牌
- **流式接口不受约束**（`chat_stream` 不经过并发引擎，per-endpoint 限制同样不约束它）
- 排队等待计入 `queue_time`（`return_usage=True` 时可从 `ChatCompletionResult.queue_time` 读取）

**CLI 配置方式**（`~/.flexllm/config.yaml`）：

```yaml
batch:
  concurrency: 10          # 每 endpoint 默认并发（未单独配置时的回退值）
  max_qps: 100             # 每 endpoint 默认 QPS
  total_concurrency: 50    # 跨所有 endpoint 的并发硬上限（可选）
  total_max_qps: 100       # 跨所有 endpoint 的 QPS 硬上限（可选）
  endpoints:
    - base_url: http://fast-api.com/v1
      api_key: key1
      model: qwen
      concurrency_limit: 50
      max_qps: 500
    - base_url: http://slow-api.com/v1
      api_key: key2
      model: qwen
      concurrency_limit: 5
      max_qps: 50
  fallback: true
```

**CLI 优先级**：`-m 参数` > `batch.endpoints` > 默认模型

- 指定 `-m model`：使用指定的模型配置
- 未指定 `-m` 且配置了 `batch.endpoints`：自动使用 `LLMClientPool`
- 都没有：使用默认模型

**使用场景**：
- 混合部署：本地 GPU 服务（高并发）+ 云 API（受限）
- 成本优化：付费 API（低并发）+ 免费 API（高并发）
- 性能适配：快速服务处理更多请求，慢速服务不被压垮

### 按路由统计发送 QPS

给 `LLMClient` 传入同步回调 `on_request_sent(endpoint_index)`，即可在单条、批量和流式调用中按路由计数。
下标对应 `endpoints` 的配置顺序，从 0 开始。即使多个路由共用一个 URL，也能区分。单节点下标固定为 0。

```python
from flexllm import LLMClient

sent = [0] * len(endpoints)

def record(index: int) -> None:
    sent[index] += 1

client = LLMClient(endpoints=endpoints, on_request_sent=record)
```

面板每次刷新时复制一份 `sent`，用各路由两次快照的计数差除以实际间隔秒数（用 `time.monotonic()` 计时）。
回调在请求所在的事件循环中执行，宜只做计数。回调抛出的普通异常会记录到日志，请求继续执行。

计数点是客户端开始发送 HTTP 请求头，无法确认服务端已收到请求。排队、建连失败和缓存命中不计数。
同路重试、切换路由和 HTTP 重定向每次发送都计数。例如路由 A 返回 503，切换到 B 成功，
即使批量接口只产出一条结果，A 和 B 也各计一次。

### Fallback 重试机制

使用 `endpoints=[...]` 且开启 `fallback=True` 时，显式设置 `retry_times=N` 表示每条请求在首次调用后最多再试 N 次。切换节点和在同一节点重试都计入上限。批量调用中每条样本独立计数，流式调用仅在首个事件之前重试。

- 省略 `retry_times` 时，默认每个候选节点尝试一次。显式传 `0` 时只请求一次。
- `max_fallback_attempts` 限制访问的不同节点数，含首个节点，默认允许全部节点。
- 尝试次数按访问顺序均分，余数分给最后几个节点。节点内只重试可恢复的错误，如 429、5xx 和超时。

```python
# 假设有 6 个节点，持续返回 503
pool = LLMClientPool(endpoints=endpoints, fallback=True, retry_times=2)
# 最多请求 3 次，每次访问不同节点

pool = LLMClientPool(
    endpoints=endpoints, fallback=True, retry_times=4, max_fallback_attempts=2
)
# 最多请求 5 次，先在第一个节点尝试 2 次，再在第二个节点尝试 3 次
```

用 `base_url` 创建单节点客户端或关闭 `fallback` 时，非流式请求沿用原有规则，`retry_times` 含首次尝试，默认 3 次，最少 1 次。

### 分布式批量请求

```python
# 将请求分散到多个 endpoint 并行处理
results = await pool.chat_batch(
    messages_list,
    distribute=True,  # 启用分布式
)
```

---

## 性能优化

### 并发控制

```python
client = LLMClient(
    concurrency_limit=100,  # 最大并发请求数
    max_qps=50,             # 每秒最大请求数
    timeout=120,            # 单请求超时
)
```

### 缓存优化

```python
from flexllm import ResponseCacheConfig

cache = ResponseCacheConfig(
    enabled=True,
    ttl=3600,
)

# 或使用快捷方法
cache = ResponseCacheConfig.with_ttl(3600)
cache = ResponseCacheConfig.persistent()  # 永不过期
```

### 批量处理最佳实践

```python
# 1. 使用输出文件（断点续传）
results = await client.chat_batch(
    messages_list,
    output_jsonl="results.jsonl",
)

# 2. 使用 metadata_list 保存额外信息
# 适合需要追踪数据来源的场景
metadata_list = [
    {"id": "001", "source": "data.jsonl", "line": 1},
    {"id": "002", "source": "data.jsonl", "line": 2},
]
results = await client.chat_batch(
    messages_list,
    metadata_list=metadata_list,  # 元数据会保存到输出文件
    output_jsonl="results.jsonl",
)
# 输出文件格式：{"index": 0, "output": "...", "status": "success", "input": [...], "metadata": {"id": "001", ...}}

# 3. 配合缓存使用
client = LLMClient(
    cache=ResponseCacheConfig(enabled=True),
)

# 4. 逐条处理（内存友好）：完成一条交出一条，与 chat_batch 同一份执行
async for index, result in client.chat_batch_iter(messages_list, output_jsonl="results.jsonl"):
    process(index, result)
```

#### 断点续传的三条语义

1. **返回列表始终是全量**：续跑时，`output_jsonl` 中已完成的样本不会重新请求，但会回填到
   `chat_batch` 的返回列表，直接用返回值即可，不必读回文件。
   `chat_batch_iter` 同样会把恢复项逐条交出（排在最前），每个 index 恰好一次。

2. **按 index 对齐，顺序不能变**：checkpoint 用列表位置对齐。重跑时逐条校验文件里的
   `input` 与当前 `messages_list`，顺序变了会直接抛 `ValueError`，不会静默错位。
   样本集合本身会变动（增删、换序）时，用 `metadata_list` 带上业务主键，回读时按 key 匹配。
   `save_input=False` 时无 input 可校验，此时顺序完全由调用方保证。

3. **只跳过 `status == "success"` 的记录**：失败条目（status 为 error）续跑时会自动重试。
   注意"成功"指调用成功——模型返回了内容但 JSON 格式跑歪，flexllm 视作已完成，不会重跑。
   需要按解析结果重跑时，自行校验后把坏样本挑出来，写到另一个 `output_jsonl` 里跑修复轮。
   另外 `retry_times` 只覆盖网络/429/5xx 等传输层错误，不会因内容不合预期而重试。

### Per-record 参数（参数扫描）

`chat_batch` 接受 `params_list`（与 `messages_list` 等长，元素为 dict 或 None），
让每条记录单独覆盖全局生成参数，用于参数扫描（同一 prompt 跑不同 `temperature` / `stop` 对比）。

```python
results = await client.chat_batch(
    messages_list=[msgs, msgs],          # 相同 messages
    params_list=[
        {"temperature": 0.2, "stop": ["\n\n"]},
        {"temperature": 0.9},
    ],
    output_jsonl="sweep.jsonl",
)
# 每条有效参数 = {**全局kwargs, **params_list[i]}；缓存键随各自参数区分，互不命中。
# 带 params 的行会把该行 params 原样回显到输出（output 多出 "params" 字段）。
```

CLI 中通过 JSONL 每行的 `params` 字段使用（嵌套，不平铺）：

```jsonl
{"messages": [{"role":"user","content":"解释量子纠缠"}], "params": {"temperature": 0.2, "stop": ["\n\n"]}}
{"q": "解释量子纠缠", "params": {"system": "你是物理老师", "user_template": "用初中生能懂的话：{content}", "temperature": 0.9}}
```

`params` 内有两类键，消费位置不同：

- **`system` / `user_template`**：消息构造类，作为该行的有效 system / 模板（行内 > 配置），
  不会作为 API 参数下发。
- **其余键**（`temperature` / `stop` / `max_tokens` / `response_format` …）：作为该行生成参数覆盖全局。

优先级（行内 > 配置）：

- system：`messages 内显式 system` > `params.system` > CLI `-s` > 配置 `models.system`
- user_template：`params.user_template` > CLI `--user-template` > 配置 `user_template`
- 生成参数：`params.<key>` > CLI 对应参数 > 配置 `models` 节

> 注意：断点续传校验只看 messages，不感知 `params` 变化（与"改 kwargs 不影响续传判定"一致）。
> 若改了某行的 `params` 想重跑，需先删除输出文件中对应记录。

---

## Thinking 模式

新代码使用 [Reasoning 统一接口](reasoning.md)：按端点和模型声明能力，支持配置默认、
请求整体覆盖和能力查询。以下为旧 `thinking` 接口的兼容行为。

### OpenAI 兼容（DeepSeek、GLM 等）

```python
from flexllm import OpenAIClient

client = OpenAIClient(
    base_url="https://api.deepseek.com/v1",
    api_key="your-key",
    model="deepseek-reasoner",
)

# 透传 provider 原生 thinking；reasoning_effort 等其他参数也会原样传递
result = await client.chat(
    messages,
    thinking={"type": "enabled"},
    reasoning_effort="low",
)

# 解析思考内容
parsed = OpenAIClient.parse_thoughts(result.raw_response)
print("思考过程:", parsed["thought"])
print("最终答案:", parsed["answer"])
```

统一的 `thinking` 在 OpenAI 兼容协议上的翻译：强度字符串（`"low"`/`"xhigh"` 等）原样作为
`reasoning_effort` 发送；`thinking=False` 在官方 OpenAI 端点与 Ollama（默认端口 `:11434`）发
`reasoning_effort="none"`，其他端点发 `chat_template_kwargs.enable_thinking=False`。Ollama 的 `/v1`
只认 `reasoning_effort`，跑在其他端口时请显式传 `reasoning_effort="none"`。flexllm 不维护"型号 → 可用档位"表：
同一模型在不同部署下可用档位都可能不同，交给后端校验，不支持时明确报错而不是静默降档。

### Claude

```python
from flexllm import ClaudeClient

client = ClaudeClient(
    api_key="your-key",
    model="claude-sonnet-4-6",
)

# Claude 4.6+：自动转换为 adaptive thinking + output_config.effort
result = await client.chat(
    messages,
    reasoning_effort="low",
)

# 解析思考内容
parsed = ClaudeClient.parse_thoughts(result.raw_response)
print("思考过程:", parsed["thought"])
print("最终答案:", parsed["answer"])
```

`thinking="low"` 与 `reasoning_effort="low"` 等价。Claude 3.7/4.0-4.5 会把强度映射为
`budget_tokens`；4.6 默认 adaptive，但仍兼容整数预算；4.7+ 只接受 adaptive，整数预算会
明确报错。Claude 3.5 及更早版本不支持 extended thinking，省略参数即可正常调用。
Fable/Mythos 5 的 adaptive thinking 始终开启，不能用 `thinking=False`，应通过 effort
控制开销。

工具回合请把 `return_usage=True` 返回的 `result.assistant_message` 原样放入下一轮消息，
再追加工具结果。该字段保留 DeepSeek 的 `reasoning_content`、Claude 带签名的
thinking blocks 以及 Gemini 3 带 `thoughtSignature` 的原生 parts；用 `content + tool_calls`
自行重建会丢失必要的 provider 状态（Gemini 3 会退回官方占位签名，能跑通但模型看不到之前的推理）。

### Gemini

```python
from flexllm import GeminiClient

client = GeminiClient(
    api_key="your-key",
    model="gemini-3-flash-preview",
)

# 思考级别控制
result = await client.chat(
    messages,
    thinking="high",  # False / True / "minimal" / "low" / "medium" / "high" / int 预算
)
```

Gemini 3 发 `thinkingLevel`；Gemini 2.x 不支持级别，自动换算成 `thinkingBudget`。
`thinking=False` 发 `thinkingBudget=0`，Pro 系列不能关闭思考，API 会拒绝。工具调用、
多模态工具结果与代际差异见 [API 参考](api.md#geminiclient)。

---

## 错误处理

### 自动重试

```python
client = LLMClient(
    retry_times=3,      # 最大尝试次数（含首次调用）
    retry_delay=1.0,    # 退避基数（秒）
)
```

**可重试的错误**：429 限流、5xx 服务端错误、连接中断、超时。其他 4xx
（400/401/404 等）重试也不会成功，直接返回错误结果并保留响应体。

**退避策略**：

| 情况 | 等待时长 |
|------|----------|
| 响应带 `Retry-After` 头 | 以服务端给出的值为准，向上抖动 0~25% |
| 无 `Retry-After` | 指数退避 `retry_delay * 2**n`，equal jitter |

两种情况都以 60 秒为硬上限（抖动后也不越过），避免服务端返回 `Retry-After: 600`
时把整个批量任务拖死。

`Retry-After` 同时支持秒数（`Retry-After: 20`）与 HTTP-date 两种形式，格式
无法解析时退回指数退避。服务端明确告知配额恢复时间时按它等待，比本地猜测准确——
否则固定短间隔的几次重试会在 1 秒内打光，必然全部再吃 429。

抖动是必要的：批量场景下成百上千个并发请求会同时失败并收到相同的
`Retry-After`，不抖动则会在同一时刻齐发，把服务端再打挂一次。`Retry-After`
只向上抖动，因为早于服务端要求重试必然再吃一次限流。

### 进度条状态显示

批量处理时，进度条会实时显示重试和失败信息：

```
[▉▉▉▉▉▉▉▉▉▉          ] 50.0% (500/1000) ⚡ 25.3 req/s avg: 0.04s 💰 $0.0012 ↻12 ✗2
```

| 标记 | 说明 |
|------|------|
| `↻N` | 总重试次数（包括内部重试和 fallback 重试） |
| `✗N` | 最终失败的请求数 |

**错误警告**：首次遇到新错误类型时，会打印一次警告：
```
⚠️  新错误类型: timeout: Request timed out after 120s
```
相同错误类型后续出现不会重复打印。

### 批量处理错误

批量里单条失败是数据不是控制流：`chat_batch()` 不抛异常，返回等长同构的
`BatchResult`，失败项是 `content=None` 且带 `.error` 的同一种结果对象。

```python
results = await client.chat_batch(messages_list)

print(f"成功: {results.success_count}")
print(f"失败: {results.failed_count}")
print(f"缓存命中: {results.cached_count}")

for index, error in results.errors.items():
    print(f"第 {index} 条失败: {error}（HTTP {error.status_code}，可重试={error.retryable}）")

# 只重试可重试的那些
retry_indices = [i for i, e in results.errors.items() if e.retryable]
retried = await client.chat_batch([messages_list[i] for i in retry_indices])
```

失败项照常写进 checkpoint（`status="error"`），下次带同一个 `output_jsonl` 重跑时
只会重发这些条。需要 fail-fast 就显式调用 `results.raise_for_errors()`。

---

## 上下文管理

同一客户端的流式和非流式请求共享 HTTP 连接池；连续请求可以复用 TCP/TLS
连接。流结束或取消只释放当前响应，客户端退出时统一关闭连接池。服务端应用应
在服务生命周期内复用客户端，并在退出时调用 `aclose()`。必须在所属 event loop
关闭前完成 `aclose()`；之后可在新 loop 中再次使用该客户端，不支持多个 loop 并发
共用客户端。LLM 连接池不保存响应 Cookie，鉴权始终由调用参数指定。

```python
# 推荐：使用 async with 自动清理资源
async with LLMClient(...) as client:
    result = await client.chat(messages)

# 同步版本使用 with
with LLMClient(...) as client:
    result = client.chat_sync(messages)

# 手动清理（异步）
client = LLMClient(...)
try:
    result = await client.chat(messages)
finally:
    await client.aclose()

# 手动清理（同步）
client = LLMClient(...)
try:
    result = client.chat_sync(messages)
finally:
    client.close()
```

---

## 成本追踪

### 基本用法

批量处理时追踪成本：

```python
from flexllm import LLMClient

client = LLMClient(...)

# 方式1：成本报告随批量结果返回，不需要额外的返回形状开关
results = await client.chat_batch(messages_list)
cost_report = results.cost
print(f"总成本: ${cost_report.total_cost:.4f}")
print(f"总 tokens: {cost_report.total_tokens:,}")
print(f"平均成本/请求: ${cost_report.avg_cost_per_request:.6f}")

# 方式2：进度条实时显示成本
results = await client.chat_batch(
    messages_list,
    track_cost=True,  # 进度条显示 💰 $0.0012
)
```

> 旧接口的 `return_cost_report=True` 在多 endpoint 分布式批量下不返回成本报告——
> 0.16.x 就是这个行为（参数被接下来直接丢掉），为不破坏按旧形状解包的代码而保留到
> 0.18.0，只是现在会打一条 warning。要在 pool 上拿成本，用 `chat_batch().cost`。

### CostReport 属性

| 属性 | 说明 |
|------|------|
| `total_cost` | 总成本（美元） |
| `total_input_tokens` | 总输入 tokens |
| `total_output_tokens` | 总输出 tokens |
| `total_tokens` | 总 tokens |
| `request_count` | 请求数 |
| `avg_cost_per_request` | 平均成本/请求 |
| `avg_input_tokens` | 平均输入 tokens |
| `avg_output_tokens` | 平均输出 tokens |

### 预算控制

使用 `CostTrackerConfig` 设置预算限制：

```python
from flexllm import LLMClient, CostTrackerConfig

# 带预算控制的客户端
client = LLMClient(
    ...,
    cost_tracker=CostTrackerConfig.with_budget(
        limit=5.0,        # 硬限制：超过 $5 自动停止
        warning=4.0,      # 软限制：超过 $4 触发警告
        on_warning=lambda current, total: print(f"⚠️ 预算警告: ${current:.2f}/{total:.2f}")
    )
)

# 批量超预算不抛异常：停止发新请求，在途的收完照常返回，没发出的项带 .error
results = await client.chat_batch(messages_list)
print(results.cost.total_cost, results.failed_count)

# 单条 chat() 超预算则抛 BudgetExceededError
try:
    result = await client.chat(messages)
except BudgetExceededError as e:
    print(f"预算超限: {e}")
```

### 配置方式

```python
from flexllm import CostTrackerConfig

# 方式1：仅追踪（不限制预算）
config = CostTrackerConfig.tracking_only()

# 方式2：带预算控制
config = CostTrackerConfig.with_budget(
    limit=10.0,
    warning=8.0,
    on_warning=my_warning_handler,
)

# 方式3：禁用
config = CostTrackerConfig.disabled()

# 应用到客户端
client = LLMClient(..., cost_tracker=config)
```

### CLI 用法

```bash
# 进度条默认显示实时成本（track_cost=True）
flexllm batch input.jsonl -o output.jsonl

# 输出示例：
# [▉▉▉▉▉▉▉▉▉▉          ] 50.0% (50/100) ⚡ 2.5 req/s avg: 0.8s 💰 $0.0012
```

### 成本估算

成本基于 `flexllm/pricing.py` 中的模型定价表估算。支持的模型包括：

- OpenAI: gpt-4o, gpt-4o-mini, gpt-4-turbo, gpt-3.5-turbo 等
- Anthropic: claude-3.5-sonnet, claude-3-opus 等
- Google: gemini-2.0-flash, gemini-1.5-pro 等
- DeepSeek: deepseek-chat, deepseek-reasoner 等
- 其他: qwen, yi, llama 等主流模型

未在定价表中的模型会使用默认估算价格。

## 正向代理

目标 `base_url` 仅经某网关可达时（例如网关常驻 VPN），可显式指定正向代理。

不设 `proxy` 时，仍会沿用 `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` 环境变量
（底层 `trust_env=True`）。`proxy` 参数解决的是环境变量表达不了的场景：
**按 client / 按 endpoint 分别决定走不走代理**。

```python
from flexllm import LLMClient

# 单 endpoint
client = LLMClient(
    base_url="https://api.example.com/v1",
    api_key="sk-xxx",
    proxy="http://gateway:8080",
)

# 带认证（凭据由 aiohttp 从 URL 中提取，转为 Proxy-Authorization 头）
client = LLMClient(base_url="...", proxy="http://user:pass@gateway:8080")

# 多 endpoint：部分直连、部分经网关
client = LLMClient(
    endpoints=[
        {"base_url": "http://local-vllm:8000/v1"},                           # 直连
        {"base_url": "https://vpn-only/v1", "proxy": "http://gateway:8080"}, # 经网关
    ],
)

# 顶层 proxy 作为各 endpoint 的默认值，endpoint 级可覆盖
client = LLMClient(
    endpoints=[
        {"base_url": "https://a/v1"},                                  # 用 gw:8080
        {"base_url": "https://b/v1", "proxy": "http://gw2:9090"},      # 用 gw2:9090
    ],
    proxy="http://gw:8080",
)
```

配置文件中可为每个模型单独指定（`flexllm ask/batch` 等 CLI 命令走此路径）：

```yaml
models:
  - name: vpn-only-model
    base_url: https://vpn-only/v1
    api_key: sk-xxx
    proxy: http://gateway:8080
```

### SOCKS 代理

SOCKS 需要额外依赖：

```bash
pip install 'flexllm[socks]'   # 装 aiohttp-socks
```

```python
client = LLMClient(base_url="...", proxy="socks5://gateway:1080")
client = LLMClient(base_url="...", proxy="socks5://user:pass@gateway:1080")

# ssh -D 起的动态转发同样可用
client = LLMClient(base_url="...", proxy="socks5://127.0.0.1:1080")
```

| Scheme | 说明 |
|--------|------|
| `http://` `https://` | aiohttp 原生，无需额外依赖 |
| `socks5://` `socks4://` | 需 `flexllm[socks]` |
| `socks5h://` | 等价于 `socks5://`，自动规范化 |

**域名由代理解析**：SOCKS5 默认 `rdns=True`，目标域名原样交给代理侧解析，
不在本地解析。VPN 网关场景下这是关键——目标域名往往只有网关那侧能解析，
这也是 `socks5h://` 的语义，所以两者等价。

**未安装依赖时在构造时报错**，而不是发请求时才炸：

```python
LLMClient(base_url="...", proxy="socks5://gw:1080")
# ValueError: SOCKS 代理 'socks5://gw:1080' 需要额外依赖：pip install 'flexllm[socks]'
```

其他 scheme（`socks6://`、`ftp://` 等）一律在构造时拒绝。aiohttp **不校验
scheme**，给它未知 scheme 它会照样往该端口发 HTTP `CONNECT`，表现为难以定位的
连接错误——与其运行时以令人困惑的方式失败，不如构造时就拒绝。

> 实现差异：HTTP 代理走 aiohttp 的 per-request `proxy=` 参数，SOCKS 必须在
> connector 层建隧道。因此 SOCKS 的粒度是 per-client / per-endpoint（每个
> client 独占一个 connector），无法 per-request——这正好覆盖了按 endpoint
> 区分走不走代理的需求。

两种代理对流式（`chat_stream`）与非流式请求同样生效。流式请求复用
`ConcurrentRequester` 的 session 和 connector，保留独立的空闲超时；HTTP
代理仍由请求参数指定，SOCKS 由共享 connector 建立隧道。

**多模态图片/媒体下载也走代理**：`preprocess_msg=True` 时，消息里的图片/音频/
视频 URL 会被预处理下载并转 base64，这条下载链同样经 client 的 `proxy`。VPN
网关场景下目标模型与图床往往在同一内网，二者共用一个代理即可：

```python
client = LLMClient(base_url="https://vpn-only/v1", api_key="...", proxy="socks5://gateway:1080")
# 图片 URL 的下载也经 gateway:1080
await client.chat(messages=[
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://intranet/pic.png"}},
    ]},
], preprocess_msg=True)
```

实现上，图片下载 session 由预处理入口 `unified_messages_preprocess` 用
`create_proxied_session()` 建立，per-request 代理参数挂在 session 上
（`session_proxy_kwargs()`）贯穿传给各下载点，中间层无需改动。边界：直接调用底层
预处理函数且不传 `proxy` 时，退回 `HTTP_PROXY` 等环境变量。

### 图片/媒体磁盘缓存

下载的图片/媒体 URL 可缓存到本地磁盘，同一 URL 跨调用/跨进程复用、避免重复下载：

```python
# 默认不缓存（每次重新下载）
client = LLMClient(base_url="...", api_key="...")

# 开启磁盘缓存，默认路径 ~/.flexllm/cache/image_cache
client = LLMClient(base_url="...", api_key="...", cache_image=True)

# 自定义缓存目录
client = LLMClient(base_url="...", api_key="...", cache_image=True, cache_dir="/data/img_cache")
```

`cache_image` 默认 `False`（不缓存）；`cache_dir` 仅在开启时生效，`None` 时用默认
路径。client 持有并复用一个按此配置构建的处理器实例，批量预处理时跨消息共享内存/
磁盘缓存。
