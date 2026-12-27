# 2.4 模型 API 调用入门

想直接和助手聊天？先看[三种网页版的使用方法](../getting_started/first_chat.md)。如果你要让自己的程序去问，跳到[第一次调用三家 API](#first-request)。

同一个问题，为什么有的示例读 `response.output_text`，有的读 `choices[0].message.content`？它们调用了不同的接口。OpenAI 在[迁移指南](https://developers.openai.com/api/docs/guides/migrate-to-responses)中建议新项目使用 Responses，已有的 Chat Completions 项目可以继续用。

| 要看什么 | Responses API | Chat Completions |
|---|---|---|
| Python 调用 | `client.responses.create(input=...)` | `client.chat.completions.create(messages=...)` |
| 读取普通文本 | `response.output_text` | `response.choices[0].message.content` |
| 找到工具调用 | 遍历 `response.output`，找 `function_call` 项 | 读助手消息的 `tool_calls` |
| 怎么交回结果 | 用 `call_id` 配对 `function_call_output` | 用 `tool_call_id` 配对工具消息 |
| 自己维护历史 | 按原顺序追加整轮 `response.output` | 追加完整的助手消息 |

选模型时要单独核对工具支持。比如 [GPT-6.2 Astra 和 Sol](https://developers.openai.com/api/docs/changelog) 能在两种接口生成文本，调用工具时要用 Responses。旧教程里的 [Assistants API](https://developers.openai.com/api/docs/assistants/migration) 已于 2026 年 8 月 26 日停用。

**先离线试试。** 在仓库根目录运行下面的命令。它用本地数据回答“北京和上海哪个更暖和”，只需 Python 标准库。找到两行 `call_sh`，看看上海的结果分别放在哪个字段里。[第 3.2 节](../chapter_tools/02_function_calling.md)会拆开这两次调用。

```bash
python3 examples/chapter03/weather_tools.py
```

![模型 API 调用流程与最佳实践](../svg/chapter_llm_04_api_basics.svg)

## 用 Python 问同一个问题 {#first-request}

网页版的对话记录不会自动出现在下面的新请求里。试着把“图书馆几点开门”的背景也写进代码。只选一家，展开后把完整代码保存为 `ask.py`。

1. 使用 Python 3.11，在同一环境里安装所选 SDK。打开对应的开发者平台，先确认账号资格、可用模型和计费。聊天会员和开发者额度分开查看。
2. 在运行脚本的终端或编辑器里配置对应的密钥环境变量。不要把密钥粘到聊天框、代码或截图里。只读代码可以跳过这一步。
3. 运行 `python3 ask.py` 会向所选服务发送练习文字，可能产生费用。下面只发送一次问题，不会上传图片，也不会连接你的图书馆。

<details>
<summary>OpenAI · Responses API</summary>

[创建密钥](https://platform.openai.com/api-keys) · [官方入门](https://developers.openai.com/api/docs/quickstart) · [计费说明](https://help.openai.com/en/articles/9039756-billing-settings-in-chatgpt-vs-platform)

密钥变量　`OPENAI_API_KEY`

```bash
python3 -m pip install -U openai
```

```python
from openai import OpenAI

question = (
    "图书馆平时 08:00 开馆，仅本周六改为 09:00。"
    "正门外有全天可用的还书箱。"
    "本周六 08:30 能还书吗？能进馆吗？请分别回答。"
)
reply = OpenAI().responses.create(
    model="gpt-6.3-astra", input=question, store=False
)
if reply.status != "completed" or not reply.output_text:
    raise RuntimeError(f"No complete text answer ({reply.status})")
print(reply.output_text)
```

</details>

<details>
<summary>Anthropic Claude · Messages API</summary>

[开发者平台](https://platform.claude.com/) · [Python SDK](https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python) · [模型 ID](https://platform.claude.com/docs/en/models/overview)

密钥变量　`ANTHROPIC_API_KEY`

```bash
python3 -m pip install -U anthropic
```

```python
from anthropic import Anthropic

question = (
    "图书馆平时 08:00 开馆，仅本周六改为 09:00。"
    "正门外有全天可用的还书箱。"
    "本周六 08:30 能还书吗？能进馆吗？请分别回答。"
)
reply = Anthropic().messages.create(
    model="claude-haiku-5-5",
    max_tokens=1024,
    messages=[{"role": "user", "content": question}],
)
parts = [block.text for block in reply.content if block.type == "text"]
if reply.stop_reason != "end_turn" or not parts:
    raise RuntimeError(f"No complete text answer ({reply.stop_reason})")
print("\n".join(parts))
```

</details>

<details>
<summary>Google Gemini · Interactions API</summary>

请先查看 [Google 的使用条件](https://aistudio.google.com/docs/terms)。AI Studio 和 Gemini API 要求用户年满 18 岁，限支持地区及专业或商业用途，并对面向未成年人的应用有限制。学生读者可以只读代码。

[管理密钥](https://aistudio.google.com/apikey) · [官方入门](https://aistudio.google.com/docs/get-started)

密钥变量　`GEMINI_API_KEY`

```bash
python3 -m pip install -U google-genai
```

```python
import os
from google import genai

question = (
    "图书馆平时 08:00 开馆，仅本周六改为 09:00。"
    "正门外有全天可用的还书箱。"
    "本周六 08:30 能还书吗？能进馆吗？请分别回答。"
)
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
reply = client.interactions.create(
    model="gemini-helium", input=question
)
if reply.status != "completed" or not reply.output_text:
    raise RuntimeError(f"No complete text answer ({reply.status})")
print(reply.output_text)
```

</details>

**先核对内容。** 八点半可以在室外还书，九点才能进馆。删掉“正门外有全天可用的还书箱”再试，程序就缺少判断能否还书的依据。重复运行可能再次计费。

**再核对字段。** 这两个使用 `input` 的示例都从 `output_text` 取文本。Claude 的 `content` 是一组内容块，例子把所有文本块按顺序读出来。若提示找不到模型，请先核对开发者平台中你能使用的模型 ID 和接口。若提示缺少密钥，检查运行脚本的进程能否读到对应变量，不要打印密钥。

下面继续用 OpenAI 演示如何维护对话历史。只想试另外两家，可以在这里停下。

## 环境准备

下面的 SDK 示例会向在线服务发送请求，可能产生费用。只做离线练习可以跳过环境配置。

```bash
python3 -m pip install -U openai python-dotenv
```

把 `OPENAI_API_KEY` 设为环境变量，或者在本地 `.env` 文件中单独加一行 `OPENAI_API_KEY=你的密钥`。保留文件里的其他配置，别把密钥提交到仓库。

```python
# config.py：统一的配置管理
import os
from dotenv import load_dotenv

load_dotenv()  # 从 .env 文件加载环境变量

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("请设置 OPENAI_API_KEY 环境变量")
```

## 一个问题，两种写法

下面沿用 [OpenAI 快速入门](https://developers.openai.com/api/docs/quickstart)和[函数调用指南](https://developers.openai.com/api/docs/guides/function-calling)里的模型组合。把上一段保存为 `config.py`，再把下面的代码放在同一目录。示例默认调用 Responses。要试 Chat Completions，改为只运行第二条 `print`。

```python
from openai import OpenAI
from config import OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)


def simple_response(message: str) -> str:
    response = client.responses.create(
        model="gpt-6.3-astra", input=message, store=False
    )
    if response.status != "completed" or not response.output_text.strip():
        raise RuntimeError(f"No complete text answer ({response.status})")
    return response.output_text


def simple_chat(message: str) -> str:
    response = client.chat.completions.create(
        model="gpt-5.6-terra", reasoning_effort="none",
        messages=[{"role": "user", "content": message}]
    )
    choice = response.choices[0]
    if choice.finish_reason != "stop" or not (choice.message.content or "").strip():
        raise RuntimeError(f"No complete text answer ({choice.finish_reason})")
    return choice.message.content


question = "用一句话解释什么是 Python 的 GIL。"
print(simple_response(question))
# print(simple_chat(question))
```

这里没有提供工具，所以我们只接受完整的文本回答。加上工具后，第一轮的 `output_text` 可能是空字符串，`output` 里却已经有两条查询请求。也可能先出现一句“我来查一下”。这时要先处理调用，再读最终回答。手动续接对话时，按顺序保留[推理项和其他输出项](https://developers.openai.com/api/docs/guides/reasoning)。

接下来的多轮、流式和重试示例沿用 Chat Completions。`ChatSession` 只保存纯文本对话。接入工具时要连同助手发起的调用一起保存。

## 多轮对话管理

在 Agent 开发中，维护对话历史是关键：

```python
class ChatSession:
    """管理多轮对话历史的简单封装"""
    
    def __init__(self, system_prompt: str = None, model: str = "gpt-5.6-terra"):
        self.model = model
        self.messages = []
        
        if system_prompt:
            self.messages.append({
                "role": "system",
                "content": system_prompt
            })
    
    def chat(self, user_message: str) -> str:
        """发送消息并获取回复"""
        # 添加用户消息
        self.messages.append({
            "role": "user",
            "content": user_message
        })
        
        # 调用 API
        response = client.chat.completions.create(
            model=self.model,
            messages=self.messages
        )
        
        # 获取回复
        assistant_message = response.choices[0].message.content
        
        # 保存到历史
        self.messages.append({
            "role": "assistant",
            "content": assistant_message
        })
        
        return assistant_message
    
    def clear_history(self):
        """清除对话历史（保留 system prompt）"""
        system_msgs = [m for m in self.messages if m["role"] == "system"]
        self.messages = system_msgs
    
    def get_history(self) -> list:
        """获取对话历史"""
        return [m for m in self.messages if m["role"] != "system"]

# 使用示例
session = ChatSession(
    system_prompt="你是一位专业的 Python 编程导师，讲解要简洁易懂。"
)

# 多轮对话
questions = [
    "什么是装饰器？",
    "能给一个实际的使用例子吗？",
    "如何给装饰器传参数？"
]

for q in questions:
    print(f"\n用户：{q}")
    answer = session.chat(q)
    print(f"助手：{answer}")
```

## 流式输出：实时显示生成内容

流式输出让用户体验更好——不用等模型全部生成完再显示：

```python
def stream_chat(message: str, system: str = None) -> str:
    """流式输出，实时打印生成内容"""
    
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": message})
    
    # stream=True 开启流式模式
    stream = client.chat.completions.create(
        model="gpt-5.6-terra", reasoning_effort="none",
        messages=messages,
        stream=True
    )
    
    full_response = ""
    print("助手：", end="", flush=True)
    
    for chunk in stream:
        # 每个 chunk 包含一小段文本
        if chunk.choices and chunk.choices[0].delta.content is not None:
            content = chunk.choices[0].delta.content
            print(content, end="", flush=True)
            full_response += content
    
    print()  # 换行
    return full_response

# 测试流式输出
result = stream_chat("写一首关于 Python 的短诗")
print(f"\n完整内容（{len(result)} 字）")
```

```python
# 异步流式输出（生产环境推荐）
import asyncio
from openai import AsyncOpenAI

async_client = AsyncOpenAI()

async def async_stream_chat(message: str) -> str:
    """异步流式输出"""
    stream = await async_client.chat.completions.create(
        model="gpt-5.6-terra", reasoning_effort="none",
        messages=[{"role": "user", "content": message}],
        stream=True
    )
    
    full_response = ""
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content is not None:
            content = chunk.choices[0].delta.content
            print(content, end="", flush=True)
            full_response += content
    
    return full_response

# 运行异步函数
asyncio.run(async_stream_chat("解释一下什么是异步编程"))
```

## 错误处理：生产环境必备

这里由应用负责重试，用 [SDK 的重试选项](https://github.com/openai/openai-python#retries)关掉内层重试。三次尝试包括首次请求。连续收到 429 时只等两次，分别等 1 秒、2 秒。400 表示应先检查请求，原样重发没有帮助。

```python
from openai import OpenAI, APIStatusError, APIConnectionError, APITimeoutError
import time


def robust_chat(message, max_attempts=3, retry_delay=1.0, *, api=None, sleep=time.sleep):
    if max_attempts < 1 or retry_delay < 0:
        raise ValueError("Invalid retry policy")
    api = (api or OpenAI()).with_options(max_retries=0)
    for attempt in range(1, max_attempts + 1):
        try:
            response = api.chat.completions.create(
                model="gpt-5.6-terra", reasoning_effort="none", timeout=30,
                messages=[{"role": "user", "content": message}])
            return response.choices[0].message.content
        except APITimeoutError as exc:
            reason = "timeout"
            cause = exc
        except APIConnectionError as exc:
            reason = "connection"
            cause = exc
        except APIStatusError as exc:
            if exc.status_code != 429 and not 500 <= exc.status_code < 600:
                raise
            reason = f"HTTP {exc.status_code}"
            cause = exc
        if attempt == max_attempts:
            raise RuntimeError(f"{reason} after {attempt} attempts") from cause
        sleep(retry_delay * 2 ** (attempt - 1))

# 使用示例
try:
    result = robust_chat("你好，今天天气怎么样？")
    print(result)
except RuntimeError as e:
    print(f"调用失败：{e}")
```

## 调用开源模型：Ollama 本地部署

如果不想依赖付费 API，可以使用开源模型本地运行：

```bash
# 安装 Ollama（本地模型运行框架）
# macOS/Linux:
curl -fsSL https://ollama.ai/install.sh | sh

# 拉取并运行模型
ollama pull llama4
ollama run llama4
```

```python
# Ollama 兼容 OpenAI API 格式！
from openai import OpenAI

# 指向本地 Ollama 服务
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # Ollama 不需要真实 API Key
)

def chat_with_ollama(message: str, model: str = "llama4") -> str:
    """调用本地 Ollama 模型"""
    response = ollama_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": message}]
    )
    return response.choices[0].message.content

# 使用方式完全相同！
result = chat_with_ollama("你好，介绍一下自己")
print(result)
```

## 调用国内模型：以通义千问为例

```python
# 通义千问 / DashScope 兼容 OpenAI 格式
import os
from openai import OpenAI

qwen_client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

def chat_with_qwen(message: str) -> str:
    response = qwen_client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": message}]
    )
    return response.choices[0].message.content

# 智谱 AI（GLM 系列）
zhipu_client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)

# 百川 AI
baichuan_client = OpenAI(
    api_key=os.getenv("BAICHUAN_API_KEY"),
    base_url="https://api.baichuan-ai.com/v1"
)
```

## 完整的 LLM 调用封装

下面封装的是 Chat Completions。OpenAI 的[输出预算参数](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)用 `max_completion_tokens`，其中也计入推理 token。这个分支保留模型默认的采样设置。其他服务采用各自支持的参数，接入时还要核对实际端点。

```python
from enum import Enum
from dataclasses import dataclass
from openai import OpenAI
from typing import Optional, Generator
import os

class ModelProvider(Enum):
    OPENAI = "openai"
    OLLAMA = "ollama"
    QWEN = "qwen"
    DEEPSEEK = "deepseek"
    ZHIPU = "zhipu"

@dataclass
class LLMConfig:
    provider: ModelProvider
    model: str
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout: int = 30

class UnifiedLLMClient:
    """统一的 LLM 调用客户端，支持多个提供商"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = self._create_client()
    
    def _create_client(self) -> OpenAI:
        """根据配置创建对应的客户端"""
        configs = {
            ModelProvider.OPENAI: {
                "api_key": os.getenv("OPENAI_API_KEY"),
                "base_url": None
            },
            ModelProvider.OLLAMA: {
                "api_key": "ollama",
                "base_url": "http://localhost:11434/v1"
            },
            ModelProvider.QWEN: {
                "api_key": os.getenv("DASHSCOPE_API_KEY"),
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
            },
            ModelProvider.DEEPSEEK: {
                "api_key": os.getenv("DEEPSEEK_API_KEY"),
                "base_url": "https://api.deepseek.com"
            },
            ModelProvider.ZHIPU: {
                "api_key": os.getenv("ZHIPU_API_KEY"),
                "base_url": "https://open.bigmodel.cn/api/paas/v4/"
            }
        }
        
        provider_config = configs[self.config.provider]
        return OpenAI(**{k: v for k, v in provider_config.items() if v is not None})
    
    def chat(self, messages: list, stream: bool = False):
        """统一的对话接口"""
        kwargs = {
            "model": self.config.model,
            "messages": messages,
            "stream": stream,
            "timeout": self.config.timeout,
        }
        if self.config.provider == ModelProvider.OPENAI:
            kwargs["max_completion_tokens"] = self.config.max_tokens
        else:
            kwargs["temperature"] = self.config.temperature
            kwargs["max_tokens"] = self.config.max_tokens
        
        return self.client.chat.completions.create(**kwargs)
    
    def simple_chat(self, message: str, system: str = None) -> str:
        """简单的单轮对话"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": message})
        
        response = self.chat(messages)
        return response.choices[0].message.content

# 使用示例
# 使用 OpenAI
openai_llm = UnifiedLLMClient(LLMConfig(
    provider=ModelProvider.OPENAI,
    model="gpt-5.6-terra"
))

# 使用本地 Ollama
local_llm = UnifiedLLMClient(LLMConfig(
    provider=ModelProvider.OLLAMA,
    model="llama4",
    temperature=0.5
))

# 无论哪个提供商，接口完全一致
result = openai_llm.simple_chat("Python 和 JavaScript 的主要区别是什么？")
print(result)
```

---

## 小结

本节掌握了 LLM API 调用的核心技能：

| 技能 | 要点 |
|------|------|
| 基础调用 | Responses 接收 `input`，Chat Completions 接收 `messages` |
| 多轮对话 | 手动管理时，分别追加整轮 `output` 或完整的助手消息 |
| 流式输出 | `stream=True`，迭代 chunks |
| 错误处理 | 重试机制 + 指数退避 |
| 多模型支持 | 分别检查端点、工具调用和参数支持 |

下一节，我们深入了解影响模型输出的关键参数。

---

*上一节：[2.3 Few-shot / Zero-shot / Chain-of-Thought 提示策略](./03_prompting_strategies.md)*

*下一节：[2.5 Token、Temperature 与模型参数详解](./05_model_parameters.md)*
