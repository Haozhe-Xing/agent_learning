# 2.4 Model API Basics

To chat in a browser, try the [web app walkthrough](../getting_started/first_chat.md). To ask from a program, jump to [your first request with any of the three APIs](#first-request).

Why does one example read `response.output_text` while another reads `choices[0].message.content`? They use different APIs. OpenAI’s [migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses) recommends Responses for new projects. Existing Chat Completions integrations remain supported.

| What to look for | Responses API | Chat Completions |
|---|---|---|
| Python call | `client.responses.create(input=...)` | `client.chat.completions.create(messages=...)` |
| Plain text | `response.output_text` | `response.choices[0].message.content` |
| Function requests | Items of type `function_call` in `response.output` | The assistant message’s `tool_calls` |
| Returning a result | Match `function_call_output` by `call_id` | Match the tool message by `tool_call_id` |
| History you manage | Append every item in `response.output` in order | Append the complete assistant message |

Check tool support separately. For example, [GPT-6.2 Astra and Sol](https://developers.openai.com/api/docs/changelog) can generate text on either endpoint and require Responses for tool calls. The [Assistants API](https://developers.openai.com/api/docs/assistants/migration) found in older tutorials was retired on August 26, 2026.

**Try it offline first.** From the repository root, run the following command to compare two sample temperatures using only the Python standard library. Find both lines containing `call_sh`. Which field holds Shanghai’s result in each case? [Section 3.2](../chapter_tools/02_function_calling.md) walks through the two exchanges.

```bash
python3 examples/chapter03/weather_tools.py
```

![Model API Call Flow and Best Practices](../svg/chapter_llm_04_api_basics.svg)

## Ask the same question from Python {#first-request}

A new API request has no automatic access to your web chat. Include the library notice in the question. Choose one provider and save its complete example as `ask.py`.

1. Use Python 3.11 and install the SDK into the environment that will run the script. Check eligibility, available models and billing on the developer platform. API credits and chat subscriptions are managed separately.
2. Set the provider’s API key as an environment variable in your terminal or editor. Keep keys out of chat messages, source code and screenshots. You can read the examples without a key.
3. Running `python3 ask.py` sends the sample text to the provider and may incur charges. Each example asks one question. It sends no images and doesn’t contact your library.

<details>
<summary>OpenAI · Responses API</summary>

[API keys](https://platform.openai.com/api-keys) · [Quickstart](https://developers.openai.com/api/docs/quickstart) · [Billing](https://help.openai.com/en/articles/9039756-billing-settings-in-chatgpt-vs-platform)

Key variable　`OPENAI_API_KEY`

```bash
python3 -m pip install -U openai
```

```python
from openai import OpenAI

question = (
    "The library opens at 08:00 daily, except at 09:00 this Saturday. "
    "There is a 24-hour book drop outside the main entrance. "
    "At 08:30 this Saturday, can I return a book? Can I go inside? "
    "Answer separately."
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

[Developer console](https://platform.claude.com/) · [Python SDK](https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python) · [Model IDs](https://platform.claude.com/docs/en/models/overview)

Key variable　`ANTHROPIC_API_KEY`

```bash
python3 -m pip install -U anthropic
```

```python
from anthropic import Anthropic

question = (
    "The library opens at 08:00 daily, except at 09:00 this Saturday. "
    "There is a 24-hour book drop outside the main entrance. "
    "At 08:30 this Saturday, can I return a book? Can I go inside? "
    "Answer separately."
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

Check [Google’s terms](https://aistudio.google.com/docs/terms) first. AI Studio and the Gemini API require users to be at least 18, are limited to supported regions and professional or business use, and restrict applications accessible to minors. Students can study the code without running it.

[API keys](https://aistudio.google.com/apikey) · [Quickstart](https://aistudio.google.com/docs/get-started)

Key variable　`GEMINI_API_KEY`

```bash
python3 -m pip install -U google-genai
```

```python
import os
from google import genai

question = (
    "The library opens at 08:00 daily, except at 09:00 this Saturday. "
    "There is a 24-hour book drop outside the main entrance. "
    "At 08:30 this Saturday, can I return a book? Can I go inside? "
    "Answer separately."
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

**Check the answer.** You can return a book outside at 8:30 and enter at nine. What if you remove the sentence about the book drop? Now the assistant has too little evidence to answer the returns question. Another run may incur another charge.

**Check the fields.** Both examples that pass `input` read `output_text`. Claude returns a list of content blocks. The example reads all the text blocks in order. If a model is unavailable, check its ID and supported endpoint in your developer account. For a missing key, check whether the running process can see the environment variable without printing its value.

The rest of the walkthrough uses OpenAI for conversation history. If you only wanted to try Claude or Gemini, you can stop here.

## Environment Setup

The SDK examples below send requests to an online service and may incur charges. Skip this setup for the offline exercise.

```bash
python3 -m pip install -U openai python-dotenv
```

Set the `OPENAI_API_KEY` environment variable or add a line such as `OPENAI_API_KEY=your-key` to a local `.env` file. Keep the other settings intact and leave credentials out of version control.

```python
# config.py: Centralized configuration management
import os
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("Please set the OPENAI_API_KEY environment variable")
```

## One question, two calls

These examples follow the model choices in the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart) and [function calling guide](https://developers.openai.com/api/docs/guides/function-calling). Save the previous block as `config.py` and put this script in the same directory. The example calls Responses by default. To try Chat Completions, run just the second `print` statement.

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


question = "Explain Python's GIL in one sentence."
print(simple_response(question))
# print(simple_chat(question))
```

These functions expect a complete text answer because we supplied no tools. With tools enabled, `output_text` might be empty or say “Let me check” while `output` already contains two requests. Handle those calls before looking for the final answer. If you keep the history yourself, retain [reasoning items and the other outputs](https://developers.openai.com/api/docs/guides/reasoning) in order.

The conversation, streaming and retry examples below use Chat Completions. This `ChatSession` handles plain text only. When adding tools, also preserve the calls in the assistant message.

## Multi-Turn Conversation Management

In Agent development, maintaining conversation history is key:

```python
class ChatSession:
    """Simple wrapper for managing multi-turn conversation history"""
    
    def __init__(self, system_prompt: str = None, model: str = "gpt-5.6-terra"):
        self.model = model
        self.messages = []
        
        if system_prompt:
            self.messages.append({
                "role": "system",
                "content": system_prompt
            })
    
    def chat(self, user_message: str) -> str:
        """Send a message and get a reply"""
        # Add user message
        self.messages.append({
            "role": "user",
            "content": user_message
        })
        
        # Call the API
        response = client.chat.completions.create(
            model=self.model,
            messages=self.messages
        )
        
        # Get the reply
        assistant_message = response.choices[0].message.content
        
        # Save to history
        self.messages.append({
            "role": "assistant",
            "content": assistant_message
        })
        
        return assistant_message
    
    def clear_history(self):
        """Clear conversation history (keep the system prompt)"""
        system_msgs = [m for m in self.messages if m["role"] == "system"]
        self.messages = system_msgs
    
    def get_history(self) -> list:
        """Get conversation history"""
        return [m for m in self.messages if m["role"] != "system"]

# Usage example
session = ChatSession(
    system_prompt="You are a professional Python programming tutor. Keep explanations concise and easy to understand."
)

# Multi-turn conversation
questions = [
    "What is a decorator?",
    "Can you give a practical usage example?",
    "How do you pass parameters to a decorator?"
]

for q in questions:
    print(f"\nUser: {q}")
    answer = session.chat(q)
    print(f"Assistant: {answer}")
```

## Streaming Output: Display Generated Content in Real Time

Streaming output improves user experience — no need to wait for the model to finish generating before displaying:

```python
def stream_chat(message: str, system: str = None) -> str:
    """Streaming output — print generated content in real time"""
    
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": message})
    
    # stream=True enables streaming mode
    stream = client.chat.completions.create(
        model="gpt-5.6-terra", reasoning_effort="none",
        messages=messages,
        stream=True
    )
    
    full_response = ""
    print("Assistant: ", end="", flush=True)
    
    for chunk in stream:
        # Each chunk contains a small piece of text
        if chunk.choices and chunk.choices[0].delta.content is not None:
            content = chunk.choices[0].delta.content
            print(content, end="", flush=True)
            full_response += content
    
    print()  # New line
    return full_response

# Test streaming output
result = stream_chat("Write a short poem about Python")
print(f"\nFull content ({len(result)} characters)")
```

```python
# Async streaming output (recommended for production)
import asyncio
from openai import AsyncOpenAI

async_client = AsyncOpenAI()

async def async_stream_chat(message: str) -> str:
    """Async streaming output"""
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

# Run the async function
asyncio.run(async_stream_chat("Explain what asynchronous programming is"))
```

## Error Handling: Essential for Production

Let the application own retries by disabling [SDK retries](https://github.com/openai/openai-python#retries). Three attempts include the initial request. Three consecutive 429 responses incur just two waits, one second and two seconds. A 400 calls for correcting the request first.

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

# Usage example
try:
    result = robust_chat("Hello! How are you today?")
    print(result)
except RuntimeError as e:
    print(f"Call failed: {e}")
```

## Calling Open-Source Models: Ollama Local Deployment

If you don't want to rely on a paid API, you can run open-source models locally:

```bash
# Install Ollama (local model runtime framework)
# macOS/Linux:
curl -fsSL https://ollama.ai/install.sh | sh

# Pull and run a model
ollama pull llama4
ollama run llama4
```

```python
# Ollama is compatible with the OpenAI API format!
from openai import OpenAI

# Point to the local Ollama service
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # Ollama doesn't need a real API Key
)

def chat_with_ollama(message: str, model: str = "llama4") -> str:
    """Call a local Ollama model"""
    response = ollama_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": message}]
    )
    return response.choices[0].message.content

# Usage is exactly the same!
result = chat_with_ollama("Hello, introduce yourself")
print(result)
```

## Calling Other Models: DeepSeek and More

```python
# DeepSeek — excellent cost-performance ratio
import os
from openai import OpenAI

deepseek_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

def chat_with_deepseek(message: str) -> str:
    response = deepseek_client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": message}]
    )
    return response.choices[0].message.content
```

## Complete LLM Call Wrapper

This wrapper targets Chat Completions. For OpenAI, [`max_completion_tokens`](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) includes reasoning tokens and the wrapper leaves sampling at the model default. Check parameter support on each provider’s endpoint.

```python
from enum import Enum
from dataclasses import dataclass
from openai import OpenAI
from typing import Optional
import os

class ModelProvider(Enum):
    OPENAI = "openai"
    OLLAMA = "ollama"
    DEEPSEEK = "deepseek"
    QWEN = "qwen"

@dataclass
class LLMConfig:
    provider: ModelProvider
    model: str
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout: int = 30

class UnifiedLLMClient:
    """Unified LLM call client supporting multiple providers"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = self._create_client()
    
    def _create_client(self) -> OpenAI:
        """Create the corresponding client based on configuration"""
        configs = {
            ModelProvider.OPENAI: {
                "api_key": os.getenv("OPENAI_API_KEY"),
                "base_url": None
            },
            ModelProvider.OLLAMA: {
                "api_key": "ollama",
                "base_url": "http://localhost:11434/v1"
            },
            ModelProvider.DEEPSEEK: {
                "api_key": os.getenv("DEEPSEEK_API_KEY"),
                "base_url": "https://api.deepseek.com"
            },
            ModelProvider.QWEN: {
                "api_key": os.getenv("DASHSCOPE_API_KEY"),
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
            },
        }
        
        provider_config = configs[self.config.provider]
        return OpenAI(**{k: v for k, v in provider_config.items() if v is not None})
    
    def chat(self, messages: list, stream: bool = False):
        """Unified conversation interface"""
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
        """Simple single-turn conversation"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": message})
        
        response = self.chat(messages)
        return response.choices[0].message.content

# Usage examples
# Using OpenAI
openai_llm = UnifiedLLMClient(LLMConfig(
    provider=ModelProvider.OPENAI,
    model="gpt-5.6-terra"
))

# Using local Ollama
local_llm = UnifiedLLMClient(LLMConfig(
    provider=ModelProvider.OLLAMA,
    model="llama4",
    temperature=0.5
))

# Regardless of provider, the interface is identical
result = openai_llm.simple_chat("What are the main differences between Python and JavaScript?")
print(result)
```

---

## Summary

This section covered the core skills for LLM API calls:

| Skill | Key Points |
|-------|-----------|
| Basic call | Responses takes `input`. Chat Completions takes `messages`. |
| Multi-turn conversation | Preserve all output items or the full assistant message when managing history. |
| Streaming output | `stream=True`, iterate over chunks |
| Error handling | Retry mechanism + exponential backoff |
| Multiple models | Check each endpoint, tool and parameter for compatibility. |

In the next section, we'll dive into the key parameters that affect model output.

---

*Next section: [2.5 Tokens, Temperature, and Model Parameters Explained](./05_model_parameters.md)*