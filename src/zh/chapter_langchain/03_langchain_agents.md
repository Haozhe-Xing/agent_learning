# 12.3 使用 LangChain 构建 Agent

用 LangChain v1 的 `create_agent` 组合模型、工具和系统提示。模型提出工具调用，运行时执行工具并把结果加回消息，直到模型返回答案。运行示例前请设置 `OPENAI_API_KEY`。

**只看最后那个 20，你能确定工具真的运行了吗？** 模型自己也会做这道加法。下面是一次成功调用可能留下的四条消息。

![用户问 12 加 8。模型请求 add，工具返回 20，模型再写出最终回答。](../svg/tool_message_trace.svg)

```bash
python -m pip install "langchain>=1,<2" "langchain-openai>=1,<2"
```

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


agent = create_agent(
    ChatOpenAI(model="gpt-4.1-mini"),
    tools=[add],
    system_prompt="Use the add tool to answer addition questions.",
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What is 12 plus 8?"}]},
    config={"recursion_limit": 12},
)
print(result["messages"][-1].content)
```

把最后一行的 `print` 换成下面的循环。先找出调用 `add` 的请求，再看它后面有没有一条工具消息，内容是 20。

```python
for message in result["messages"]:
    print(message.type, message.content)
    if getattr(message, "tool_calls", None):
        print(message.tool_calls)
```

工具函数的类型注解决定参数 Schema，docstring 帮助模型选择工具。Agent 的输入和结果都包含 `messages`。这个示例的 `recursion_limit` 限制图执行步数。需要跨调用保留会话时，见 [12.5 客服实战](./05_practice_customer_service.md)。需要自定义状态和路由时，见 [第 13 章](../chapter_langgraph/README.md)。
