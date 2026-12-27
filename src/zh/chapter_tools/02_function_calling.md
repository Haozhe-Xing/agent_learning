# 3.2 Function Calling 机制

北京和上海，哪座城市更暖和？模型可以在同一轮提出两次 `get_weather` 请求。如果上海的查询先完成，你怎么知道这条结果对应哪次请求？

**先找调用编号。** 函数名告诉程序要做什么，调用编号告诉程序结果属于哪一次请求。我们先看单次调用，再用 [2.4 节的两种接口](../chapter_llm/04_api_basics.md)查两座城市。

![Function Calling 完整流程](../svg/chapter_tools_02_function_calling_flow.svg)

## 一次调用经过哪五步 {#完整流程5-步}

1. 开发者声明工具名、用途和参数格式。
2. 应用把用户的问题和可用工具一起交给模型。
3. 模型可以直接回答，也可以提出一次或多次调用。
4. 应用检查权限和参数，然后执行允许的操作。
5. 应用把每次调用的结果交回模型。模型可能给出答案，也可能还需要别的工具。

![Function Calling 流程](../svg/chapter_tools_02_function_calling.svg)

> 动画用简图展示两轮调用。邮件步骤只做模拟，真实发送前要单独确认。下面是一轮 Chat Completions 消息的关键字段，注意两处相同的调用标识。

```json
[{"role":"assistant","tool_calls":[{"id":"w1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Guangzhou\"}"}}]},
 {"role":"tool","tool_call_id":"w1","content":"25 C, light rain"}]
```
>
> <a href="../animations/function_calling.html" target="_blank" style="display:inline-block;padding:8px 16px;background:#9C27B0;color:white;border-radius:6px;text-decoration:none;font-weight:bold;">▶ 打开 Function Calling 交互动画</a>

![Function Calling 五步流程，返回结果后如需继续调用则回到模型决策](../svg/chapter_tools_02_fc_flow.svg)

## 先跑一次，再把上海的数据拿掉

在仓库根目录运行以下命令。脚本只用 Python 标准库。`replay` 模拟模型的回复，`get_weather` 查的是本地样例数据。即使环境里配有密钥，运行这两条命令也不会联网。

```bash
python3 examples/chapter03/weather_tools.py
python3 examples/chapter03/weather_tools.py --missing
```

第一遍，北京 15°C，上海 18°C，两种接口都回答上海比北京高 3°C。第二遍，观察 `call_bj` 和 `call_sh`。北京的结果还在，上海那条变成了 `{"error": "No sample for this city"}`。缺一条数据就没法比较，程序也不会把缺失值当作 0°C。

| 追踪同一次上海查询 | Responses API | Chat Completions |
|---|---|---|
| 工具名写在哪 | `tools[0]["name"]` | `tools[0]["function"]["name"]` |
| 从哪里取参数 | `item.arguments` | `call.function.arguments` |
| 哪个编号用于配对 | `item.call_id` 为 `call_sh` | `call.id` 为 `call_sh` |
| 怎么回传 | `type="function_call_output"`，`call_id="call_sh"` | `role="tool"`，`tool_call_id="call_sh"` |
| 结果放在哪 | `output` | `content` |

### 两个接口共用一个天气工具

下面的代码直接取自 `examples/chapter03/weather_tools.py`。先看 `FUNCTION` 在两个工具列表里的位置。Responses 把名称、描述和参数放在工具的第一层，Chat Completions 多包了一层 `function`。两者传来的 `arguments` 都是 JSON 字符串，需要先解析。

```python
{{#include ../../../examples/chapter03/weather_tools.py:weather}}
```

[严格模式](https://developers.openai.com/api/docs/guides/function-calling#strict-mode)约束参数的形状。这里显式开启 `strict`，在每个对象里禁止额外字段，并把所有属性列入 `required`。即使 `{"city":"London"}` 完全符合格式，也不能保证资料里有伦敦。应用仍要决定能执行哪些函数、怎样处理查不到的城市。

### 谁负责并发

`parallel_tool_calls=True` 允许模型在一轮里提出多个请求。下面的线程池负责把两个查询提交给工作线程。先把任务全部提交，再按编号取结果。即使上海先查完，它也一直对应 `call_sh`。

```python
{{#include ../../../examples/chapter03/weather_tools.py:batch}}
```

这里最多同时跑两个查询，整道题最多执行四次函数调用。查两个城市用掉两次。编号缺失、重复或整批会超出预算时，应用会在执行这一批之前停下。查本地字典用不上线程池，这里是为了演示等候多个独立查询时如何配对。接真实服务时，还要给每个请求设超时，并限制任务总耗时。

### Responses 如何接着上一轮查

假设模型先说“我来查一下”，又提出两次调用。`output_text` 有文字，任务却还没结束。下面先检查响应状态，再用 `history.extend(response.output)` 保留本轮所有输出，最后才筛出要执行的 `function_call`。

```python
{{#include ../../../examples/chapter03/weather_tools.py:responses}}
```

试着在上海这条模拟请求中找出两个编号。

```json
{
  "type": "function_call",
  "id": "fc_Shanghai",
  "call_id": "call_sh",
  "name": "get_weather",
  "arguments": "{\"city\": \"Shanghai\"}"
}
```

`fc_Shanghai` 是输出项的 `id`，回填 `function_call_output` 时用的是 `call_id`，也就是 `call_sh`。每次调用都要有一条结果。下一轮还可能有新调用，所以要继续检查。

我们让应用自己维护历史，设置了 `store=False`。如果输出里有 `reasoning` 项，连同里面的加密内容一起按原顺序传回即可。助手消息上的 `phase` 也要保留。标为 `commentary` 的文字只是进度提示，所以最后拼接答案时要跳过它。参见 OpenAI 的[函数调用流程](https://developers.openai.com/api/docs/guides/function-calling)和[推理项续接说明](https://developers.openai.com/api/docs/guides/reasoning)。

### Chat Completions 如何处理同一批查询

这次调用请求都在助手消息的 `tool_calls` 里。先追加完整的助手消息，再为每个 `call.id` 追加一条带 `tool_call_id` 的工具消息。只保存 `message.content` 会丢掉请求本身。

```python
{{#include ../../../examples/chapter03/weather_tools.py:chat}}
```

两段代码里的 `create` 都是传进来的函数。脚本传入 `replay`，所以可以离线跑。要对接 SDK，可以使用 [2.4 节](../chapter_llm/04_api_basics.md)配置好的 `client`，在仓库根目录选择下面一种写法。取消注释后会向模型发送真实请求，可能产生费用。温度仍取自本地样例，查询结果会发给模型。

```python
from examples.chapter03.weather_tools import QUESTION, run_chat, run_responses

# print(run_responses(client.responses.create, QUESTION))
# print(run_chat(client.chat.completions.create, QUESTION))
```

真实模型可以分两轮查询，编号和措辞也会变化。两种接口的示例模型沿用[官方函数调用指南](https://developers.openai.com/api/docs/guides/function-calling)。换模型时，先查清它在哪个接口支持工具调用，再检查推理参数是否可用。

## 何时继续，何时停下

| 遇到的情况 | 应用怎么做 |
|---|---|
| 查询独立的两座城市 | 可以在同一轮执行，收齐结果再交回模型 |
| 先查天气，再视情况发邮件 | 分轮处理。可设 `parallel_tool_calls=False` 限制每轮最多一次调用，应用还要验证查询结果和发送授权 |
| 城市查不到、参数缺失或查询超时 | 把简短的错误放进该次调用的结果里，保留其他查询的结果 |
| 模型拒绝、响应被截断、调用编号有问题 | 停下来报告原因，避免执行不完整或无法配对的指令 |

默认的 `tool_choice="auto"` 让模型决定是否需要调用工具。`"none"` 禁用工具，`"required"` 要求至少一次调用。如果只想确保第一轮查询，后面记得恢复 `"auto"`，给模型直接回答的机会。要指定函数时，Responses 用 `{"type":"function","name":"get_weather"}`，Chat Completions 用 `{"type":"function","function":{"name":"get_weather"}}`。

## 动手检查

试着把 `WEATHER` 里的北京温度改成 19，再跑第一条命令。两种接口都应该回答北京高 1°C。改回 15 后，在仓库根目录运行测试。

```bash
python3 -m unittest examples.chapter03.test_weather_tools
```

测试还会让北京的查询等一等，直到上海的查询开始返回数据。可以打开 `test_out_of_order_workers_keep_their_ids`，看看它怎样验证配对。

---

## Function Calling 与 MCP 的关系

本例中，模型通过 Function Calling 提出查询，应用直接执行本地的 `get_weather`。如果天气数据由 MCP 服务器提供，应用也可以通过 [MCP 工具协议](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)的 `tools/list` 发现工具，用 `tools/call` 请求查询。

这时有两次配对。MCP 客户端用 JSON-RPC 的 `id` 找到服务器的回复。应用再用模型给出的调用编号，把结果交回相应的对话。详见[第 19.1 节](../chapter_19_protocol/01_mcp_protocol.md)。

---

## 📝 动手练习

在继续阅读之前，试着回答以下问题（不要急着写代码，先用自然语言思考）：

**练习 1**：如果要给 Agent 添加一个"当前时间"工具，它的 Schema 应该包含哪些信息？description 中应该说明什么？

<details>
<summary>参考答案</summary>

一个好的"当前时间"工具定义需要包含：

- **工具名**：例如 `get_current_time`，让模型一眼知道它是获取当前时间。
- **使用时机**：当用户问"现在几点""今天几号""当前日期"等问题时调用。
- **参数设计**：如果只返回本地当前时间，可以无参数；如果支持时区，则需要 `timezone` 参数。
- **返回格式**：例如返回日期、时间、时区和星期，方便模型组织回答。

关键点：即使工具没有参数，也要明确告诉模型"这个工具不需要用户提供额外信息"。

</details>

**练习 2**：下面的工具描述有什么问题？LLM 可能犯什么错？

```json
{"description": "处理邮件相关的事情"}
```

<details>
<summary>参考答案</summary>

问题太多了：
- 太模糊 —— "处理邮件"可能指发送、读取、删除、归档……LLM 不知道具体做什么
- 没有说明何时使用 vs 何时不使用
- 没有参数描述

更好的版本可以这样写：向指定邮箱发送邮件；仅在用户明确要求发送时调用；不适用于查询邮件或管理邮箱。

</details>

---

## 小结

调试时沿着同一个编号看三处。模型提出了什么调用？应用实际查到了什么？下一次请求里能否同时找到原调用和对应结果？[第 3.5 节](./05_practice_search_calc.md)会把两个独立的查询换成有先后依赖的搜索和计算。

---

*下一节：[3.3 自定义工具的设计与实现](./03_custom_tools.md)*
