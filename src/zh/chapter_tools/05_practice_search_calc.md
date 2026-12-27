# 3.5 实战：搜索引擎 + 计算器 Agent

地球到月球平均有多远？光在真空中走完这段距离要多久？先想一想，如果还没拿到距离，能填好除法的被除数吗？

![先读距离，再统一单位、计算和回答](../svg/chapter_tools_05_search_calc.svg)

本节用本地资料卡代替互联网搜索，用固定的回复函数模拟模型。这样每次都能检查同一段对话，无需密钥。在仓库根目录运行以下命令，去掉 `--demo` 可交互输入算式。

```bash
python3 examples/chapter03/search_calc_agent.py --demo
```

| 轮次 | 应用交回的观察 | 下一步 |
|---|---|---|
| 1 | `search_web` 返回 Moon fact card，384400 km | 千米乘 1000 换成米，再除以真空光速 |
| 2 | `calculate` 返回 1.282220… | 引用资料卡，回答单程约 1.28 秒 |

这里的光速是已知常数 299792458 米/秒。两次调用有数据依赖，必须分轮。独立的两座城市天气查询可以一起提出。`parallel_tool_calls=True` 只允许一次提出多项调用，下面的循环仍逐个执行。真正并发需要应用另行调度。

## 从算式到数值

与附录 F.4 一样，我们只读懂一小部分表达式。先限制字符数和语法树大小，再逐层检查数字、运算和数学函数。试试 `sqrt(81) + 4`、列表和 `2**1000`。只有第一项能得到 13。禁用内置名称不能让动态执行任意表达式变得安全。处理不可信输入还应在隔离环境里限制时间和内存。

```python
{{#include ../../../examples/chapter03/search_calc_agent.py:arithmetic}}
```

模型只负责提出算式，应用决定允许哪些操作。可以把上面的教学实现与参考工程的[受限计算器](https://github.com/Haozhe-Xing/agent_learning/blob/main/reference-agent/src/reference_agent/tools/calculator.py)作比较。两者都检查语法树，但对幂指数的限制不同。用 Python 3.10 或更高版本在仓库根目录运行下面的命令，无需 API 密钥。

```bash
python -m pip install ./reference-agent
python -c "from reference_agent.tools.calculator import safe_eval; assert safe_eval('sqrt(144) + 2 ** 3') == 20"
```

## 单位和资料来源

1 km 是 1000 m。即使米和千克的倍率都是 1，也不能在长度和质量间换算。温度要先消去偏移量再换单位，所以 0°C 对应 32°F。搜索函数只返回本地样例，没找到就返回空列表。接入搜索服务时应保留来源、处理超时，并区分无匹配与请求失败。

```python
{{#include ../../../examples/chapter03/search_calc_agent.py:tools}}
```

## 声明参数，再检查实参

这里使用 [Chat Completions 函数调用](https://developers.openai.com/api/docs/guides/function-calling/)。严格模式下列出所有必填字段，`additionalProperties: false` 只禁止多余字段。宿主还要检查工具名、类型、范围和单位。把返回条数改为 11，应该收到错误消息。

```python
{{#include ../../../examples/chapter03/search_calc_agent.py:schema}}
```

## 一轮调用怎样接到下一轮

先保存助手的整条消息，再为每次调用追加一条工具消息。两个工具都叫 `calculate` 时，靠 `id` 和 `tool_call_id` 对应。参数是 JSON 字符串，解析后才是字典。最多走八轮是本例的预算。工具报错可以换参数再试，演示脚本会提示检查输入并停下。

```python
{{#include ../../../examples/chapter03/search_calc_agent.py:loop}}
```

换成模型时，给 `SearchCalcAgent` 传入下面的适配函数。它只负责把 SDK 响应转换成上面使用的字典。离线练习继续用 `recorded_reply`。

```python
def model_reply(messages, tools):
    choice = client.chat.completions.create(
        model="gpt-4.1-mini", messages=messages, tools=tools,
        parallel_tool_calls=False).choices[0]
    if choice.finish_reason not in ("stop", "tool_calls"):
        raise RuntimeError(choice.finish_reason)
    return choice.message.model_dump(exclude_none=True)
```

**自测**　把资料卡改成假设距离 300000 km。第二轮表达式应以 300000 开头，结果约 1.00 秒。若仍得到 1.28 秒，检查计算参数是不是从上轮消息中读出的。

---

*下一节：[3.6 论文解读：工具学习前沿进展](./06_paper_readings.md)*
