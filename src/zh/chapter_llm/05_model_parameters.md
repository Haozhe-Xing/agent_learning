# 2.5 Token、采样与回答长度

你让助教从一页笔记里整理五道题，屏幕上却只出现四道半。先别急着改提示词。假设模型这次一共能读写 1,024 个词元，对话和系统指令已占 700 个，笔记占 200 个。还剩多少给答案？

![上下两条表示同一个 1024 词元窗口。笔记从 200 缩到 144，回答空间从 124 增到 180。](../svg/context_allowance.svg)

**还剩 124 个。** 如果五道题需要 180 个位置，笔记就要缩短至少 56 个。实际请求还可能带上工具说明、检索结果和消息格式，占用空间也要一起算。即使窗口还有空位，单次输出上限也可能先到。

## 文本怎样切成词元

词元（token）是模型读写文本的单位。一个常用的单词可能只有一个词元，开头多出的空格也可能和它合在一起。中文的一个字有时会被切成几段字节。可以用下面的小实验检查，先猜 `book` 和 ` book` 的编号是否相同。

安装好 `tiktoken` 后，试着把第三个字符串换成自己的名字。这里固定用一种编码来比较。估算实际请求时要选和模型对应的分词器。

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
for text in ("book", " book", "图书馆", "123456", "12.34"):
    ids = enc.encode(text)
    pieces = [enc.decode_single_token_bytes(i) for i in ids]
    assert b"".join(pieces).decode("utf-8") == text
    print(repr(text), len(ids), ids, pieces)
```

看最后一列。单个词元未必能单独解码成一个完整的字，所以先把所有字节拼回去，再解码。数字、标点和换行也可以这样检查。

图片要另外算。做一道假设题，某个系统把图像分成 512 × 512 的小块，边缘不足一块也按一块算，每张图收 85 个单位，每块另收 170 个。1,920 × 1,080 的截图横向要 4 块，纵向要 **3** 块。总量是 `85 + 4 × 3 × 170 = 2125`。裁掉底部 56 像素恰好少一排，但如果题目的最后一行在里面呢？先看清裁掉了什么，再考虑节省。这里的规则只用于练习。

## 算一笔费用

假设输入每百万词元 2 元，输出每百万词元 8 元。回答比输入短，为什么反而可能更贵？

```python
def cost(inputs, outputs, in_rate=2, out_rate=8):
    return (inputs * in_rate + outputs * out_rate) / 1_000_000

print(cost(900, 124))              # 0.002792
print(cost(500, 3000) * 1000 * 30)  # 750.0
```

第一行的输出费用是 992 个百万分之一元，低于输入的 1800。把 124 改成 226 再运行一次，输出费用就超过了输入。第二行按另一种任务估算 30 天的总费用。核对账单时用实际用量，别把允许的最大长度当成实际输出。

## 下一步选哪个词

假设下一步只有 A、B、C 三种选择，原始概率分别是 60%、30%、10%。图中第二行和第三行都从第一行单独开始。

![降低温度后三个候选仍在。单独使用 top-p 0.8 后只剩 A 和 B。](../svg/chapter_llm_05_params_cheatsheet.svg)

- **温度**改变概率的集中程度。对正温度 `T`，把每个概率取 `1/T` 次方，再除以总和。温度为 0.5 时，权重比变成 36∶9∶1，A 的概率约为 78%。温度为零通常单独处理，选分数最高的词元。即使如此，重复请求也可能有差异。
- **Top-p** 先把概率从大到小排，保留累计概率刚好达到或超过阈值的最短一段。取 0.8 时，光选 A 只有 0.6，加上 B 就有 0.9。两者重新分配后，A 占三分之二。

你能找到一个阈值，让候选集合里只有 A 吗？

```python
def distribution(T=1.0, p=1.0):
    if T < 0 or not 0 < p <= 1:
        raise ValueError((T, p))
    if T == 0:
        return {"A": 1.0}
    weights = {k: (v / 6) ** (1 / T) for k, v in zip("ABC", (6, 3, 1))}
    kept = {}
    for k, w in weights.items():  # A, B, C
        kept[k] = w
        if sum(kept.values()) >= p * sum(weights.values()):
            break
    return {k: round(w / sum(kept.values()), 4) for k, w in kept.items()}

print(distribution(T=0.5))
print(distribution(p=0.8))
assert distribution(p=0.5) == {"A": 1.0}
```

## 给不同任务设置参数

你要从一张通知里提取闭馆时间。第一次返回 `18:00`，第二次写成了“下午六点”。两次意思都对，只有前一种写法能直接填进表格。可以先试低温度，再给程序加一个格式检查。给通知拟标题时，则可以多取几个候选，让编辑自己挑。

| 设置 | 能改变什么 | 怎么检查 |
| --- | --- | --- |
| 输出上限，如 `max_tokens` | 一次最多生成多少词元 | 检查停止原因。有些模型还把推理用量计入上限 |
| `stop` | 遇到约定的分隔串时结束 | 用正文中也含分隔串的例子试试，避免误截 |
| `n` | 一次要几份候选 | 核算所有候选的用量。不同候选也可能重复 |
| `presence_penalty` | 对出现过的词元施加一次惩罚 | 看新话题是否增多，专有名词有没有被换掉 |
| `frequency_penalty` | 惩罚随出现次数累积 | 留意姓名、单位和代码标识符是否被误改 |

下面的两个任务共用一个调用函数。先用本地的模拟回复练习处理失败。接入 [2.4 的模型客户端](./04_api_basics.md) 时，传入支持相应参数的调用函数和模型名，按接口约定调整字段。

```python
import re
from types import SimpleNamespace

def ask(call, model, task, prompt):
    presets = {"time": (0.1, 32), "headline": (0.8, 120)}
    temperature, limit = presets[task]
    result = call(model=model, messages=[{"role": "user", "content": prompt}],
                  temperature=temperature, max_tokens=limit)
    choice = result.choices[0]
    if choice.finish_reason != "stop":
        raise ValueError(choice.finish_reason)
    text = (choice.message.content or "").strip()
    if task == "time" and not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", text):
        raise ValueError(text)
    return text

def mock(**kwargs):
    reply = SimpleNamespace(content="18:00")
    return SimpleNamespace(choices=[SimpleNamespace(message=reply, finish_reason="stop")])

print(ask(mock, "demo", "time", "Closes at six pm. Return HH:MM."))
```

把模拟回复改成 `28:00`，再试 `19:00`。前者会被程序拦下，后者却能通过。要抓住第二个错误，还得回到原通知核对时间。这是[第 6 章](../chapter_rag/01_rag_concepts.md)要解决的问题。

下一节读[模型选型](./06_foundation_model_landscape.md)。
