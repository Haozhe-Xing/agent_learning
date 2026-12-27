# 6.7 进阶 RAG：GraphRAG 与 Agentic RAG 工程实战

小林拿着两条通知去问助手。A 写着主馆周六 18 点关门，B 写着东分馆考试周周六 20 点关门。她想知道主馆在考试周的安排。第一轮检索失败了，接下来可以改两件事。

- **改变资料的组织方式。** 把分馆、通知和适用日期之间的关系存成图，沿着关系找原文。这是 GraphRAG 可以用上的地方。
- **改变下一次搜索。** 找到的证据缺了日期或馆名，就把缺的条件写进下一次查询。控制器根据当前结果决定下一步。这是 Agentic RAG 的一种做法。

两种方法可以一起用。先用三条通知走一遍，再决定要不要为整座图书馆建图。

## 一、GraphRAG 怎样保留关系

### 从一条通知画出三条边

把 [6.5 的 C](./05_practice_qa_agent.md) 当作一个节点。给它连上三条有方向的边。

```text
C ── 适用分馆 ──→ 主馆
C ── 生效日期 ──→ 2026-05-16
C ── 闭馆时间 ──→ 21:00
```

先找指向主馆的通知，再核对同一份通知的生效日期，最后读它的闭馆时间。若把 20 点直接挂在“图书馆”这个节点上，就无法追查时间属于哪家分馆、哪一天。保留通知编号和原文位置，让每条关系都可复查。对于这三个固定字段，一次表连接或过滤已经足够。

- **局部检索（Local）**　问“主馆的考试周通知由哪个部门发布？”可以从主馆出发，沿发布关系查邻居，回到通知原文。图中没有发布部门时要继续查资料。
- **全局检索（Global）**　问“各分馆考试周调整了哪些服务？”需要覆盖许多通知。可以将相互关联的节点分组，先读各组摘要，再合并有出处的共同点。若要准确统计分馆数，应回到去重后的记录计数。

### 可选实验　用 Microsoft GraphRAG 比较两种查询

按 [GraphRAG 入门指南](https://microsoft.github.io/graphrag/get_started/) 的命令行形式，在新建的空目录里安装 `graphrag`，运行 `graphrag init`。把允许用于实验的纯文本放在 `input/`，每份注明编号。按本机生成的 `settings.yaml` 和本地环境设置模型与凭证，保留密钥在仓库之外。先核对本机 `graphrag query --help` 的参数。建图和提问都会调用所配置的模型，可能产生费用。

运行 `graphrag index` 后比较下面两个问题。少量练习通知适合手算，未必足以形成有意义的社区。记录实际提取到的实体、遗漏的边、调用次数和耗时。换一批资料时要重新测量。

```bash
graphrag query "各分馆做了哪些调整？" --method global
graphrag query "通知 C 适用于哪家分馆？" --method local
```

### 可选实验　LightRAG 增量导入

资料经常更新时，可以比较增量插入与重新建图各花多少时间。安装 `lightrag-hku`，从[项目示例](https://github.com/HKUDS/LightRAG/blob/main/examples/lightrag_openai_demo.py)选取与你的版本匹配的模型调用函数 `llm` 和嵌入函数 `embed`。把已有的练习目录传给 `work_dir`。下面的异步函数返回四种模式生成的结果。它需要真实适配器，不在离线练习中调用。

```python
from lightrag import LightRAG, QueryParam


async def compare(documents, question, llm, embed, work_dir):
    rag = LightRAG(working_dir=work_dir, llm_model_func=llm, embedding_func=embed)
    await rag.initialize_storages()
    try:
        for text in documents:
            await rag.ainsert(text)
        answers = {}
        for mode in ("naive", "local", "global", "hybrid"):
            answers[mode] = await rag.aquery(question, param=QueryParam(mode=mode))
        return answers
    finally:
        await rag.finalize_storages()
```

比较 `naive`、`local`、`global` 和 `hybrid` 时用相同的问题。把每条答案都标上可以核对的证据。再加入一份修订通知，检查旧时间是否仍被当作有效时间。增量插入本身不会替你解决公告冲突。

## 二、Agentic RAG 什么时候再查一次

![第一次查广义问题，遇到缺口后缩小范围，有证据才回答。](../svg/chapter_rag_07_agentic_rag.svg)

先明确任务。计算两个时间相差多少小时，只要把时刻告诉程序就够了。要查某天的开放时间，必须先检索。我们把这个已经确定需要查询的任务交给四个步骤。

| 步骤 | 怎样处理这次问题 |
| --- | --- |
| 写查询 | 先查考试周周六，再加上主馆，最后查公告栏 |
| 取候选 | 来源编号相同只留一份，保留前几轮找到的其他资料 |
| 评估证据 | 馆名和日期都符合才算。两个有效时间冲突时请读者查更正通知 |
| 给出结果 | 时间唯一就列出时间和证据。三轮都没找到就说明资料不足 |

### 在电脑上完整走一遍

直接运行 `python3 examples/chapter06/agentic_rag.py`。这个例子只用 Python 标准库，用事先列出的检索结果模拟搜索。先看 `demo_search`，猜猜第一次查到的 A、B 会不会让程序停下。每个来源编号在本例中只代表一份固定通知。

```python
"""Run from this directory with python3 agentic_rag.py. No network or model."""
from typing import TypedDict


class State(TypedDict):
    site: str
    day: str
    attempts: int
    seen: dict
    status: str
    final_answer: str
    sources: list


def initial(site="main", day="exam-sat"):
    return State(site=site, day=day, attempts=0, seen={}, status="missing",
                 final_answer="", sources=[])


def retrieve(state, search):
    site, day = state["site"], state["day"]
    queries = [f"library {day}", f"{site} {day}", f"bulletin {site} {day}"]
    attempt = state["attempts"]
    seen = state["seen"].copy()
    for source, branch, period, hour in search(queries[attempt]):
        seen[source] = (branch, period, hour)
    return {**state, "attempts": attempt + 1, "seen": seen}


def assess(state):
    facts = {key: hour for key, (where, when, hour) in state["seen"].items()
             if (where, when) == (state["site"], state["day"])}
    if not facts:
        status = "missing"
    elif len(set(facts.values())) > 1:
        status = "conflict"
    else:
        status = "supported"
    return {**state, "status": status, "sources": sorted(facts)}


def route(state):
    if state["status"] == "missing" and state["attempts"] < 3:
        return "retrieve"
    return "finish"


def finish(state):
    if state["status"] == "supported":
        hour = state["seen"][state["sources"][0]][2]
        refs = " ".join(f"[{key}]" for key in state["sources"])
        answer = f"{hour:02d}:00 {refs}"
    elif state["status"] == "conflict":
        answer = "Conflicting notices. Check for a correction."
    else:
        answer = "No matching notice found."
    return {**state, "final_answer": answer}


def answer(search, site="main", day="exam-sat"):
    state = initial(site, day)
    while route(state) == "retrieve":
        state = assess(retrieve(state, search))
    return finish(state)


def demo_search(query):
    rows = {
        "library exam-sat": [("A", "main", "regular-sat", 18),
                             ("B", "east", "exam-sat", 20)],
        "main exam-sat": [("C", "main", "exam-sat", 21)],
    }
    return rows.get(query, [])


if __name__ == "__main__":
    for day in ("exam-sat", "sun"):
        result = answer(demo_search, day=day)
        print(day, result["attempts"], result["final_answer"])
```

第一次问考试周周六，第二次问周日。请核对输出中的检索次数。

```text
exam-sat 2 21:00 [C]
sun 3 No matching notice found.
```

每执行一次 `retrieve` 就把 `attempts` 加 1，哪怕一条记录都没有。初次查询加两次重试，共三次。请把 `("D", "main", "exam-sat", 18)` 和 C 放在同一个结果列表里。第二轮会停下，`status` 变为 `conflict`，`sources` 里保留 C 和 D，程序不会擅自选择较晚的时间。这个判断只针对已经看到的记录，不能排除还有未检索到的更正公告。

### 把同一个程序接到 LangGraph

下面是可选的第二种运行方法。安装兼容当前 Python 版本的 `langgraph`，将代码另存到 `agentic_rag.py` 旁边。按 [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) 把前面的函数连成图。`assess` 之后的条件边决定下一步。图的两个出口都通过 `finish` 返回 `final_answer`。参见[第 13 章](../chapter_langgraph/README.md)。

```python
from langgraph.graph import START, END, StateGraph
from agentic_rag import State, initial, retrieve, assess, route, finish, demo_search


def build_graph(search):
    graph = StateGraph(State)
    graph.add_node("retrieve", lambda state: retrieve(state, search))
    graph.add_node("assess", assess)
    graph.add_node("finish", finish)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "assess")
    graph.add_conditional_edges("assess", route, {
        "retrieve": "retrieve", "finish": "finish",
    })
    graph.add_edge("finish", END)
    return graph.compile()


app = build_graph(demo_search)
assert app.invoke(initial())["final_answer"] == "21:00 [C]"
assert app.invoke(initial(day="sun"))["attempts"] == 3
```

### 什么时候让模型参与

下面四个函数展示另一种实现方式。问题不再限于图书馆，模型可以辅助选择是否检索、改写问题、判断资料是否足够和组织带引文的答案。它们是独立的接口示例，未接入上面的模拟搜索。使用 [6.5 的客户端配置](./05_practice_qa_agent.md)，另选支持 JSON 对象输出的模型。调用会发送所给文字并产生费用。

<details>
<summary>查看四个模型调用示例</summary>

```python
import json
import os
from openai import OpenAI

client = OpenAI()
model = os.environ["QA_CHAT_MODEL"]

# ── 组件 1：检索决策器 ───────────────────────────────────────────
def should_retrieve(question: str, history: list[dict]) -> bool:
    """判断当前问题是否需要检索。"""
    prompt = f"""判断以下问题是否需要查外部文档。
【不需要】简单计算、通用常识、用户已给出全部计算输入
【需要】涉及特定领域/公司内部/时效性信息、需要精确数据或引用
对话历史：{json.dumps(history[-3:], ensure_ascii=False)}
问题：{question}
只回复 YES/NO。"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    return (resp.choices[0].message.content or "").strip().upper() != "NO"


# ── 组件 2：查询改写器 ───────────────────────────────────────────
def rewrite_query(question: str, context: str = "") -> list[str]:
    """改写为 2-3 个更利于检索的查询变体。"""
    prompt = f"""将问题改写为 2-3 个检索查询变体。
要求：去掉口语化、覆盖不同侧面、每行一个、无编号。
背景：{context}
问题：{question}"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    variants = (resp.choices[0].message.content or "").splitlines()
    return [q.strip() for q in variants if q.strip()][:3] or [question]


# ── 组件 3：检索质量评估器 ───────────────────────────────────────
def evaluate_retrieval(question: str, docs: list[str]) -> dict:
    """评估检索结果是否足以回答问题，返回 {relevance, sufficiency, missing}。"""
    prompt = f"""评估检索结果是否足以回答问题。
问题：{question}
文档：{chr(10).join(docs[:5])}
返回 JSON：{{"relevance": 0-10, "sufficiency": bool, "missing": "缺失信息"}}"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    verdict = json.loads(resp.choices[0].message.content or "{}")
    if not isinstance(verdict, dict) or type(verdict.get("sufficiency")) is not bool:
        raise ValueError("Expected a boolean sufficiency field")
    return verdict


# ── 组件 4：带引用的答案生成器 ───────────────────────────────────
def generate_with_citation(question: str, docs: list[dict]) -> dict:
    """基于检索文档生成带 [数字] 引用的答案。"""
    docs_text = "\n".join(
        f"[{i}] {d['source']} p.{d.get('page','?')}\n{d['content']}"
        for i, d in enumerate(docs, 1)
    )
    prompt = f"""基于以下参考文档回答问题。
要求：引用时用 [数字] 标注；文档不足时明确说明；不凭空添加信息。
{docs_text}
问题：{question}"""
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}]
    )
    return {
        "final_answer": resp.choices[0].message.content,
        "candidates": [f"{d['source']} p.{d.get('page','?')}" for d in docs]
    }
```

</details>

实际接入时，先保留原问题中的馆名、日期、数量，再改写措辞。把检索结果转成带 `source` 和 `content` 的记录。评估和生成必须看到同一批材料。`candidates` 列出交给模型的候选，不能充当已核验的引文。逐条核对模型输出的序号能否在这批原文中找到依据。需要时效性的数据应按规则强制检索。不要让模型的一句“够了”替代日期检查、权限检查或尝试次数上限。

## 三、如何选择数据源

![按事实、关系、全局主题或时效要求选择数据源，检查证据后再回答。](../svg/chapter_rag_07_hybrid_routing.svg)

| 问题 | 先查哪里 | 怎样验收 |
| --- | --- | --- |
| 这份通知提到哪天？ | 原文或普通向量索引 | 原文能否直接支持日期 |
| 哪个部门管理这家分馆？ | 关系图与出处 | 每条边能否回到对应记录 |
| 各馆都改了哪些服务？ | 分组摘要与原文 | 是否漏掉小分馆，是否重复计数 |
| 现在临时闭馆了吗？ | 获准访问的实时公告 | 是否为同一分馆、正确时区、当前有效版本 |

组合时先决定查哪些源，再合并出处。生成式图查询有时只返回答案字符串，要单独取得支撑材料后才能交给上面的引文函数。把一段自动生成的摘要当作原文，会丢失核查依据。

| 调整项 | 先试什么 | 记录什么 |
| --- | --- | --- |
| 取回数量 | 前 3 条与前 5 条 | 支撑证据的命中率、无关段落数 |
| 改写 | 原问题和两个改写 | 是否保留时间与地点，多查到哪些来源 |
| 对照方案 | 固定检索、图检索、按需重查 | 回答正确率、引文有效率、费用和延迟 |

## 练习

1. 找一组允许分享的公告，用相同的问题比较 LightRAG 的几种查询模式。列出支持结论的原文，指出哪一条资料改变了答案。
2. 商品说明书、历史客服对话和实时库存分别适合什么问题？如果历史对话说有货，今天的库存显示为零，你会引用哪一条记录？
3. 一段程序在查“公司最新营收”时偶尔跳过检索。它把是否查询完全交给模型，提示只写了“需要查资料吗？”怎样复现并修复？
4. 图谱把“东馆”和“东分馆”写成两个节点。合并前要查哪些证据？

<details>
<summary>核对思路</summary>

第 1 题应固定资料与问题，保存各次结果和出处。第 2 题用说明书查规格，历史对话找处理记录，实时库存判断当前数量，并核对商品编号和时间。第 3 题记录实际返回值，测试 `YES`、`NO`、无效回复和超时。仅凭提示词不能断言模型一定答错。先用业务规则要求“最新营收”查询有日期的权威来源，缺少资料就拒绝给数值。第 4 题用机构编号、地址和生效时期核对别名，信息不足就保留两个节点。

</details>

延伸阅读　[25.6 视频理解与多模态 RAG](../chapter_25_multimodal/06_video_and_multimodal_rag.md)

[上一节　6.6 论文选读](./06_paper_readings.md)　·　[返回第 6 章](./README.md)
