# 13.4 条件路由与循环控制

审查一段代码，最多检查两轮。第一轮发现问题，修好以后再查一遍。第二轮还有问题，这时程序应该输出“通过”吗？

## 把停止和批准分开

一次审查有三个出口。检查确实通过时，才把 `approved` 设为 `True`。仍有问题且还剩轮次时，先修复再检查。轮次用完就把问题交给人处理。审查器无法给出有效结果时，也走人工复核。

![检查通过、修复后重查和转交人工的三条路径](../svg/chapter_langgraph_04_review_loop.svg)

先用两条机械规则测试路由。这个小程序只检查示例练习中的标记，它不会执行学生提交的代码。把下面的代码保存为 `review.py`，安装 `langgraph` 后就可以运行，无需模型账号。

```python
from typing import TypedDict
from langgraph.graph import START, END, StateGraph


class Review(TypedDict):
    code: str
    iteration: int
    max_iterations: int
    issues: list[str]
    approved: bool
    status: str


def analyze(state: Review) -> dict:
    issues = [tag for tag in ("TODO", "FIXME") if tag in state["code"]]
    return {"issues": issues, "iteration": state["iteration"] + 1,
            "status": "checked", "approved": False}


def route(state: Review) -> str:
    if state["status"] != "checked":
        return "manual_review"
    if not state["issues"]:
        return "approve"
    if state["iteration"] >= state["max_iterations"]:
        return "manual_review"
    return "fix"


def fix(state: Review) -> dict:
    return {"code": state["code"].replace("TODO", "done", 1)}


graph = StateGraph(Review)
graph.add_node("analyze", analyze)
graph.add_node("fix", fix)
graph.add_node("approve", lambda s: {"approved": True, "status": "approved"})
graph.add_node("manual_review", lambda s: {"approved": False, "status": "pending"})
graph.add_edge(START, "analyze")
graph.add_conditional_edges("analyze", route, {
    "fix": "fix", "approve": "approve", "manual_review": "manual_review"
})
graph.add_edge("fix", "analyze")
graph.add_edge("approve", END)
graph.add_edge("manual_review", END)
app = graph.compile()


def initial(code: str, limit: int = 2) -> Review:
    if limit < 1:
        raise ValueError("至少需要检查一轮")
    return {"code": code, "iteration": 0, "max_iterations": limit,
            "issues": [], "approved": False, "status": "new"}


for text in ("ok", "TODO", "FIXME"):
    result = app.invoke(initial(text))
    print(text, result["iteration"], result["status"], result["approved"])
```

| 输入 | 第一轮 | 第二轮 | 最终输出 |
|---|---|---|---|
| `ok` | 通过 | 无需再查 | `approved True` |
| `TODO` | 改成 `done` | 通过 | `approved True` |
| `FIXME` | 修复函数没有改动 | 仍有问题 | `pending False` |

为什么先检查问题列表，再检查次数？后两行都到达了第二轮，只有一行通过。把这两条判断对调，第二轮才修好的程序也会被送去人工复核。

把修复函数换成实际的模型调用时，保留这个测试。让审查节点在超时或返回格式错误时给出 `status="inconclusive"`。即使此时问题列表为空，路由仍会请求人工复核。实际的通过条件还应包含项目需要的测试，示例中的字符串检查只用来演示流程。

[LangGraph 图 API](https://docs.langchain.com/oss/python/langgraph/use-graph-api) 中还有图执行步数的限制。本例的轮次只统计 `analyze`，修复和退出节点也会消耗执行步数。

## 三种可复用的路由模式

| 模式 | 思路 | 典型场景 |
|------|------|---------|
| **单路选择（Routing）** | 按意图把请求路由到不同专业节点 | 客服按"技术/业务/投诉"分流 |
| **质量门控（Quality Gate）** | 输出前做质量检查，不达标回退重做 | 内容生成质量分 < 阈值则重写 |
| **并行汇聚（Map-Reduce）** | 用 `Send()` 动态创建并行分支，各自处理后汇聚 | 把大任务拆成子任务并行处理 |

单路选择返回一个节点名，并行分发可以返回多个 `Send` 对象。复杂的条件函数**先用单元测试覆盖每种输入组合**，再集成进图，能省掉大量调试时间。

## 调试路由

接在主程序后运行。检查三条不同路径，再单独测试一次无法判断的结果。

```python
for text, expected in [
    ("ok", ["analyze", "approve"]),
    ("TODO", ["analyze", "fix", "analyze", "approve"]),
    ("FIXME", ["analyze", "fix", "analyze", "manual_review"]),
]:
    events = app.stream(initial(text), stream_mode="updates")
    assert [node for event in events for node in event] == expected

assert route({**initial("ok"), "status": "inconclusive"}) == "manual_review"
assert app.invoke(initial("TODO", 1))["approved"] is False
```

---

## 小结

条件路由关键技巧：
- **条件函数**返回字符串，标识下一个节点
- **循环控制**必须设最大迭代次数，防无限循环
- **状态跟踪**在 State 中记录迭代次数与完成标志

---

*下一节：[13.5 Human-in-the-Loop：人机协作](./05_human_in_the_loop.md)*
