# 13.5 Human-in-the-Loop：人机协作

读者问：“图书馆几点开门？顺便把时间发到我的邮箱。”查询公开的开馆时间可以直接完成。发邮件前，我们想让工作人员看一眼收件人和正文。**等人确认时，程序要记得在等哪封信。**

[上一节](./04_conditional_routing.md)的 `pending` 是一次运行的最终结果。这里需要的是可以恢复的暂停。LangGraph 的 `interrupt(payload)` 会把待审内容交给调用方。工作人员做出决定后，调用方在同一个 `thread_id` 上提交 `Command(resume=...)`，原图就可以继续。

![查询直接返回，发信先暂停，批准后进入发件箱，拒绝则结束且不写入](../svg/chapter_langgraph_05_hitl.svg)

## 先跑三条路径

在仓库根目录用 Python 3.11 或更高版本运行下面的命令。示例用固定的开放时间和两次预设决定模拟人工操作。它无需模型或 API 密钥，发件箱只是内存里的字典。

```bash
python -m pip install "langgraph>=1.3,<2"
python examples/chapter13/email_approval.py
```

| 请求 | 第一次调用 | 提交决定后的结果 |
|---|---|---|
| 查开放时间 | 直接返回 `Open 09:00-17:00`，中断数为 0 | 无需审批 |
| `mail-1` | 显示收件人和正文，发件箱仍为空 | `True` 批准，结果为 `queued`，发件箱里有 `mail-1` |
| `mail-2` | 显示第二封信，发件箱仍只有 `mail-1` | `False` 拒绝，结果为 `rejected`，发件箱没有新增邮件 |

## 只在发信前暂停

以下两段代码可以按顺序放到同一个文件里。先看 `review`。第一次运行到 `interrupt(payload)` 时，图会暂停，下面的 `return` 还没有执行。恢复后，只有布尔值 `True` 会让图走向 `queue_email`。字符串 `"false"` 等其他值都走拒绝分支。

```python
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class Request(TypedDict, total=False):
    action: str
    request_id: str
    to: str
    body: str
    approved: bool
    result: str


def review(state: Request) -> dict:
    payload = {key: state[key] for key in ("action", "request_id", "to", "body")}
    decision = interrupt(payload)
    return {"approved": decision is True}


def build_app(outbox):
    def queue_email(state: Request) -> dict:
        key = state["request_id"]
        mail = (state["to"], state["body"])
        if outbox.setdefault(key, mail) != mail:
            raise ValueError("Request ID already used for a different email")
        return {"result": "queued"}

    graph = StateGraph(Request)
    graph.add_node("lookup", lambda s: {"result": "Open 09:00-17:00"})
    graph.add_node("review", review)
    graph.add_node("queue_email", queue_email)
    graph.add_node("reject", lambda s: {"result": "rejected"})
    graph.add_conditional_edges(START, lambda s: s["action"],
                                {"lookup": "lookup", "email": "review"})
    graph.add_conditional_edges("review", lambda s: s["approved"],
                                {True: "queue_email", False: "reject"})
    for node in ("lookup", "queue_email", "reject"):
        graph.add_edge(node, END)
    return graph.compile(checkpointer=InMemorySaver())
```

`END` 表示这条路径已经结束。如果让发信请求直接走向 `END`，就没有待审批的节点可恢复。把静态断点 `interrupt_before` 设在所有请求共用的工具节点上，又会让查询也暂停。本例用条件边把查询直接送到 `lookup`，只让发信请求进入 `review`。

## 把决定交回原来的线程

示例显式使用 `version="v2"`。`pending.interrupts[0].value` 是交给工作人员看的内容。每次只审批一封信，所以只读第一个中断。恢复后，`final.value` 是工作流的最终状态。

```python
if __name__ == "__main__":
    outbox = {}
    app = build_app(outbox)
    config = {"configurable": {"thread_id": "hours"}}
    hours = app.invoke({"action": "lookup"}, config, version="v2")
    print("lookup", hours.value["result"], len(hours.interrupts))

    for number, decision in [(1, True), (2, False)]:
        config = {"configurable": {"thread_id": f"review-{number}"}}
        draft = {"action": "email", "request_id": f"mail-{number}",
                 "to": "reader@example.org", "body": hours.value["result"]}
        pending = app.invoke(draft, config, version="v2")
        print("review", pending.interrupts[0].value)
        final = app.invoke(Command(resume=decision), config, version="v2")
        print(draft["request_id"], final.value["result"], list(outbox))
```

试着把 `for` 循环中的 `(1, True)` 改成 `(1, False)`。两封信都会被拒绝，最后一行应为 `mail-2 rejected []`。想亲自审批，可以在打印待审内容后、调用 `Command` 前加一行 `decision = input("批准？[y/N] ").strip().lower() == "y"`。

## 重试会不会发出两封信？

恢复时，LangGraph 会**从审批节点开头重新运行**，再让 `interrupt()` 返回 `resume` 里的值。因此，构造 `payload` 可以重复，发邮件之类的操作要放在批准后的独立节点。

即使已经批准，写入后、保存下一次检查点前也可能发生故障。重试同一请求时只产生一次效果，叫作**幂等**。这里有两个用途不同的编号。

- `thread_id` 让检查点保存器找到等待决定的图状态。同一封信的暂停与恢复共用一个线程。
- `request_id` 标识一次发信请求。`outbox.setdefault` 保留首份邮件，重复请求不会新增记录。同一编号换了收件人或正文会报错。

## 从示例到实际审批

| 模式 | 图书馆的例子 |
|---|---|
| 批准或拒绝（Gate） | 工作人员核对单封邮件，决定是否放行 |
| 编辑后再审（Edit） | 修正收件人后，给新草稿分配新的请求编号并再次确认 |
| 分级审批（Tiered） | 查开放时间直接返回，发给一位读者需确认，群发通知再加一人复核 |

在实际系统中，后端可以把待审草稿展示在审批页面。收到回调后，先核对审批人的权限、待审编号和草稿内容，再把决定交回原线程。`InMemorySaver` 和示例发件箱都会随进程退出而丢失。要支持重启恢复，需持久化检查点，并让实际写入方按请求编号去重。详见 [LangGraph 中断指南](https://docs.langchain.com/oss/python/langgraph/interrupts)和[检查点指南](https://docs.langchain.com/oss/python/langgraph/checkpointers)。

---

*下一节：[13.6 实战：工作流自动化 Agent](./06_practice_workflow_agent.md)*
