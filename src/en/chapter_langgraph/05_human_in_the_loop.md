# 13.5 Human-in-the-Loop: Human-AI Collaboration

A reader asks, “When does the library open? Can you email me the hours?” Looking up public hours can happen immediately. Before sending an email, a librarian should check the recipient and the text. **While it waits, the program needs to remember which draft is up for review.**

In [the previous section](./04_conditional_routing.md), `pending` was a final result. Here we need a pause that lets the graph continue later. LangGraph’s `interrupt(payload)` gives the caller the draft. Once the librarian decides, the caller submits `Command(resume=...)` on the same `thread_id` to continue the graph.

![A lookup returns immediately. An email pauses for review. Approval queues the draft and rejection leaves the outbox unchanged.](../svg/chapter_langgraph_05_hitl.svg)

## Run all three paths

Run these commands from the repository root with Python 3.11 or later. Fixed hours and two scripted decisions let you try both outcomes without a model or API key. The outbox is a dictionary in memory. No email leaves the process.

```bash
python -m pip install "langgraph>=1.3,<2"
python examples/chapter13/email_approval.py
```

| Request | First invocation | After the decision |
|---|---|---|
| Look up hours | Returns `Open 09:00-17:00` with zero interrupts | No review needed |
| `mail-1` | Shows the recipient and body while the outbox is empty | `True` approves the draft. The result is `queued` and the outbox contains `mail-1`. |
| `mail-2` | Shows the second draft while the outbox holds only `mail-1` | `False` leads to `rejected`. The outbox still holds only `mail-1`. |

## Pause only for email

You can paste the next two blocks into one file, in order. Start with `review`. On its first call to `interrupt(payload)`, the graph pauses before reaching `return`. When it resumes, only the Boolean `True` leads to `queue_email`. Other values, including the string `"false"`, lead to rejection.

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

`END` finishes a path. Sending an email request straight to `END` leaves no pending review to resume. A static `interrupt_before` breakpoint on a shared tool node would also stop every lookup. The conditional edge here routes lookups directly to `lookup` and only email requests to `review`.

## Return the decision to the same thread

This example explicitly selects `version="v2"`. The caller displays `pending.interrupts[0].value` to the librarian. One draft is reviewed at a time, so there is only one interrupt to inspect. After resumption, `final.value` holds the completed graph state.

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

In the `for` loop, change `(1, True)` to `(1, False)`. Both drafts should be rejected, and the last line should read `mail-2 rejected []`. To decide for yourself, insert `decision = input("Approve? [y/N] ").strip().lower() == "y"` after printing the draft and before calling `Command`.

## Can a retry send two emails?

On resumption, LangGraph **restarts the review node from the beginning**. When execution reaches `interrupt()` again, it returns the value supplied in `resume`. Building the payload is safe to repeat. Put the write in its own node after approval.

A failure can still occur after a write succeeds but before the next checkpoint is saved. A write is **idempotent** if repeating the same request has the same effect as doing it once. The two identifiers serve different purposes.

- `thread_id` lets the checkpointer find the graph state waiting for a decision. Use the same thread to pause and resume a given draft.
- `request_id` identifies one email request. `outbox.setdefault` keeps the first entry, so retrying the request adds no duplicate. Reusing its ID with a different recipient or body raises an error.

## From demo to live review

| Pattern | Library example |
|---|---|
| Gate | A librarian checks one email and approves or rejects it. |
| Edit | A corrected recipient creates a new draft. Assign a fresh request ID and review it again. |
| Tiered | A lookup runs directly. One reader’s email needs confirmation. A mailing list announcement needs a second reviewer. |

A backend can show the draft on a review page. When the callback arrives, verify the reviewer’s permissions, the pending request ID, and the exact draft before resuming the thread. Both `InMemorySaver` and the example outbox lose their data on process exit. To recover across restarts, use a durable checkpointer and deduplicate requests at the service that performs the write. See the LangGraph guides to [interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) and [checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers).

---

*Next section: [13.6 Practice: Workflow Automation Agent](./06_practice_workflow_agent.md)*
