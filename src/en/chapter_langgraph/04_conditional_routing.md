# 13.4 Conditional Routing and Loop Control

A reviewer can check a submission twice. It finds a problem, requests a fix and checks again. If the second review still finds a problem, should the program say “approved”?

## Stopping and approving are separate decisions

A clear review can approve a submission, even on the last attempt. If issues remain and time allows, fix the code and check it again. With no attempts left, pass the unresolved issues to a person. An inconclusive review also calls for human attention.

![Three paths through a review loop. Approve, retry or hand unresolved issues to a person.](../svg/chapter_langgraph_04_review_loop.svg)

Use two mechanical checks to test the routing first. They look for markers in a classroom exercise without running submitted code. Save this block as `review.py`. It requires `langgraph` and no model account.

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
        raise ValueError("Allow at least one review")
    return {"code": code, "iteration": 0, "max_iterations": limit,
            "issues": [], "approved": False, "status": "new"}


for text in ("ok", "TODO", "FIXME"):
    result = app.invoke(initial(text))
    print(text, result["iteration"], result["status"], result["approved"])
```

| Input | First check | Second check | Final output |
|---|---|---|---|
| `ok` | Pass | No further check | `approved True` |
| `TODO` | Change to `done` | Pass | `approved True` |
| `FIXME` | Fix leaves it unchanged | Still flagged | `pending False` |

Why inspect the issues before the limit? Both of the last two inputs reach round two. Only one passes. Reversing those tests would send a successful last-round fix for manual review too.

Keep these tests when you replace the rule with a model. On a timeout or a malformed reply, have the review node set `status="inconclusive"`. Even an empty issue list then leads to human review. A real approval policy should include the project’s required tests. The string checks here only exercise the control flow.

The [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api) also limits graph execution steps. Our counter measures calls to `analyze`. The fix and exit nodes also consume graph steps.

## Advanced Routing Patterns

The code review example above demonstrates basic conditional routing. In real Agent systems, you may need more complex routing logic:

**Pattern 1: Single destination**

These fragments use separate graphs with their own registered nodes. In the first, choose one specialist for each request.

```python
def intent_router(state: dict) -> str:
    """Route to different processing nodes based on user intent"""
    intent = state.get("detected_intent", "unknown")
    
    routing_map = {
        "code_review": "code_analyzer",
        "bug_fix": "debugger",
        "feature_request": "planner",
        "documentation": "doc_writer",
    }
    
    return routing_map.get(intent, "general_handler")

graph.add_conditional_edges("intent_detector", intent_router, {
    "code_analyzer": "code_analyzer",
    "debugger": "debugger",
    "planner": "planner",
    "doc_writer": "doc_writer",
    "general_handler": "general_handler",
})
```

**Pattern 2: Quality Gate**

Add a quality check before Agent output; if it doesn't pass, send it back for rework:

```python
def quality_gate(state: dict) -> str:
    """Check output quality, decide whether to pass or redo"""
    score = state.get("quality_score", 0)
    retries = state.get("retry_count", 0)
    
    if score >= 0.8:
        return "publish"       # Quality acceptable, publish
    elif retries >= 3:
        return "manual_review" # Retries exhausted, hand off to human
    else:
        return "regenerate"    # Regenerate
```

**Pattern 3: Map-Reduce (Parallel Merge)**

Return a list of `Send` objects to create one branch per subtask.

```python
from langgraph.types import Send

def route_to_parallel(state: dict) -> list[Send]:
    """Dynamically distribute tasks to multiple parallel nodes"""
    subtasks = state.get("subtasks", [])
    
    # Create an independent Send for each subtask
    return [
        Send("worker", {"task": subtask, "task_id": i})
        for i, subtask in enumerate(subtasks)
    ]

graph.add_conditional_edges("planner", route_to_parallel)
```

## Debugging conditional routing

Append these checks to `review.py`. Verify three paths and a fourth case with an inconclusive review.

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

## Summary

Key techniques for conditional routing:
- **Condition function**: returns a string identifying the next node
- **Loop control**: must set a maximum iteration count to prevent infinite loops
- **State tracking**: record iteration count and completion flags in State

---

*Next section: [13.5 Human-in-the-Loop: Human-AI Collaboration](./05_human_in_the_loop.md)*
