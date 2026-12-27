"""Offline LangGraph approval demo. The outbox is an in-memory dictionary."""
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
