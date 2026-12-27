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
