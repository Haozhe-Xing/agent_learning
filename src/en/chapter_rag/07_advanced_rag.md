# 6.7 Advanced RAG: GraphRAG and Agentic RAG Engineering in Practice

A student has two notices. A lists regular Saturday hours at Main. B gives exam-week hours for East. She needs the exam-week schedule at Main. Her first search failed. What can she change?

- **Organize the documents differently.** Store relationships between branches, notices and effective dates. GraphRAG can follow these links back to the source.
- **Change the next search.** When the first result lacks the right date or branch, use that clue to revise the query. A controller can decide what to do next. This is one form of agentic RAG.

You can combine the two. Try a three-notice example before deciding whether the whole library needs a graph.

## 1. How GraphRAG represents relationships

### Three edges from one notice

Use [notice C from section 6.5](./05_practice_qa_agent.md) as a node. Give it three directed edges.

```text
C ── applies to ──→ Main
C ── valid on ────→ 2026-05-16
C ── closes at ───→ 21:00
```

Find the notices that point to Main, check the effective date on the same notice, then read its closing time. Attaching “20:00” directly to a generic “library” node would lose the branch and date. Keep the notice ID and a reference to the original text for each edge. A table lookup is sufficient for these three fixed fields.

- **Local search.** Who issued the exam notice for Main? Start at Main and follow links to the issuing organization, then check the text. The example graph has no such edge, so you need another source.
- **Global search.** What services changed during exams across all branches? Group related nodes, examine summaries of the groups and combine supported themes. Use deduplicated records for exact counts.

### Optional experiment · Compare two Microsoft GraphRAG queries

Following the [GraphRAG getting started guide](https://microsoft.github.io/graphrag/get_started/), install `graphrag` and run `graphrag init` in a new empty directory. Put permitted practice text files in `input/`, each labeled with its notice ID. Use the generated `settings.yaml` and your local environment to configure models and credentials. Keep keys outside the repository. Compare the flags below with `graphrag query --help` for your installed version. Indexing and querying may both incur model charges.

Run `graphrag index`, then compare the two questions. Three notices make hand calculations easy but may be too few for useful communities. Record extracted entities, missing edges, calls and elapsed time. Measure again on a different corpus.

```bash
graphrag query "Which changes appear across the notices?" --method global
graphrag query "Which branch does notice C cover?" --method local
```

### Optional experiment · Incremental insertion with LightRAG

For frequently changing documents, compare the time spent on incremental insertion with the cost of rebuilding. Install `lightrag-hku`. Use the [project example](https://github.com/HKUDS/LightRAG/blob/main/examples/lightrag_openai_demo.py) to select a model function `llm` and embedding function `embed` for your installed version. Supply an existing practice directory as `work_dir`. The async function below returns generated results for four modes. It requires real adapters and is separate from our offline exercise.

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

Keep the questions fixed across `naive`, `local`, `global` and `hybrid`. Annotate each answer with supporting evidence. Then add a correction and see whether the earlier time still appears as current. Insertion alone cannot resolve conflicting announcements.

## 2. When should an agent search again?

![Narrow the search when evidence is missing. Answer only with supporting notices.](../svg/chapter_rag_07_agentic_rag.svg)

First decide whether a lookup is needed. Given two times, a program can compute their difference directly. Finding the hours on a particular date requires a lookup. Here are four steps for that task.

| Step | Library example |
| --- | --- |
| Form a query | Start with exam Saturday, add Main, then check the bulletin |
| Retrieve | Keep one record per notice ID and retain other notices across attempts |
| Assess | Match both branch and date. If times conflict, ask for a correction |
| Respond | Cite the single supported time. After three misses, report missing evidence |

### Run the complete example

Run `python3 examples/chapter06/agentic_rag.py`. This standard-library exercise uses prearranged search results. Read `demo_search` first. Will A and B stop the search after the first attempt? Here each notice ID refers to a fixed document.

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

The first question concerns exam Saturday, the second Sunday. Check the attempt counts in the output.

```text
exam-sat 2 21:00 [C]
sun 3 No matching notice found.
```

Every call to `retrieve` increments `attempts`, even if it returns no records. One initial lookup plus two retries gives three attempts. Add `("D", "main", "exam-sat", 18)` to the same result list as C. The second attempt now ends with `status` set to `conflict`. The `sources` list retains C and D, and the program declines to choose the later hour. Its verdict covers only the notices it has seen. An unseen correction may exist.

### Run the same steps through LangGraph

Install a version of `langgraph` compatible with your Python version. Put this optional script beside `agentic_rag.py`. The [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) connects the same functions as nodes. A conditional edge after `assess` chooses the next step. Success and abstention both go through `finish` to produce `final_answer`. See [chapter 13](../chapter_langgraph/README.md).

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

### When to involve a model

For broader questions, a model can help decide whether to look something up, rewrite a query, assess evidence and write a cited answer. The four functions below are separate interface examples. They are independent of the simulated search. Follow [the client setup from 6.5](./05_practice_qa_agent.md) and choose a model supporting JSON object output. Live requests send the supplied text and may incur charges.

<details>
<summary>Show four model calls</summary>

```python
import json
import os
from openai import OpenAI

client = OpenAI()
model = os.environ["QA_CHAT_MODEL"]

# ── Component 1: Retrieval Decider ───────────────────────────────────────────
def should_retrieve(question: str, history: list[dict]) -> bool:
    """Determine whether the current question requires retrieval."""
    prompt = f"""Determine whether the following question requires consulting external documents.
[Not needed] Simple calculations, general knowledge, all required inputs supplied explicitly
[Needed] Involves specific domains / internal company information / time-sensitive data, requires precise data or citations
Conversation history: {json.dumps(history[-3:], ensure_ascii=False)}
Question: {question}
Reply only YES/NO."""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    return (resp.choices[0].message.content or "").strip().upper() != "NO"


# ── Component 2: Query Rewriter ───────────────────────────────────────────
def rewrite_query(question: str, context: str = "") -> list[str]:
    """Rewrite into 2-3 retrieval query variants more conducive to search."""
    prompt = f"""Rewrite the question into 2-3 retrieval query variants.
Requirements: Remove colloquial language, cover different aspects, one per line, no numbering.
Background: {context}
Question: {question}"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    variants = (resp.choices[0].message.content or "").splitlines()
    return [q.strip() for q in variants if q.strip()][:3] or [question]


# ── Component 3: Retrieval Quality Evaluator ───────────────────────────────────────
def evaluate_retrieval(question: str, docs: list[str]) -> dict:
    """Evaluate whether retrieved documents are sufficient to answer the question, returning {relevance, sufficiency, missing}."""
    prompt = f"""Evaluate whether the retrieval results are sufficient to answer the question.
Question: {question}
Documents: {chr(10).join(docs[:5])}
Return JSON: {{"relevance": 0-10, "sufficiency": bool, "missing": "missing information"}}"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    verdict = json.loads(resp.choices[0].message.content or "{}")
    if not isinstance(verdict, dict) or type(verdict.get("sufficiency")) is not bool:
        raise ValueError("Expected a boolean sufficiency field")
    return verdict


# ── Component 4: Answer Generator with Citations ───────────────────────────────────
def generate_with_citation(question: str, docs: list[dict]) -> dict:
    """Generate an answer with [number] citations based on retrieved documents."""
    docs_text = "\n".join(
        f"[{i}] {d['source']} p.{d.get('page','?')}\n{d['content']}"
        for i, d in enumerate(docs, 1)
    )
    prompt = f"""Answer the question based on the following reference documents.
Requirements: Use [number] for citations; clearly state when documents are insufficient; do not fabricate information.
{docs_text}
Question: {question}"""
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}]
    )
    return {
        "final_answer": resp.choices[0].message.content,
        "candidates": [f"{d['source']} p.{d.get('page','?')}" for d in docs]
    }
```

</details>

Preserve the branch, dates and quantities before rewriting. Represent results as records with `source` and `content`. Show the same evidence to assessment and generation. The `candidates` list names the supplied passages. Check each numbered citation in the answer against that text. Enforce retrieval for time-sensitive facts. A model’s judgment alone cannot check dates, authorize access or enforce the attempt budget.

## 3. Choosing sources

![Choose sources for facts, relationships, broad themes or live information. Check evidence before answering.](../svg/chapter_rag_07_hybrid_routing.svg)

| Question | Where to start | What to verify |
| --- | --- | --- |
| Which date is on the notice? | Source text or a vector index | Does the text support this date? |
| Who manages this branch? | Graph plus source records | Can we trace each edge to its source? |
| What changed across branches? | Group summaries and original notices | Did we miss a small branch or count it twice? |
| Is there a temporary closure now? | Authorized live bulletins | Check the branch, time zone and effective version |

Decide which sources to query before combining evidence. A graph query may return only a generated answer string. Fetch the underlying records before calling the citation function. Passing a generated summary as original evidence breaks the citation trail.

| Setting | First comparison | What to record |
| --- | --- | --- |
| Result count | Top three and top five | Evidence hits and irrelevant passages |
| Rewriting | Original and two rewrites | Time and place preserved, new sources retrieved |
| Retrieval strategy | Fixed search, graph search, adaptive retry | Accuracy, citation validity, cost and latency |

## Exercises

1. Choose permitted notices and compare several LightRAG modes on the same questions. Record which passage, if any, changed an answer.
2. What questions belong with product manuals, customer service history and current stock records? An old conversation shows stock available, but today’s count is zero. Which record should you cite?
3. A program sometimes skips retrieval for “What is the company’s latest revenue?” Its only decision rule is a model prompt asking “Should I search?” How would you reproduce and fix this?
4. A graph has separate nodes for “East” and “East branch.” What evidence should you check before merging them?

<details>
<summary>Check your approach</summary>

For 1, hold documents and questions fixed and keep outputs with their sources. For 2, use manuals for specifications, history for previous actions and live records for stock, checking product ID and time. For 3, log the actual decision. Test `YES`, `NO`, invalid replies and timeouts. A short prompt alone cannot prove what the model will answer. Enforce a lookup of dated, authoritative records for current figures. Withhold the figure if evidence is missing. For 4, compare organization IDs, addresses and validity periods. Keep separate nodes if uncertain.

</details>

Further reading · [25.6 Video Understanding and Multimodal RAG](../chapter_25_multimodal/06_video_and_multimodal_rag.md)

[Previous · 6.6 RAG papers](./06_paper_readings.md)　·　[Back to chapter 6](./README.md)
