# 6.4 Retrieval Strategies and Reranking

When retrieval misses the right passage, first ask: was it absent from the candidate set, or did it rank too low?

Pure vector retrieval has two common problems:

1. **Semantic drift**: Vector retrieval is good at capturing semantic similarity but is not sensitive enough to exact keyword matches. For example, if a user asks "How do I fix Error 404?", vector retrieval might return a general introduction to "HTTP errors" rather than a document containing the specific keyword "404".

2. **Insufficient recall**: A user's question may be expressed in many different ways, and a single query may miss some relevant documents.

To address these issues, the industry has developed three main optimization strategies: **hybrid retrieval** (combining vectors and keywords), **reranking** (using an LLM to re-sort initial results), and **query expansion** (expanding a single query into multiple variants).

![Comparison of Three Retrieval Optimization Strategies](../svg/chapter_rag_04_retrieval.svg)

## Hybrid Retrieval: Vector + Keyword

For the query `404`, vector search ranks `HTTP error guide` ahead of `HTTP 404 fix`. Can a keyword match move the specific fix to first place? Run this two-document experiment from the repository root (Python 3.10+, standard library only):

```bash
python3 examples/chapter06/hybrid_retrieval.py
```

```text
kb:404  vector=0.80  keyword=1.00  total=0.86
kb:http  vector=1.00  keyword=0.00  total=0.70
```

**Match chunk IDs before adding scores.** The fixture deliberately puts the two lists in opposite orders:

- `collection.get(include=["documents"])` returns flat, paired lists of IDs and texts, with `kb:404` before `kb:http`. Use those same IDs for the BM25 index.
- `collection.query(..., include=["documents", "distances"])` groups hits by query. For the first query, `result["ids"][0]` lists `kb:http` before `kb:404`. Chroma returns IDs automatically. Do not put `"ids"` in `include`.

Joining by row number gives the general guide the keyword credit for `404`. Joining by text can merge identical passages from different sources. Instead, take the union of the IDs. Emit one row per ID and use zero for a missing score.

The vector score is `1 - cosine distance`, clipped to [0, 1]. This conversion does not apply to Euclidean distance. BM25 accounts for term frequency, chunk length and term rarity. We use positive inverse document frequency, `log(1 + (N - df + 0.5) / (df + 0.5))`, where `N` counts chunks and `df` counts chunks containing the term. Here `404` occurs in one of two chunks. Without the `1 +`, its weight would be `log(1) = 0`. Divide BM25 scores by the best score for this query; if no terms match, all keyword scores are zero.

Now `kb:404` scores `0.7 × 0.80 + 0.3 × 1.00 = 0.86`, beating the general guide's vector-only contribution of `0.70`. Change the call to `retriever.retrieve("404", vector_weight=1)` and check that `kb:http` moves back to first place. Fixed inputs test the merge, not whether 0.7 is the best weight.

The default run replays vector hits but computes BM25 and fusion. To check the Chroma interface, run the same two chunks with fixed two-dimensional vectors in an in-memory collection. Use a separate virtual environment. Expect the same output, without a model or API key:

```bash
python3 -m pip install "chromadb==1.5.9"
python3 examples/chapter06/hybrid_retrieval.py --chroma
```

```python
{{#include ../../../examples/chapter06/hybrid_retrieval.py}}
```

For the store from §6.3, use `hybrid = HybridRetriever(store.collection, get_embedding)` with the same embedding model used at indexing time. The default tokenizer splits on whitespace. For Chinese, install and import `jieba` and pass `tokenize=jieba.lcut` so indexing and querying use the same segmentation. This implementation takes a snapshot of a small, static collection. Rebuild the retriever after inserts, edits or deletions.

## Reranking

Initial retrieval (whether vector or hybrid) typically returns a batch of "roughly relevant" candidate documents. But the ranking of these documents may not be accurate — the truly most relevant document might be ranked 3rd or 5th.

Reranking performs a "second-pass precision ranking" on the initial retrieval results. It works by passing the query and all candidate documents together to a stronger model (e.g., gpt-4.1-mini), having the model evaluate the relevance of each document to the query one by one, and then re-sorting by relevance.

This two-stage "coarse filter then precision rank" architecture is standard practice in search engines — the first stage pursues **recall** (not missing relevant documents), and the second stage pursues **precision** (putting the most relevant results first).

The reranking and expansion examples below make live model calls. Install `openai` and set `OPENAI_API_KEY` to run them.

```python
from typing import List
from openai import OpenAI

client = OpenAI()


class Reranker:
    """Use an LLM to rerank initial retrieval results"""
    
    def __init__(self, model: str = "gpt-4.1-mini"):
        self.model = model
    
    def rerank(self, query: str, candidates: List[str], top_k: int = 3) -> List[dict]:
        """
        Rerank candidate documents.
        
        Args:
            query: user query
            candidates: list of candidate documents
            top_k: return top K results
        
        Returns:
            reranked list of documents
        """
        if len(candidates) <= top_k:
            return [{"document": c, "rank": i, "original_rank": i}
                    for i, c in enumerate(candidates, 1)]
        
        # Have the LLM evaluate the relevance of each candidate document
        numbered_candidates = "\n\n".join([
            f"[{i+1}] {doc[:300]}" for i, doc in enumerate(candidates)
        ])
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": f"""Rank the following candidate documents by relevance to the query.

Query: {query}

Candidate documents:
{numbered_candidates}

Return all 1-based document numbers once each, in descending relevance order, as JSON:
{{
  "ranked_indices": {list(range(1, len(candidates) + 1))}
}}"""
                }
            ],
            response_format={"type": "json_object"}
        )
        
        import json
        result = json.loads(response.choices[0].message.content)
        ranked_indices = result.get("ranked_indices")
        expected = list(range(1, len(candidates) + 1))
        if not (isinstance(ranked_indices, list)
                and all(type(i) is int for i in ranked_indices)
                and sorted(ranked_indices) == expected):
            ranked_indices = expected
        return [
            {"document": candidates[idx - 1], "rank": i, "original_rank": idx}
            for i, idx in enumerate(ranked_indices[:top_k], 1)
        ]
```

## Query Expansion

Query expansion addresses the problem that "users may express themselves in a very limited way."

Suppose the knowledge base contains a document: "Python decorators are a design pattern that uses `@` syntax sugar to modify function behavior." A user might ask "how to use the `@` symbol", "decorator pattern", or "function modification" — these expressions are all semantically close, but a single query might only match one of them.

The approach of query expansion is: use an LLM to "rewrite" the user's original query into multiple variants that express the same information need from different angles, then retrieve with all variants separately, and merge and deduplicate to get a more comprehensive set of candidate documents.

```python
class QueryExpander:
    """Improve recall by generating multiple query variants"""
    
    def expand(self, query: str, n_variations: int = 3) -> List[str]:
        """Generate multiple variants of a query"""
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "user",
                    "content": f"""Generate {n_variations} different variants of the following query
to improve information retrieval recall. Variants should express the same information need from different angles.

Original query: {query}

Return in JSON format:
{{"variations": ["variant 1", "variant 2", "variant 3"]}}"""
                }
            ],
            response_format={"type": "json_object"}
        )
        
        import json
        result = json.loads(response.choices[0].message.content)
        variations = result.get("variations", [])
        
        # Original query + variants
        return [query] + variations[:n_variations]


# Usage example
expander = QueryExpander()
expanded = expander.expand("How do Python decorators work?")
print("Query expansion:")
for q in expanded:
    print(f"  - {q}")
```

## Complete Advanced Retrieval Pipeline

With `hybrid` connected to the §6.3 store, call `AdvancedRAGPipeline(hybrid).retrieve(query)`. Retrieve for the original question and each rewrite, keep the highest score per ID, then rerank for the original question. Taking the maximum across separately normalized queries is a heuristic. Keep the fused order if all candidates fit or the returned indices are not a valid permutation.

```python
class AdvancedRAGPipeline:
    def __init__(self, hybrid):
        self.hybrid = hybrid
        self.reranker = Reranker()
        self.query_expander = QueryExpander()

    def retrieve(self, query: str, n_final: int = 3) -> List[dict]:
        if n_final <= 0 or not query.strip():
            return []
        best = {}
        for q in self.query_expander.expand(query, n_variations=2):
            for hit in self.hybrid.retrieve(q, n=max(5, n_final)):
                key = hit["id"]
                if key not in best or hit["combined_score"] > best[key]["combined_score"]:
                    best[key] = hit

        hits = sorted(best.values(), key=lambda h: (-h["combined_score"], h["id"]))
        texts = [hit["document"] for hit in hits]
        ranked = self.reranker.rerank(query, texts, top_k=n_final)
        return [
            {**hits[row["original_rank"] - 1], "rank": row["rank"]}
            for row in ranked
        ]
```

---

## Summary

Test on real questions labeled with relevant chunk IDs. With a fixed candidate budget, compare Recall@K before and after hybrid retrieval and query expansion. With the same candidates, compare Precision@3 before and after reranking. Reranking cannot recover an answer missing from the candidate set.

---

*Next: [6.5 Practice: Intelligent Document Q&A Agent](./05_practice_qa_agent.md)*