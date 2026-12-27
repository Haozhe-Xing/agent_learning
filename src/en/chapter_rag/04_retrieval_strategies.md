# 6.4 Retrieval Strategies and Reranking

“When does Main shut on May 16?” The first hit mentions closing time, but it covers the East branch. Try three changes to the search.

1. **Hybrid retrieval.** Look for similar meanings and for the exact words “Main” and “May 16”.
2. **Reranking.** If the right notice ranks fifth, compare the first five passages again. Could that help if the notice never made the shortlist?
3. **Query expansion.** Try “closing time” in place of “shut”. Keep the branch and date in every query.

![Comparison of Three Retrieval Optimization Strategies](../svg/chapter_rag_04_retrieval.svg)

## Hybrid Retrieval: Vector + Keyword

A vector search can connect “shut” and “close”. A keyword search rewards a mention of “Main”. BM25 weighs term frequency, how common the term is across the collection, and document length. Tokenization, aliases and date formats affect the results. Check the branch and date against the original notice.

Try a weighted score. Give 70% to vector similarity and 30% to keywords. Two candidates have cosine similarities of 0.8 and 0.7 and normalized keyword scores of 0.4 and 0.8. Which one comes first?

<details><summary>Check the arithmetic</summary>

The first earns 0.7 × 0.8 + 0.3 × 0.4 = 0.68. The second earns 0.7 × 0.7 + 0.3 × 0.8 = 0.73 and moves ahead. Here a positive keyword score is divided by the highest score for this query. Missing hits get zero. Test the weights on other questions before choosing them.

</details>

Give each passage one stable ID. If the vector index calls Saturday’s opening hours `hours-sat` while the keyword index calls them `doc_0`, the same passage takes up two slots and neither copy gets its full score.

Use a small, nonempty, fixed collection with cosine distance and the same embedding model at indexing and query time. [Chroma returns IDs automatically](https://docs.trychroma.com/docs/querying-collections/query-and-get). Build the keyword index from those same documents and IDs, then rebuild it whenever the collection changes. Put the four blocks in order in one file. Live calls require a configured client.

```python
from openai import OpenAI
from rank_bm25 import BM25Okapi  # pip install rank-bm25
import numpy as np
from typing import List

client = OpenAI()

class HybridRetriever:
    """Hybrid retrieval: vector similarity + BM25 keyword matching"""
    
    def __init__(self, collection):
        self.collection = collection
        snapshot = collection.get(include=["documents"])
        self.ids = snapshot["ids"]
        documents = snapshot["documents"]
        if not documents or not all(isinstance(doc, str) and doc.strip() for doc in documents):
            raise ValueError("Expected a collection of nonempty passages")
        if len(self.ids) != len(documents) or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected one unique ID per passage")
        self.documents = documents
        self.snapshot = dict(zip(self.ids, documents))

        # Initialize BM25 (term-frequency-based keyword retrieval)
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
    
    def _vector_search(self, query: str, n: int = 10) -> dict:
        """Vector semantic search"""
        response = client.embeddings.create(
            input=query,
            model="text-embedding-3-small"
        )
        query_embedding = response.data[0].embedding
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n, len(self.ids)),
            include=["documents", "distances"]
        )
        
        scores = {}
        if results["documents"] and results["documents"][0]:
            for doc_id, doc, dist in zip(
                results["ids"][0],
                results["documents"][0],
                results["distances"][0]
            ):
                if doc_id not in self.snapshot or self.snapshot[doc_id] != doc:
                    raise ValueError("Collection changed. Rebuild the keyword index")
                scores[doc_id] = {
                    "document": doc,
                    "vector_score": 1 - dist
                }
        return scores
    
    def _keyword_search(self, query: str, n: int = 10) -> dict:
        """BM25 keyword search"""
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        
        # Normalize scores
        max_score = max(scores) if max(scores) > 0 else 1
        
        results = {}
        top_indices = np.argsort(scores)[::-1][:n]
        
        for idx in top_indices:
            if scores[idx] > 0:
                results[self.ids[idx]] = {
                    "document": self.documents[idx],
                    "keyword_score": scores[idx] / max_score,
                    "doc_idx": idx
                }
        
        return results
    
    def retrieve(self, query: str, n: int = 5,
                  vector_weight: float = 0.7, keyword_weight: float = 0.3) -> List[dict]:
        """
        Hybrid retrieval, merging results from both methods.
        
        Args:
            vector_weight: weight for vector scores (0-1)
            keyword_weight: weight for keyword scores (0-1)
        """
        if n <= 0:
            return []
        if not (0 <= vector_weight <= 1 and 0 <= keyword_weight <= 1
                and np.isclose(vector_weight + keyword_weight, 1)):
            raise ValueError("Use nonnegative weights that sum to 1")
        vector_results = self._vector_search(query, n=n*2)
        keyword_results = self._keyword_search(query, n=n*2)
        
        # Merge scores
        combined = {}
        
        for doc_id, data in vector_results.items():
            combined[doc_id] = {
                "id": doc_id,
                "document": data["document"],
                "vector_score": data["vector_score"],
                "keyword_score": 0,
                "combined_score": data["vector_score"] * vector_weight
            }
        
        for doc_id, data in keyword_results.items():
            if doc_id in combined:
                combined[doc_id]["keyword_score"] = data["keyword_score"]
                combined[doc_id]["combined_score"] += data["keyword_score"] * keyword_weight
            else:
                combined[doc_id] = {
                    "id": doc_id,
                    "document": data["document"],
                    "vector_score": 0,
                    "keyword_score": data["keyword_score"],
                    "combined_score": data["keyword_score"] * keyword_weight
                }
        
        # Sort by combined score
        sorted_results = sorted(
            combined.values(),
            key=lambda x: x["combined_score"],
            reverse=True
        )
        
        return sorted_results[:n]
```

**Try changing one record.** When both searches find the same notice, you should see one row with both scores. Edit the notice without rebuilding the keyword index. If a vector hit has an unfamiliar ID or changed text, the retriever stops. It can check only the returned hits, so rebuild the index whenever the collection changes.

## Reranking

Initial retrieval (whether vector or hybrid) typically returns a batch of "roughly relevant" candidate documents. But the ranking of these documents may not be accurate — the truly most relevant document might be ranked 3rd or 5th.

Reranking performs a "second-pass precision ranking" on the initial retrieval results. It works by passing the query and all candidate documents together to a stronger model, having the model evaluate the relevance of each document to the query one by one, and then re-sorting by relevance.

This two-stage "coarse filter then precision rank" architecture is standard practice in search engines — the first stage pursues **recall** (not missing relevant documents), and the second stage pursues **precision** (putting the most relevant results first).

```python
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
        if not candidates or top_k <= 0:
            return []
        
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

Please rank by relevance from highest to lowest, return in JSON format:
Return one JSON object with key ranked_indices. Include every index from 1 to {len(candidates)} exactly once."""
                }
            ],
            response_format={"type": "json_object"}
        )
        
        import json
        result = json.loads(response.choices[0].message.content)
        order = result.get("ranked_indices") if isinstance(result, dict) else None
        if (not isinstance(order, list) or not all(type(i) is int for i in order)
                or sorted(order) != list(range(1, len(candidates) + 1))):
            raise ValueError("Expected each candidate index exactly once")
        return [
            {"document": candidates[i-1], "rank": rank, "original_rank": i}
            for rank, i in enumerate(order[:top_k], 1)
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
            model="gpt-4o-mini",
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

Measure recall and precision at the chosen cutoff on the same labeled queries. A rewrite can change the meaning, and a reranker can demote a useful passage. Build this example with `AdvancedRAGPipeline(HybridRetriever(collection))`. Retain source IDs so two passages with identical text can still be traced to different sources.

```python
class AdvancedRAGPipeline:
    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.reranker = Reranker()
        self.query_expander = QueryExpander()

    def retrieve(self, query: str, n_final: int = 3) -> List[dict]:
        if n_final <= 0:
            return []
        queries = self.query_expander.expand(query, n_variations=2)
        candidates = {}
        for q in dict.fromkeys(queries):
            for hit in self.retriever.retrieve(q, n=max(5, n_final)):
                candidates[hit["id"]] = hit["document"]

        ids = list(candidates)
        ranked = self.reranker.rerank(query, list(candidates.values()), top_k=n_final)
        for item in ranked:
            item["id"] = ids[item["original_rank"] - 1]
        return ranked
```

---

## Summary

Advanced retrieval strategy key points:
- **Hybrid retrieval**: semantic + keyword, complementary improvement of recall
- **Reranking**: LLM second-pass evaluation, improves precision
- **Query expansion**: multi-angle retrieval, reduces missed results

---

*Next: [6.5 Practice: Intelligent Document Q&A Agent](./05_practice_qa_agent.md)*