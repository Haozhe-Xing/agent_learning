"""Two documents, one identity per chunk. Run with Python 3.10+."""

import argparse
import math
from collections import Counter


def words(text):
    return text.casefold().split()


class HybridRetriever:
    """Use a small, fixed Chroma collection with cosine distance."""

    def __init__(self, collection, embed, tokenize=words):
        self.collection = collection
        self.embed = embed
        self.tokenize = tokenize
        # get() pairs flat lists. Never invent BM25 IDs from list positions.
        snapshot = collection.get(include=["documents"])
        self.docs = dict(zip(snapshot["ids"], snapshot["documents"], strict=True))
        self.terms = {key: Counter(tokenize(doc)) for key, doc in self.docs.items()}

    def _bm25(self, query, k1=1.5, b=0.75):
        """BM25 with positive IDF; scale the best match to one per query."""
        size = len(self.docs)
        lengths = {key: sum(tf.values()) for key, tf in self.terms.items()}
        avg = sum(lengths.values()) / size if size else 0
        if not avg:
            return {}
        scores = Counter()
        for term in sorted(set(self.tokenize(query))):
            df = sum(term in tf for tf in self.terms.values())
            idf = math.log1p((size - df + 0.5) / (df + 0.5))
            for key, tf in self.terms.items():
                if term in tf:
                    norm = k1 * (1 - b + b * lengths[key] / avg)
                    scores[key] += idf * tf[term] * (k1 + 1) / (tf[term] + norm)
        peak = max(scores.values(), default=0)
        return {key: score / peak for key, score in scores.items()}

    def retrieve(self, query, n=5, vector_weight=0.7):
        if not 0 <= vector_weight <= 1:
            raise ValueError("vector_weight must be between 0 and 1")
        if not self.docs or n <= 0 or not query.strip():
            return []

        # query() returns one list per query. IDs are always included.
        result = self.collection.query(
            query_embeddings=[self.embed(query)],
            n_results=min(n * 2, len(self.docs)),
            include=["documents", "distances"],
        )
        vector = {}
        for key, text, distance in zip(
            result["ids"][0], result["documents"][0], result["distances"][0], strict=True
        ):
            if key not in self.docs or self.docs[key] != text:
                raise ValueError("Collection changed; rebuild the retriever")
            vector[key] = max(0.0, min(1.0, 1 - distance))

        keyword = self._bm25(query)
        rows = []
        for key in vector.keys() | keyword.keys():
            v, k = vector.get(key, 0.0), keyword.get(key, 0.0)
            rows.append({
                "id": key, "document": self.docs[key],
                "vector_score": v, "keyword_score": k,
                "combined_score": vector_weight * v + (1 - vector_weight) * k,
            })
        return sorted(rows, key=lambda row: (-row["combined_score"], row["id"]))[:n]


# The fixture lists the specific document first, but vector search ranks it second.
DOCS = {"kb:404": "HTTP 404 fix", "kb:http": "HTTP error guide"}


class FixedResults:
    """Replay one Chroma response for the query '404'; not a vector database."""

    def get(self, *, include):
        return {"ids": list(DOCS), "documents": list(DOCS.values())}

    def query(self, *, query_embeddings, n_results, include):
        ids = ["kb:http", "kb:404"][:n_results]
        return {"ids": [ids], "documents": [[DOCS[key] for key in ids]],
                "distances": [[0.0, 0.2][:n_results]]}


def chroma_collection():
    """Optional integration: fixed vectors, no model or embedding API."""
    import chromadb

    collection = chromadb.EphemeralClient().create_collection(
        "hybrid_lab", metadata={"hnsw:space": "cosine"}, embedding_function=None
    )
    collection.add(ids=list(DOCS), documents=list(DOCS.values()),
                   embeddings=[[0.8, 0.6], [1.0, 0.0]])
    return collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chroma", action="store_true")
    collection = chroma_collection() if parser.parse_args().chroma else FixedResults()
    retriever = HybridRetriever(collection, embed=lambda query: [1.0, 0.0])
    for row in retriever.retrieve("404"):
        print(f"{row['id']}  vector={row['vector_score']:.2f}  "
              f"keyword={row['keyword_score']:.2f}  total={row['combined_score']:.2f}")
