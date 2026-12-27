# 6.3 Vector Embeddings and Vector Databases

“When does the library shut?” and “Closing hours” share no words. An embedding model represents each passage as a list of numbers, or a vector. Encode the question with the same model to look for passages with a similar meaning.

## Calculate one score by hand

Suppose the query vector is (1, 0). Here are two candidate passages, X and Y. Two dimensions make the arithmetic easy to check. The actual model will produce much longer vectors.

| Passage | Vector | Length | Cosine similarity | Cosine distance |
| --- | --- | --- | --- | --- |
| X | (4, 3) | 5 | 4 ÷ 5 = 0.8 | 0.2 |
| Y | (3, 4) | 5 | 3 ÷ 5 = 0.6 | 0.4 |

The dot product of X and the query is 4. The product of their lengths is 5. Dividing the first by the second gives cosine similarity. Here, distance is one minus similarity. **Sorting by increasing distance or decreasing similarity puts X first.** If X is about East and you need Main, you should still read Y.

![The angle between Q and X is smaller. Cosine distances are 0.2 for X and 0.4 for Y.](../svg/chapter_rag_03_embedding.svg)

## Index the notices

Build the index once and ask many questions. Give the main library’s exam notice a stable source ID, `C`. Two passages from it would be `C#0` and `C#1`. A shorter revision fits in one passage. Is it enough to overwrite `C#0`?

<details>
<summary>What happens to the second passage?</summary>

`C#1` would remain in the index. A later search could return withdrawn hours. First compare old and new chunks for this source. Skip an exact match. Otherwise [upsert the current records](https://docs.trychroma.com/docs/collections/update-data) in batches, then [delete obsolete IDs](https://docs.trychroma.com/docs/collections/delete-data). Keep distinct sources even when they have identical text.

</details>

Put `vector_store.py` next to `document_loading.py` from section 6.2. Each batch has at most 50 chunks. The embedding function must return vectors in input order. This example assumes one writer and a small corpus. Updates and cleanup are separate operations. Repeat an interrupted import. Concurrent readers and writers need a separate versioning strategy.

[Collection configuration in Chroma](https://docs.trychroma.com/docs/collections/configure) determines how to interpret distances. Here we select cosine distance and supply our own embeddings. HNSW searches a graph for approximate nearest neighbors. When tuning the candidate pool during construction or the number of links per node, measure indexing time, memory and recall together. Switch models or metrics by creating a fresh collection and re-encoding all sources. Opening an old collection will not convert its existing vectors.

```python
"""Small, single-writer index for sections 6.3–6.5."""
from document_loading import TextSplitter


def make_embedder(client, model="text-embedding-3-small"):
    def embed(texts):
        batch = [text.replace("\n", " ").strip() for text in texts]
        if not all(batch):
            raise ValueError("Empty text")
        result = client.embeddings.create(model=model, input=batch)
        return [row.embedding for row in sorted(result.data, key=lambda row: row.index)]

    return embed


class VectorStore:
    def __init__(self, collection, embed):
        self.collection = collection
        self.embed = embed

    @classmethod
    def open(cls, embed, name="library_cosine_v1", path="./chapter06_db"):
        import chromadb

        db = chromadb.PersistentClient(path=path)
        collection = db.get_or_create_collection(
            name=name, embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        return cls(collection, embed)

    def replace_source(self, source, text, chunk_size=500, overlap=50):
        if not source.strip() or not text.strip():
            raise ValueError("Supply a source and some text")
        splitter = TextSplitter(chunk_size, overlap)
        chunks = [s for s in splitter.split_by_separator(text) if s.strip()]
        ids = [f"{source}#{i}" for i in range(len(chunks))]
        old = self.collection.get(where={"source": source}, include=["documents"])
        if dict(zip(old["ids"], old["documents"])) == dict(zip(ids, chunks)):
            return ids

        for start in range(0, len(chunks), 50):
            batch = chunks[start:start + 50]
            self.collection.upsert(
                ids=ids[start:start + 50],
                documents=batch,
                embeddings=self.embed(batch),
                metadatas=[{"source": source, "chunk_index": start + i}
                           for i in range(len(batch))],
            )
        stale = set(old["ids"]) - set(ids)
        if stale:
            self.collection.delete(ids=sorted(stale))
        return ids

    def search(self, query, n_results=5, where=None, min_relevance=-1.0):
        k = min(n_results, self.collection.count())
        if k <= 0 or not query.strip():
            return []
        result = self.collection.query(
            query_embeddings=self.embed([query]),
            n_results=k, where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for key, doc, meta, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        ):
            score = 1 - distance
            if score >= min_relevance:
                hits.append({"id": key, "document": doc,
                             "source": meta["source"], "relevance": score})
        return sorted(hits, key=lambda h: (-h["relevance"], h["id"]))

    def delete_by_source(self, source):
        self.collection.delete(where={"source": source})
```

## Run a search

Work in a separate practice directory. Install a version of `chromadb` supporting the `configuration` argument above, install `openai` and set `OPENAI_API_KEY`. The [embedding requests](https://platform.openai.com/docs/guides/embeddings) send the text and query to a provider and may incur charges. Use public practice material only. To try splitting and ranking offline, go straight to [the tests in section 6.5](./05_practice_qa_agent.md).

```python
from openai import OpenAI
from vector_store import VectorStore, make_embedder

store = VectorStore.open(make_embedder(OpenAI()), name="two_notices_v1")
store.replace_source("A", "Main closes at 18:00 on regular Saturdays.")
store.replace_source("B", "East closes at 20:00 on exam Saturday.")
for row in store.search("When does Main close on exam Saturday?", n_results=2):
    print(row["id"], round(row["relevance"], 3), row["document"])
```

Scores depend on the model. Each result misses a condition. Try adding `where={"source": "A"}` and then raising `min_relevance`. This can exclude East. Can regular hours tell us what happens on exam Saturday?

## Run the encoder locally

Install `sentence-transformers` and prepare the model files. The first run may download weights. Local inference consumes memory and compute. This example uses English material. Recheck retrieval quality for other languages.

```python
from sentence_transformers import SentenceTransformer
from vector_store import VectorStore

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
store = VectorStore.open(lambda texts: model.encode(texts).tolist(),
                         name="local_en_notices_v1")
store.replace_source("A", "Main closes at 18:00 on regular Saturdays.")
print(store.search("When does the library shut on Saturday?"))
```

Compare both approaches on the same questions and documents. Count how often the correct source appears in the top three, then measure latency, cost and vector dimension. Dimension tells you how many numbers you need to store. Retrieval quality depends on your material.

---

*Next: [6.4 Retrieval Strategies and Reranking](./04_retrieval_strategies.md)*
