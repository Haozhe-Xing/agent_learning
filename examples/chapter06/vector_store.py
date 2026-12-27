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
