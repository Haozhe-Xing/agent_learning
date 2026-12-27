# 6.3 向量嵌入与向量数据库

问题写的是“几点关门”，通知写的是“闭馆时间”。搜索时这两个短语没有一个相同的字。要看它们表达的意思是否相近，可以用嵌入模型把每段文字变成一串数，也就是向量。查询也用同一个模型编码，再比较向量。

## 先算一个分数

假设查询的向量为 (1, 0)，有两个候选段落 X 和 Y。这里用二维数值练习计算，后面模型实际输出的向量会长得多。

| 段落 | 向量 | 向量长度 | 余弦相似度 | 余弦距离 |
| --- | --- | --- | --- | --- |
| X | (4, 3) | 5 | 4 ÷ 5 = 0.8 | 0.2 |
| Y | (3, 4) | 5 | 3 ÷ 5 = 0.6 | 0.4 |

向量 X 和查询的点积为 4，两者长度相乘为 5。前者除以后者就是余弦相似度。这里用 1 减去相似度得到距离。**按距离升序和按相似度降序，都先读 X。** 如果 X 说的是东分馆，查主馆的人仍然需要继续读 Y。

![查询 Q 和 X 的夹角更小。X 的余弦距离 0.2，Y 的余弦距离 0.4。](../svg/chapter_rag_03_embedding.svg)

## 把通知放进索引

一次建立索引，之后可以多次提问。给“主馆考试周安排”一份固定的来源编号 `C`。如果它有两块，就标为 `C#0`、`C#1`。过几天换成一段更短的正文，你觉得只覆盖 `C#0` 够吗？

<details>
<summary>如果没有处理第二块</summary>

`C#1` 还留在索引里。下一次搜索可能找到已经撤回的安排。更新时先比较同一来源的旧块和新块。完全相同就返回，否则分批[新增或更新](https://docs.trychroma.com/docs/collections/update-data)对应记录，再[清理](https://docs.trychroma.com/docs/collections/delete-data)旧版本多出的块。两个不同来源即使内容相同也要留两份出处。

</details>

下面的 `vector_store.py` 和第 6.2 节的 `document_loading.py` 放在一起。每批最多 50 块，嵌入函数必须按输入顺序返回向量。示例只处理一个人依次导入的小型语料。写入和清理分步执行，中断后要重新导入该来源。多人同时读写时需要单独设计版本切换。

[Chroma 的集合配置](https://docs.trychroma.com/docs/collections/configure)决定如何解释距离。此例明确选择余弦距离，并由程序传入向量。HNSW 用图结构近似搜索邻居。可以调整建图时探索的候选量和每个节点的连接数，再比较建库时间、内存和召回率。换嵌入模型或距离时请换一个新集合，重新编码全部资料。打开旧集合不会替你转换旧向量。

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

## 动手查一次

先建一个独立的练习目录，只放本例文件。使用支持上面 `configuration` 参数的 `chromadb` 版本，另装 `openai` 并配置 `OPENAI_API_KEY`。下面的[嵌入请求](https://platform.openai.com/docs/guides/embeddings)会发送原文和问题，可能计费。请只用可公开的练习数据。想先离线验证分块和排序，可直接运行 [6.5 的测试](./05_practice_qa_agent.md)。

```python
from openai import OpenAI
from vector_store import VectorStore, make_embedder

store = VectorStore.open(make_embedder(OpenAI()), name="two_notices_v1")
store.replace_source("A", "主馆平常周六 18 点闭馆。")
store.replace_source("B", "东分馆考试周周六 20 点闭馆。")
for row in store.search("考试周周六主馆几点关门？", n_results=2):
    print(row["id"], round(row["relevance"], 3), row["document"])
```

分数取决于模型。两条结果都缺了一个条件。试试加上 `where={"source": "A"}`，再把 `min_relevance` 调高。能排除东分馆，能不能从主馆的常规时间推出考试周的安排？

## 如果想在本地编码

先安装 `sentence-transformers` 并准备好模型文件。首次加载可能下载权重。本地推理也要占用内存和计算时间。这里以中文资料为例，换语言要重新测量检索效果。

```python
from sentence_transformers import SentenceTransformer
from vector_store import VectorStore

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
store = VectorStore.open(lambda texts: model.encode(texts).tolist(),
                         name="local_zh_notices_v1")
store.replace_source("A", "主馆平常周六 18 点闭馆。")
print(store.search("周六几点关门？"))
```

比较两套方案时，用相同的问题和原文，记录正确来源进入前三名的次数、等待时间、费用和向量维度。维度决定每个向量需要存多少个数，不能直接说明它更适合你的资料。

---

*下一节：[6.4 检索策略与重排序](./04_retrieval_strategies.md)*
