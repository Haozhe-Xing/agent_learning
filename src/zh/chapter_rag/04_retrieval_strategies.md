# 6.4 检索策略与重排序

“主馆 5 月 16 日几点关门？”同学搜到的第一份通知标题里有“闭馆时间”，地点却是东分馆。可以做三次不同的实验。

1. **混合检索。** 同时搜意思相近的句子和出现“主馆”“5 月 16 日”的原文。
2. **重排序。** 如果主馆通知已经排在第五，把前五条重新比较，看看能否把它移到前面。要是根本没搜到它，重排这五条能解决问题吗？
3. **查询扩展。** 把“几点关门”改成“闭馆时间”再搜一次。改写时留下馆名和日期。

![三种检索优化策略对比](../svg/chapter_rag_04_retrieval.svg)

## 混合检索：向量 + 关键词

向量检索能把“关门”和“闭馆”联系起来。关键词检索则可以优先找出原文里的馆名。BM25 会参考词语在文档中出现的次数、它在整个集合中有多常见，以及文档的长度。分词、别名和日期格式都会影响结果。遇到馆名、日期这样的硬条件，仍要核对原文。

先试一次加权。向量分占 70%，关键词分占 30%。假设两个候选的余弦相似度分别为 0.8 和 0.7，归一化后的关键词分分别为 0.4 和 0.8。谁排在前面？

<details><summary>核对算式</summary>

第一条得 0.7 × 0.8 + 0.3 × 0.4 = 0.68。第二条得 0.7 × 0.7 + 0.3 × 0.8 = 0.73，反而排在前面。这里的关键词分是正分除以本次查询的最高分，未命中记为零。换一批查询再比较效果，才能判断权重是否合适。

</details>

先给每段原文一个固定 ID。比如“周六开馆时间”在向量库里叫 `hours-sat`，在关键词索引里也要用这个名字。把它临时改叫 `doc_0` 会让同一段文字占两个名额，还会算错总分。

下面的小例子适合一份固定的非空小型集合。用同一种嵌入模型写入和查询，建库时选择余弦距离。按 [Chroma 的返回格式](https://docs.trychroma.com/docs/querying-collections/query-and-get)，查询自带 ID。关键词索引从同一个集合读取文档和 ID，集合变化后要重建。四段代码按顺序放在同一文件里，实际调用模型需要配置客户端。

```python
from openai import OpenAI
from rank_bm25 import BM25Okapi  # pip install rank-bm25
import jieba  # pip install jieba (中文分词)
import numpy as np
from typing import List

client = OpenAI()

class HybridRetriever:
    """混合检索：向量相似度 + BM25 关键词匹配"""
    
    def __init__(self, collection):
        self.collection = collection
        snapshot = collection.get(include=["documents"])
        self.ids = snapshot["ids"]
        documents = snapshot["documents"]
        if not documents or not all(isinstance(doc, str) and doc.strip() for doc in documents):
            raise ValueError("需要包含非空文本的集合")
        if len(self.ids) != len(documents) or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected one unique ID per passage")
        self.documents = documents
        self.snapshot = dict(zip(self.ids, documents))

        # 初始化 BM25（基于词频的关键词检索）
        tokenized_docs = [list(jieba.cut(doc)) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
    
    def _vector_search(self, query: str, n: int = 10) -> dict:
        """向量语义搜索"""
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
        """BM25 关键词搜索"""
        tokens = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokens)
        
        # 标准化分数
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
        混合检索，融合两种检索结果
        
        Args:
            vector_weight: 向量分数权重（0-1）
            keyword_weight: 关键词分数权重（0-1）
        """
        if n <= 0:
            return []
        if not (0 <= vector_weight <= 1 and 0 <= keyword_weight <= 1
                and np.isclose(vector_weight + keyword_weight, 1)):
            raise ValueError("请使用非负且和为 1 的权重")
        vector_results = self._vector_search(query, n=n*2)
        keyword_results = self._keyword_search(query, n=n*2)
        
        # 融合分数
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
        
        # 按综合分数排序
        sorted_results = sorted(
            combined.values(),
            key=lambda x: x["combined_score"],
            reverse=True
        )
        
        return sorted_results[:n]
```

**试改一条记录。** 向量索引和关键词索引都找到同一段公告时，结果中应该只有一行，分数相加。假如你更新了公告却忘了重建关键词索引，代码一旦发现命中的 ID 或正文和快照不符，就会停下来提醒你。它只能检查这次命中的段落，集合更新后仍要主动重建索引。

## 重排序（Reranking）

初步检索（无论是向量检索还是混合检索）通常会返回一批"大致相关"的候选文档。但这些文档的排序可能并不准确——真正最相关的文档可能排在第 3 位或第 5 位。

重排序就是对初步检索结果进行"二次精排"。它的工作方式是：将查询和所有候选文档一起交给一个更强的模型，让模型逐一评估每个文档与查询的相关性，然后按相关性重新排序。

这种"先粗筛再精排"的两阶段架构在搜索引擎领域是标准做法——第一阶段追求**召回率**（不遗漏相关文档），第二阶段追求**精准率**（将最相关的排在最前面）。

```python
class Reranker:
    """使用 LLM 对初步检索结果进行重排序"""
    
    def __init__(self, model: str = "gpt-4.1-mini"):
        self.model = model
    
    def rerank(self, query: str, candidates: List[str], top_k: int = 3) -> List[dict]:
        """
        对候选文档进行重排序
        
        Args:
            query: 用户查询
            candidates: 候选文档列表
            top_k: 返回前 K 个
        
        Returns:
            重排序后的文档列表
        """
        if not candidates or top_k <= 0:
            return []
        
        # 让 LLM 评估每个候选文档的相关性
        numbered_candidates = "\n\n".join([
            f"[{i+1}] {doc[:300]}" for i, doc in enumerate(candidates)
        ])
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": f"""对以下候选文档按与查询的相关性进行排序。

查询：{query}

候选文档：
{numbered_candidates}

请按相关性从高到低排序，返回JSON格式：
只返回 JSON 对象，键名 ranked_indices，值为 1 到 {len(candidates)} 的所有编号，每个编号出现一次。"""
                }
            ],
            response_format={"type": "json_object"}
        )
        
        import json
        result = json.loads(response.choices[0].message.content)
        order = result.get("ranked_indices") if isinstance(result, dict) else None
        if (not isinstance(order, list) or not all(type(i) is int for i in order)
                or sorted(order) != list(range(1, len(candidates) + 1))):
            raise ValueError("排序必须恰好包含每个候选编号一次")
        return [
            {"document": candidates[i-1], "rank": rank, "original_rank": i}
            for rank, i in enumerate(order[:top_k], 1)
        ]
```

## 查询扩展

查询扩展解决的是"用户的表述方式可能很单一"的问题。

假设知识库中有一段文档："Python 装饰器是一种设计模式，使用 `@` 语法糖来修改函数行为。" 用户可能问"怎么用 `@` 符号"、"装饰器模式"或"函数修饰"——这些表述的语义都接近，但单一查询可能只匹配其中一种。

查询扩展的做法是：用 LLM 将用户的原始查询"改写"为多个变体，从不同角度表达相同的信息需求，然后用所有变体分别检索，合并去重后得到更全面的候选文档集。

```python
class QueryExpander:
    """通过生成多个查询变体来提升召回率"""
    
    def expand(self, query: str, n_variations: int = 3) -> List[str]:
        """生成查询的多个变体"""
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "user",
                    "content": f"""为以下查询生成 {n_variations} 个不同的变体，
以提高信息检索的召回率。变体应该从不同角度表达相同的信息需求。

原始查询：{query}

返回JSON格式：
{{"variations": ["变体1", "变体2", "变体3"]}}"""
                }
            ],
            response_format={"type": "json_object"}
        )
        
        import json
        result = json.loads(response.choices[0].message.content)
        variations = result.get("variations", [])
        
        # 原始查询 + 变体
        return [query] + variations[:n_variations]


# 使用示例
expander = QueryExpander()
expanded = expander.expand("Python 装饰器怎么用？")
print("查询扩展：")
for q in expanded:
    print(f"  - {q}")
```

## 完整高级检索管道

实测时，先在同一份带标注的问题集上分别记录召回率和前几条的准确率。扩写可能偏离原意，重排也可能把正确文档移到后面。用 `AdvancedRAGPipeline(HybridRetriever(collection))` 组合前面的模块。合并时保留原始 ID，即使两段文字相同，也能追溯到各自的出处。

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

## 小结

检索策略的进阶要点：
- **混合检索**：语义 + 关键词，互补提升召回率
- **重排序**：LLM 二次评估，提升精准率
- **查询扩展**：多角度检索，减少漏检

---

*下一节：[6.5 实战：智能文档问答 Agent](./05_practice_qa_agent.md)*
