# 6.4 检索策略与重排序

检索没找对文档时，先区分两种情况：正确的分块根本没被召回，还是已经找到了、但排得太靠后？

纯向量检索有两个常见的问题：

1. **语义漂移**：向量检索擅长捕捉语义相似性，但对精确的关键词匹配不够敏感。比如用户问"Error 404 怎么解决"，向量检索可能返回关于"HTTP 错误"的通用介绍，而不是包含"404"这个具体关键词的文档。

2. **召回率不足**：用户的一个问题可能有多种表述方式，单一查询可能错过一些相关文档。

针对这些问题，业界发展出了三种主要的优化策略：**混合检索**（结合向量和关键词）、**重排序**（用 LLM 对初步结果二次排序）和**查询扩展**（将一个查询拓展为多个变体）。

![三种检索优化策略对比](../svg/chapter_rag_04_retrieval.svg)

## 混合检索：向量 + 关键词

搜 `404` 时，向量检索把通用指南 `HTTP error guide` 排在具体解法 `HTTP 404 fix` 前面。加上关键词匹配后，具体解法能排到第一吗？在仓库根目录运行这个双文档实验（Python 3.10+，只需标准库）：

```bash
python3 examples/chapter06/hybrid_retrieval.py
```

```text
kb:404  vector=0.80  keyword=1.00  total=0.86
kb:http  vector=1.00  keyword=0.00  total=0.70
```

**先对齐分块 ID，再合并分数。** 实验故意把两个列表排成相反的顺序：

- `collection.get(include=["documents"])` 返回平铺的 ID 和正文，顺序是 `kb:404`、`kb:http`。BM25 沿用这些 ID 建索引。
- `collection.query(..., include=["documents", "distances"])` 按查询分组，第一组 `result["ids"][0]` 的顺序是 `kb:http`、`kb:404`。Chroma 自动返回 ID，不要把 `"ids"` 放入 `include`。

如果按行号合并，`404` 的关键词分就会加到通用指南上。按正文合并也不可靠：两份来源可能有完全相同的段落。正确做法是取两路 ID 的并集，每个 ID 只输出一次，缺少的那一项记 0。

这里的向量分是 `1 - 余弦距离`，截断到 [0, 1]，不能套用到欧氏距离。BM25 根据词频、分块长度和词的稀有程度打分。这里用正值逆文档频率 `log(1 + (N - df + 0.5) / (df + 0.5))`，`N` 是分块数，`df` 是包含该词的分块数。`404` 出现在两段中的一段，去掉公式里的 `1 +` 就会得到 `log(1) = 0`。每次查询把 BM25 分数除以本次最高分；没有命中时，所有关键词分为 0。

因此 `kb:404` 得到 `0.7 × 0.80 + 0.3 × 1.00 = 0.86`，反超只靠向量拿到 `0.70` 的通用指南。试着把调用改为 `retriever.retrieve("404", vector_weight=1)`，看第一名是否换回 `kb:http`。固定分数只能验证融合逻辑，不能证明 0.7 是最佳权重。

默认模式回放固定的向量结果，BM25 和融合都实际计算。想验证 Chroma 接口，可在独立虚拟环境里用相同的两个分块和固定二维向量运行内存版。预期输出相同，不需要模型或 API Key：

```bash
python3 -m pip install "chromadb==1.5.9"
python3 examples/chapter06/hybrid_retrieval.py --chroma
```

```python
{{#include ../../../examples/chapter06/hybrid_retrieval.py}}
```

接到 §6.3 时，使用 `hybrid = HybridRetriever(store.collection, get_embedding)`，确保查询和入库用同一个嵌入模型。默认分词器按空白切分；中文可安装并导入 `jieba` 后传入 `tokenize=jieba.lcut`，让索引和查询用同一种分词方式。这个实现适合小型静态集合，增删改分块后都要重建检索器。

## 重排序（Reranking）

初步检索（无论是向量检索还是混合检索）通常会返回一批"大致相关"的候选文档。但这些文档的排序可能并不准确——真正最相关的文档可能排在第 3 位或第 5 位。

重排序就是对初步检索结果进行"二次精排"。它的工作方式是：将查询和所有候选文档一起交给一个更强的模型（比如 gpt-4.1-mini），让模型逐一评估每个文档与查询的相关性，然后按相关性重新排序。

这种"先粗筛再精排"的两阶段架构在搜索引擎领域是标准做法——第一阶段追求**召回率**（不遗漏相关文档），第二阶段追求**精准率**（将最相关的排在最前面）。

接下来的重排序和查询扩展示例需要安装 `openai` 并配置 `OPENAI_API_KEY`，运行时会调用模型。

```python
from typing import List
from openai import OpenAI

client = OpenAI()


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
        if len(candidates) <= top_k:
            return [{"document": c, "rank": i, "original_rank": i}
                    for i, c in enumerate(candidates, 1)]
        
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

请按相关性从高到低排列全部文档编号（从 1 开始，各出现一次），返回 JSON：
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

把 §6.3 的数据接入 `hybrid` 后，调用 `AdvancedRAGPipeline(hybrid).retrieve(query)`。原问和改写分别做混合检索，同一 ID 只保留最高分，然后按原问重排。不同查询的分数各自归一化，取最高分只是启发式做法。候选不超过所需条数或模型返回的编号不是完整排列时，保留融合顺序。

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

## 小结

拿一组有答案分块标注的真实问题做对照：固定候选数，用 Recall@K 检查混合检索和查询扩展是否找回更多相关分块；固定候选集合，用 Precision@3 检查重排序是否让前三条更准。重排序无法找回候选集合之外的答案。

---

*下一节：[6.5 实战：智能文档问答 Agent](./05_practice_qa_agent.md)*
