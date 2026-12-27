# 6.1 检索增强生成怎样回答问题

考试周的周六，你想在主馆复习到晚上七点。搜索框里输入“图书馆 考试周 周六”，前两条结果如下。你会出发吗？

![A 是主馆常规时间，周六 18 点闭馆。B 是东分馆考试周通知，周六 20 点闭馆。](../svg/rag_scope.svg)

**先别把两条通知拼到一起。** A 说对了地点，B 说对了日期。没有一条同时说对了两件事。比较稳妥的回答是“主馆平时周六六点关门。延时通知只提到东分馆，我还没查到主馆这周六的安排。”

把问题交给程序时，可以让它先查资料，再把问题和相关段落一起交给语言模型。模型据此组织回答。这种做法叫**检索增强生成**（retrieval-augmented generation，RAG）[1]。资料库里的新通知可以帮到一个没见过这份通知的模型。前提是通知已经被收录，而且真的传给了模型。

## 跟踪一条通知

![先为 A、B 建索引。收到主馆考试周的查询后检索两条，检查时发现没有一条同时符合馆名和时段。](../svg/chapter_rag_01_rag_flow.svg)

[打开交互演示](../animations/rag_flow.html)。现在索引里又多了一条通知 C。先取两条，再试三条。哪次能查到主馆的安排？这里用二维坐标算欧氏距离，方便你在纸上复核。

1. **分块。** 把一份长文件切成短段。若只保留“本周六延长开放至 20:00”，丢掉标题“东分馆”，后面就难以判断地点。每段带上标题、适用日期和来源编号。
2. **检索。** 可以用关键词，也可以把问题和段落分别编码成向量，在向量空间找邻近的段落。相近只能说明值得读。余弦相似度和距离有不同的方向，只有明确使用了 `1 − 余弦相似度` 作为距离，才能用 `1 − 距离` 还原它。
3. **核对。** 对馆名和适用时段这样的明确条件，先逐项检查。旧通知即便每个词都匹配，也可能已经失效。
4. **生成。** 给模型看通过检查的原文和来源编号，要求它只回答有依据的部分，标出缺少的信息。答完后再核对引用能否支撑结论。

## 把检索和回答拆开试

这个实验假设搜索已经返回了 A 和 B。把馆名、时段和小时提取成字段，单独检查证据能否支持回答。代码只用 Python 自带功能，不调用模型。先预测第一次会返回哪条记录，再加入新通知 C。

```python
notices = [
    ("A", "main", "regular-sat", 18),
    ("B", "east", "exam-sat", 20),
]

def closing_time(rows, site, day):
    matches = [(source, hour) for source, where, when, hour in rows
               if (where, when) == (site, day)]
    if len({hour for _, hour in matches}) != 1:
        return None
    return matches

print(closing_time(notices, "main", "exam-sat"))  # None
notices.append(("C", "main", "exam-sat", 21))
print(closing_time(notices, "main", "exam-sat"))  # [('C', 21)]
```

现在可以引用 C 说明主馆这天 21 点关门。**再试一次**，加一条 `("D", "main", "exam-sat", 18)`。此时有两条匹配记录，程序却又返回了 `None`。为什么？

<details><summary>看看两次空结果的差别</summary>

第一次一个匹配项也没有。第二次有两个时间，互相冲突。实际系统应把“缺资料”和“资料冲突”分开报告，后者还要查生效时间和更正公告。这里假设所有记录都针对同一学期，且图书馆在闭馆前连续开放。

</details>

## 找出错误出在哪一步

![只提问时无法核实，带上 A 和 B 仍缺证据，加上 C 后才能确认 21 点闭馆。](../svg/chapter_rag_01_rag_vs_llm.svg)

| 观察到的现象 | 先检查哪里 |
| --- | --- |
| 已经发布 C，结果里只有 A 和 B | 索引更新时间、分块时是否丢失标题，以及返回了几条结果 |
| 搜到了 C，模型却没有看到 | 拼接后的实际请求。过长的材料可能在传入时被截断 |
| 模型看到了 C，却引用 B 说主馆八点关门 | 逐句对照来源。把馆名、日期和时间列在一起，保留这次错误作回归样本 |
| 两张表拼起来才能回答 | 先按共同的字段关联记录，再把查到的结果交给模型解释 |

如果第一轮证据不足，可以换一种问法再查，或主动告知读者还缺什么。想了解怎样评估这些决策，见 [6.6 论文选读](./06_paper_readings.md) [2, 3]。

## 参考文献

[1] LEWIS P, PEREZ E, PIKTUS A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//NeurIPS. 2020.

[2] ASAI A, WU Z, WANG Y, et al. Self-RAG: Learning to retrieve, generate, and critique through self-reflection[C]//ICLR. 2024.

[3] GUAN X, LIU Y, LIN H, et al. CRAG — Comprehensive RAG benchmark[R]. arXiv preprint arXiv:2406.04744, 2024.

---

*下一节：[6.2 文档加载与文本分割](./02_document_loading.md)*
