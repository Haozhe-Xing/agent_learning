# 6.1 How retrieval-augmented generation answers a question

You want to study at the main library until 7 pm on the Saturday of exam week. You search for “library exam week Saturday” and get these two results. Would you make the trip?

![A gives regular Saturday hours at the main library, closing at 6 pm. B announces an exam Saturday extension to 8 pm at the East branch.](../svg/rag_scope.svg)

**Keep the notices separate.** A gives the right place. B gives the right date. Neither gives both. A useful answer would be “The main library usually closes at 6 pm on Saturdays. The extension mentions only the East branch. I couldn’t confirm this Saturday’s hours at the main library.”

A program can search for passages, then give the language model both the question and those passages to compose a reply. This is **retrieval-augmented generation** (RAG) [1]. Even a model trained before the notice appeared can refer to it, provided the system indexed it and included it in this request.

## Trace one notice

![Index A and B. A query for Main on exam Saturday retrieves both, but neither covers the right branch and period.](../svg/chapter_rag_01_rag_flow.svg)

[Open the interactive walkthrough](../animations/rag_flow.html). A new notice, C, has joined the index. Retrieve two passages, then three. Which search finds the hours for Main? The example uses Euclidean distances in two dimensions so you can check the ranking by hand.

1. **Split.** Keep the heading, effective dates and source ID with each chunk. “Open until 8 pm this Saturday” loses a crucial detail if the heading “East branch” gets cut off.
2. **Retrieve.** Match keywords, or encode the query and passages as vectors and find nearby passages. Proximity gives a reason to read a passage. Check how the index measures distance. You can recover cosine similarity as `1 − distance` only when distance is defined as one minus cosine similarity.
3. **Check.** Verify explicit constraints such as location and date. An expired notice might match every word in the question.
4. **Generate.** Supply the checked passages and their IDs. Ask for supported claims and any gaps. Then check that each cited source actually supports the answer.

## Test retrieval separately from writing

Suppose search has already returned A and B. Extract the site, time period and closing hour into fields so you can test the evidence on its own. The exercise uses plain Python and makes no model calls. Predict what the first lookup will return, then add notice C.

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

C now supports a closing time of 9 pm at the main library. **Try one more change.** Append `("D", "main", "exam-sat", 18)`. Two notices now match, yet the function returns `None` again. Why?

<details><summary>Compare the two empty results</summary>

The first lookup found nothing. The last found conflicting hours. A real system should distinguish missing information from a conflict and look for corrections or effective dates. We assumed all notices refer to the same term and that the library stays open continuously until closing.

</details>

## Locate the mistake

![Without evidence the time is unverified. A and B still leave a gap. C confirms a 21:00 close.](../svg/chapter_rag_01_rag_vs_llm.svg)

| What you observe | Where to look first |
| --- | --- |
| C has been published but search returns only A and B | Check the index date, whether splitting lost the heading and the number of results requested |
| Search found C but the model never saw it | Inspect the actual request. Long passages may have been trimmed |
| C was included, yet the answer cites B for an 8 pm closing at the main library | Check each claim against its source. Record the site, date and hour together and keep the failure as a regression case |
| A question needs facts from two tables | Join the records on their shared fields, then give the result to the model to explain |

If the first search falls short, try a more specific query or tell the reader which fact is missing. See [the papers in 6.6](./06_paper_readings.md) for ways to assess these decisions [2, 3].

## References

[1] LEWIS P, PEREZ E, PIKTUS A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//NeurIPS. 2020.

[2] ASAI A, WU Z, WANG Y, et al. Self-RAG: Learning to retrieve, generate, and critique through self-reflection[C]//ICLR. 2024.

[3] GUAN X, LIU Y, LIN H, et al. CRAG — Comprehensive RAG benchmark[R]. arXiv preprint arXiv:2406.04744, 2024.

---

*Next: [6.2 Document Loading and Text Splitting](./02_document_loading.md)*