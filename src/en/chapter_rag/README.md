# Chapter 6. Retrieval-augmented generation

Someone asks when the library closes. An assistant finds a real notice and copies “8 pm” exactly. The student arrives to find a locked door. The notice was for another branch. To track down the mistake, put the question, the passages retrieved and the final answer side by side.

| Question | Section |
| --- | --- |
| Is a relevant document enough to answer? | [6.1 Follow a closing notice](./01_rag_concepts.md) |
| What if the branch name and opening hours end up in different chunks? | [6.2 Load and split documents](./02_document_loading.md) |
| How do we match “shut for the day” to “closing time”? | [6.3 Embeddings and vector databases](./03_embeddings_vectordb.md) |
| Which of ten notices should come first? | [6.4 Retrieval and reranking](./04_retrieval_strategies.md) |
| How can readers check a citation? | [6.5 Build a document Q&A assistant](./05_practice_qa_agent.md) |
| How do researchers tell whether retrieval helped? | [6.6 Selected papers on RAG](./06_paper_readings.md) |
| If evidence spans several sources, what should we look up next? | [6.7 GraphRAG and retrieval decisions](./07_advanced_rag.md) |

Start with the paper exercise in 6.1. To build the system, work through 6.2 to 6.5. Then read about [managing context](../chapter_context_engineering/README.md) to decide how to arrange retrieved material. [Chapter 4](../chapter_memory/README.md) covers memory and [Chapter 13](../chapter_langgraph/README.md) covers workflows.
