# Chapter 23: Project Practice: AI Coding Assistant

> Build an AI coding assistant from scratch that can understand code, generate code, write tests, and fix bugs.

---

## Chapter Overview

This chapter is the first comprehensive hands-on project. We will apply the core Agent technologies learned so far — tool calling, memory systems, RAG, planning and reasoning — to build an AI coding assistant that truly helps developers.

**[Run the offline patch verification workshop](./05_full_implementation.md#run-the-patch-verification-workshop)** to see a candidate fix fail and a second one pass the same acceptance tests. You only need Git and Python 3.10+. The remaining sections explain how to assemble the model-backed assistant from code snippets.

## Chapter Goals

- ✅ Design the overall architecture of a coding assistant
- ✅ Implement code indexing and semantic search
- ✅ Build code generation and modification capabilities
- ✅ Implement automatic test generation and bug fixing
- ✅ Integrate everything into a complete, usable tool

## Chapter Structure

| Section | Content | Difficulty |
|---------|---------|-----------|
| [23.1 Project Architecture Design](./01_architecture.md) | Overall plan and component design | ⭐⭐ |
| [23.2 Code Understanding and Analysis](./02_code_understanding.md) | AST parsing, semantic search | ⭐⭐⭐ |
| [23.3 Code Generation and Modification](./03_code_generation.md) | Structured generation, diff modification | ⭐⭐⭐ |
| [23.4 Test Generation and Bug Fixing](./04_testing_debugging.md) | Automated testing, diagnostic repair | ⭐⭐⭐ |
| [23.5 Integration Design: From Components to Assistant](./05_full_implementation.md) | Integrating all components | ⭐⭐⭐⭐ |

## 🔗 Learning Path

> **Core Prerequisites**: [Chapter 3: Tool Calling](../chapter_tools/README.md), [Chapter 6: RAG](../chapter_rag/README.md), [Chapter 13: LangGraph](../chapter_langgraph/README.md)
> Recommended but not required: [Chapter 20: Agent Evaluation and Optimization](../chapter_20_evaluation/README.md)
>
> **Related Projects**:
> - 📊 [Chapter 24: Data Analysis Agent](../chapter_24_data_agent/README.md)
> - 🎨 [Chapter 25: Multimodal Agent](../chapter_25_multimodal/README.md)

---

*Next: [23.1 Project Architecture Design](./01_architecture.md)*
