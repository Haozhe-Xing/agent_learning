# 前言

周五晚上，你问校园助手：“明早八点，图书馆开门吗？”它说开。第二天你走到门口，才发现公告写着“本周六九点开放”。

你会先改哪一行代码？先别急着换模型。把助手查到的资料打印出来，看看它拿到的是平日作息表，还是这周刚发的通知。如果它看到了通知却没用上，再去查模型实际读到的消息。

## 从一次答错开始

| 在程序里看到了什么 | 下一步可以试什么 |
| --- | --- |
| 搜到了上学期的旧公告 | [把日期和校区加进检索条件](./chapter_rag/01_rag_concepts.md) |
| 通知在检索结果里，发给模型时却少了最后一段 | [算算输入和输出还剩多少空间](./chapter_llm/05_model_parameters.md) |
| 代码里写了查开放时间的函数，运行记录里却找不到它的返回值 | [跟着一次工具调用读消息记录](./chapter_langchain/03_langchain_agents.md) |
| 这次答对了，换个问法又错了 | [把两个问法都留作测试](./chapter_20_evaluation/01_evaluation_methods.md) |

会读 Python 函数和字典，就可以动手做前几章的练习。已经写过小工具的话，可以直接看[编程助手的完整实现](./chapter_23_coding_agent/05_full_implementation.md)，找找它在哪一步决定调用工具，又在哪一步停下来。

## 如何使用这本书？

![推荐学习路线](./svg/preface_learning_path.svg)

如果你只是想先了解**大模型怎么用**，暂时不打算学习 Agent 开发、代码实战或底层原理，可以先只看 [第一部分：入门篇](./part1.md)。这一部分会用更适合零基础读者的方式，讲清楚大模型能做什么、怎么提问、如何选择工具，以及新手应该怎样开始使用。

准备动手开发 Agent 时，可以从 [第二部分：核心能力篇](./part2.md) 找到工具调用、记忆、规划和自我改进的学习顺序。

**每章结构**：

1. **概念讲解** —— 用通俗的语言和类比解释核心概念
2. **架构图示** —— 用清晰的图表展示系统设计
3. **代码实战** —— 运行配套示例，动手完成相关设计练习
4. **练习挑战** —— 动手练习巩固所学
5. **延伸阅读** —— 推荐论文和资源

## 技术栈概览

本书主要使用以下技术栈：

- **编程语言**：Python 3.11+
- **核心框架**：LangChain, LangGraph, OpenAI Agents SDK
- **LLM 服务**：OpenAI API, Anthropic（Claude 系列）, 开源模型（Llama, Qwen 等）
- **Agent 协议**：MCP（Model Context Protocol）, A2A（Agent-to-Agent）, ANP（Agent Network Protocol）
- **向量数据库**：ChromaDB, FAISS
- **Web 框架**：FastAPI
- **其他工具**：Docker, Pydantic, asyncio, uv

---

[从第一章开始读](./chapter_intro/README.md)
