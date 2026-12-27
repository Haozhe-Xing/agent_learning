# Preface

On Friday evening you ask your campus assistant, “Will the library be open at eight tomorrow morning?” It says yes. On Saturday you find a note on the locked door. The library opens at nine this weekend.

Where would you look for the bug? Print the documents the assistant found. Did it retrieve the regular timetable or the notice posted this week? If it found the notice, check the messages that actually reached the model.

## Follow one wrong answer

| What you find | What to try |
| --- | --- |
| The notice is from last semester. | [Filter by date and campus.](./chapter_rag/01_rag_concepts.md) |
| The right notice came back, but its last paragraph got cut off. | [Work out how much room the request and reply need.](./chapter_llm/05_model_parameters.md) |
| You wrote a function to look up hours, but its result never appeared in the conversation. | [Trace a tool call through the messages.](./chapter_langchain/03_langchain_agents.md) |
| The answer changes when you rephrase the question. | [Keep both versions as test cases.](./chapter_20_evaluation/01_evaluation_methods.md) |

If you can read a Python function and look up a key in a dictionary, you can try the first few exercises. If you already build tools, open the [complete coding assistant](./chapter_23_coding_agent/05_full_implementation.md) and find the two decisions that govern its loop. When does it call a tool? When does it stop?

## How to Use This Book?

![Recommended Learning Path](./svg/preface_learning_path.svg)

Start with [Part 1](./part1.md) for an introduction to using language models. Continue with [Part 2](./part2.md) to see how tools, memory, planning, and evaluation fit into Agent development.

**Chapter Structure**:

1. **Concept Explanation** — Core concepts explained in plain language with analogies
2. **Architecture Diagrams** — Clear diagrams showing system design
3. **Code Practice** — Run the linked examples and work through the accompanying design exercises
4. **Exercise Challenges** — Hands-on exercises to reinforce learning
5. **Further Reading** — Recommended papers and resources

## Technology Stack Overview

This book primarily uses the following technology stack:

- **Programming Language**: Python 3.11+
- **Core Frameworks**: LangChain, LangGraph, OpenAI Agents SDK
- **LLM Services**: OpenAI API (GPT-4o/GPT-5), Anthropic (Claude 4), Open-source models (Llama 4, Qwen 3)
- **Agent Protocols**: MCP (Model Context Protocol), A2A (Agent-to-Agent), ANP (Agent Network Protocol)
- **Vector Databases**: ChromaDB, FAISS
- **Web Framework**: FastAPI
- **Other Tools**: Docker, Pydantic, asyncio, uv

---

[Start with Chapter 1](./chapter_intro/README.md)
