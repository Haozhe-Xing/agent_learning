# Chapter 1: What is an Agent?

> 🎯 *"An Agent is not just a chatbot — it is an intelligent entity capable of autonomously perceiving its environment, making decisions, and taking action."*

## Chapter Overview

Welcome to the world of Agent development! In this chapter, we start from the most fundamental concepts to help you build a comprehensive understanding of AI Agents.

If you've used conversational AI like ChatGPT or Claude, you might wonder: "Aren't these Agents?" In fact, there is a fundamental difference. A true Agent doesn't just "talk" — it can "do things." It can use tools, access databases, call APIs, execute code, and even formulate plans and self-correct.

This chapter will help you understand these core differences and lay a solid conceptual foundation for the hands-on development ahead.

![Agent Execution Chain Overview](../svg/chapter_intro_agent_chain.svg)

The diagram above helps you build a complete Agent intuition: after the user proposes a goal, the system organizes the task, context, memory, knowledge base, and available skills together into a Prompt, which is then fed to the LLM for reasoning and decision-making. The model does not generate a single answer — instead, it advances the task through a `Reason → Action → Observe → Update` loop: first think about the next step, then invoke tools or access files and APIs, then adjust the plan based on external feedback, and iterate until a final result is produced.

Within this loop, `Memory` is responsible for storing long-term preferences, historical decisions, and reusable experiences; `RAG` retrieves reliable materials from documents or knowledge bases; the `Skill Library` captures common task workflows and tool usage patterns. After understanding this diagram, you will more easily see the difference between an Agent and a regular chatbot: a chatbot mainly answers questions, while an Agent continuously completes tasks with goals, tools, and a feedback loop.

## 🎓 Learning Objectives

After completing this chapter, you will be able to:

- ✅ Clearly define what an AI Agent is
- ✅ Understand the evolution of Agents from simple chatbots to complex intelligent entities
- ✅ Master the core architecture of Agents: the Perception-Thinking-Action loop
- ✅ Distinguish the essential differences between Agents, traditional programs, and chatbots
- ✅ Understand typical application scenarios of Agents across various industries
- ✅ Understand the history of intelligent agents, from symbolic AI to the evolution driven by large models

## 📑 Chapter Structure

![1.1 From chatbots to agents, 1.2 What defines an agent, 1.3 The perceive–think–act loop, 1.4 Agents and traditional programs, 1.5 Where agents are used, 1.6 A history of intelligent agents](../svg/chapter_intro_readme_structure.svg)

## ⏱️ Estimated Study Time

Approximately **45–60 minutes** (including thinking exercises)

## 💡 Prerequisites

- No background knowledge in AI or Agents required
- Basic understanding of programming concepts is helpful (but not required)

---

## 🔗 Learning Path

The book has 26 chapters across six parts, including Chapter 16A on OpenCode V2. On the map, the colored strips show which routes include each chapter.

![AI Agent Complete Learning Path Overview](../svg/learning_path_overview.svg)

### Three Recommended Routes

- **Fast track** for product leads<br>
  [1 Agent basics](../chapter_intro/README.md) → [3 Tool calling](../chapter_tools/README.md) → [8 Harness engineering](../chapter_harness/README.md) → [12 LangChain](../chapter_langchain/README.md) → [23 Coding assistant](../chapter_23_coding_agent/README.md)

- **Engineer track** for developers<br>
  [1 Agent basics](../chapter_intro/README.md) → [2 LLM fundamentals](../chapter_llm/README.md) → [3 Tool calling](../chapter_tools/README.md) → [4 Memory](../chapter_memory/README.md) → [5 Planning](../chapter_planning/README.md) → [7 Context engineering](../chapter_context_engineering/README.md) → [12 LangChain](../chapter_langchain/README.md) → [13 LangGraph](../chapter_langgraph/README.md) → [16 Claude Code](../chapter_claude_code/README.md) → [22 Deployment](../chapter_22_deployment/README.md) → [23 Coding assistant](../chapter_23_coding_agent/README.md)

- **Researcher track** for readers studying agent training and evaluation<br>
  [1 Agent basics](../chapter_intro/README.md) → [2 LLM fundamentals](../chapter_llm/README.md) → [4 Memory](../chapter_memory/README.md) → [5 Planning](../chapter_planning/README.md) → [10 Agentic RL](../chapter_agentic_rl/README.md) → [11 Self-evolving agents](../chapter_self_evolving/README.md) → [18 Collaboration](../chapter_18_multi_agent/README.md) → [20 Evaluation](../chapter_20_evaluation/README.md)

Chapters 23–25 bring the tools, frameworks, and evaluation methods together in capstone projects.

### Recommended Next Steps

> - 👉 [Chapter 2: LLM Fundamentals](../chapter_llm/README.md) — Understand the Agent's "brain"
> - 👉 [Appendix F: Development Environment Setup](../chapter_setup/README.md) — Set up tools and start building

---

[1.1 From Chatbots to Intelligent Agents](./01_evolution.md)
