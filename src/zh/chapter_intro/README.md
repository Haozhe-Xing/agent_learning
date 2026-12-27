# 第1章 什么是 Agent？

## 本章概览

在[图书馆练习](../getting_started/first_chat.md)里，你把通知交给助手，它读完以后回答了问题。现在把通知拿走，只问一句“明早八点半能进图书馆吗？”助手得先弄清你说的是哪座图书馆。

如果给它一个查询校内公告的工具，它能否选对校区、找出适用日期，再根据查询结果回答？如果没查到，它会追问你，还是随口报一个时间？这章就从这些决定讲起。同一个聊天产品，接入的工具和权限不同，能完成的任务也会不同。

![Agent 执行链路总览](../svg/chapter_intro_agent_chain.svg)

上图可以先帮你建立一个完整 Agent 直觉：用户提出目标后，系统会把任务、上下文、记忆、知识库和可用技能等一起组织成 Prompt，交给大语言模型进行推理和决策。模型不会只生成一次答案，而是会在 `Reason → Action → Observe → Update` 的循环中不断推进任务：先思考下一步，再调用工具或访问文件、API，随后根据外部反馈修正计划，直到产出最终结果。

其中，`Memory` 负责保存长期偏好、历史决策和可复用经验；`RAG` 负责从文档或知识库中检索可靠资料；`Skill 库` 则沉淀常见任务流程和工具使用方式。理解这张图后，你会更容易看清 Agent 与普通聊天机器人的区别：聊天机器人主要是在回答问题，而 Agent 是在带着目标、工具和反馈闭环持续完成任务。

## 🎓 学习目标

完成本章学习后，你将能够：

- ✅ 清晰地定义什么是 AI Agent
- ✅ 理解 Agent 从简单聊天机器人到复杂智能体的演进历程
- ✅ 掌握 Agent 的核心架构：感知-思考-行动循环
- ✅ 区分 Agent 与传统程序、聊天机器人的本质差异
- ✅ 了解 Agent 在各行各业的典型应用场景
- ✅ 了解智能体发展史，从符号主义到大模型驱动的演进脉络

## 📚 本章结构

![1.1 从聊天机器人到智能体，1.2 Agent 的定义与特征，1.3 感知、思考与行动，1.4 Agent 与传统程序，1.5 Agent 的应用场景，1.6 智能体发展史](../svg/chapter_intro_readme_structure.svg)

---

## 🔗 学习路径

本书共 6 个部分、26 章，其中包括第 16A 章 OpenCode V2。图中节点左侧的色条标出了各条路线经过的章节。

![AI Agent 全书学习路径全景图](../svg/learning_path_overview.svg)

### 三条推荐路线

- **快速上手**，适合产品与管理者<br>
  [1 Agent 基础](../chapter_intro/README.md) → [3 工具调用](../chapter_tools/README.md) → [8 Harness 工程](../chapter_harness/README.md) → [12 LangChain](../chapter_langchain/README.md) → [23 编程助手](../chapter_23_coding_agent/README.md)

- **工程师路线**，适合系统学习开发的读者<br>
  [1 Agent 基础](../chapter_intro/README.md) → [2 大模型基础](../chapter_llm/README.md) → [3 工具调用](../chapter_tools/README.md) → [4 记忆系统](../chapter_memory/README.md) → [5 规划推理](../chapter_planning/README.md) → [7 上下文工程](../chapter_context_engineering/README.md) → [12 LangChain](../chapter_langchain/README.md) → [13 LangGraph](../chapter_langgraph/README.md) → [16 Claude Code](../chapter_claude_code/README.md) → [22 部署生产](../chapter_22_deployment/README.md) → [23 编程助手](../chapter_23_coding_agent/README.md)

- **研究者路线**，适合关注训练与评估的读者<br>
  [1 Agent 基础](../chapter_intro/README.md) → [2 大模型基础](../chapter_llm/README.md) → [4 记忆系统](../chapter_memory/README.md) → [5 规划推理](../chapter_planning/README.md) → [10 Agentic RL](../chapter_agentic_rl/README.md) → [11 自我进化](../chapter_self_evolving/README.md) → [18 多 Agent 协作](../chapter_18_multi_agent/README.md) → [20 评估优化](../chapter_20_evaluation/README.md)

第 23–25 章的综合项目把工具、框架与评估方法串起来，适合在学完所选路线后动手实践。

### 后续推荐

> - 👉 [第2章 大语言模型基础](../chapter_llm/README.md) — 理解 Agent 的"大脑"
> - 👉 [附录 F：开发环境搭建](../chapter_setup/README.md) — 搭好工具，开始动手

---

[1.1 从聊天机器人到智能体](./01_evolution.md)
