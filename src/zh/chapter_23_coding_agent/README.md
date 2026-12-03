# 第23章 项目实战：AI 编程助手

> 从零构建一个能理解代码、生成代码、写测试和修 Bug 的 AI 编程助手。

---

**[运行离线补丁验证练习](./05_full_implementation.md#动手验证一份代码补丁)**，用同一组验收测试观察第一份候选补丁失败、第二份通过。练习只需 Git 和 Python 3.10+。本章其他小节讲解如何用代码片段组装调用模型的编程助手。

## 🎓 学习目标

完成本章学习后，你将能够：

- ✅ 综合运用工具调用、记忆系统、RAG、规划推理等核心能力
- ✅ 设计和实现一个完整的 AI 编程助手架构
- ✅ 实现代码索引、语义搜索、代码生成与 Diff 修改
- ✅ 实现自动测试生成和 Bug 修复的全流程
- ✅ 交付一个可实际使用的 AI 编程辅助工具

## 📚 本章结构

本章是第一个综合实战项目。我们将综合运用前面所学的 Agent 核心技术——工具调用、记忆系统、RAG、规划推理——构建一个能真正帮助开发者的 AI 编程助手。

| 小节 | 内容 | 难度 |
|------|------|------|
| [23.1 项目架构设计](./01_architecture.md) | 整体方案和组件设计 | ⭐⭐ |
| [23.2 代码理解与分析能力](./02_code_understanding.md) | AST 解析、语义搜索 | ⭐⭐⭐ |
| [23.3 代码生成与修改能力](./03_code_generation.md) | 结构化生成、Diff 修改 | ⭐⭐⭐ |
| [23.4 测试生成与 Bug 修复](./04_testing_debugging.md) | 自动测试、诊断修复 | ⭐⭐⭐ |
| [23.5 集成设计：从组件到助手](./05_full_implementation.md) | 整合所有组件 | ⭐⭐⭐⭐ |

## 🔗 学习路径

> **核心前置知识**：[第3章 工具调用（Tool Use / Function Calling）](../chapter_tools/README.md)、[第6章 检索增强生成（RAG）](../chapter_rag/README.md)、[第13章 LangGraph：构建有状态的 Agent](../chapter_langgraph/README.md)
> 推荐但非必须：[第20章 Agent 的评估与优化](../chapter_20_evaluation/README.md)
>
> **同系列项目**：
> - 📊 [第24章 项目实战：智能数据分析 Agent](../chapter_24_data_agent/README.md)
> - 🎨 [第25章 项目实战：多模态 Agent](../chapter_25_multimodal/README.md)

---

*下一节：[23.1 项目架构设计](./01_architecture.md)*
