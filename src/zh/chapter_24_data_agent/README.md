# 第24章 项目实战：智能数据分析 Agent

> 用自然语言做数据分析——从 "帮我分析上月销售" 到完整的分析报告。

---

## 🎓 学习目标

完成本章学习后，你将能够：

- ✅ 设计智能数据分析 Agent 的完整架构
- ✅ 实现自然语言到 SQL 的安全转换和多种数据库连接方式
- ✅ 构建自动化数据分析和可视化能力，用 LLM 从数据中提取洞察
- ✅ 自动生成结构化的数据分析报告
- ✅ 交付一个端到端可用的数据分析 Agent

## 📚 本章结构

数据分析是 Agent 最实用的应用场景之一。本章构建一个智能数据分析 Agent，让用户用自然语言描述分析需求，Agent 自动完成 SQL 查询、统计分析、图表生成和报告输出。

| 小节 | 内容 | 难度 |
|------|------|------|
| [24.1 需求分析与架构设计](./01_requirements.md) | 功能规划和架构 | ⭐⭐ |
| [24.2 数据连接与查询](./02_data_connection.md) | Text-to-SQL、安全访问 | ⭐⭐⭐ |
| [24.3 自动化分析与可视化](./03_analysis_visualization.md) | 统计分析、图表生成 | ⭐⭐⭐ |
| [24.4 报告生成与导出](./04_report_generation.md) | Markdown 报告 | ⭐⭐ |
| [24.5 集成设计与可运行底座](./05_full_implementation.md) | 整合所有组件 | ⭐⭐⭐⭐ |

## 🔗 学习路径

> **核心前置知识**：[第3章 工具调用（Tool Use / Function Calling）](../chapter_tools/README.md)、[第5章 规划与推理（Planning & Reasoning）](../chapter_planning/README.md)、[第13章 LangGraph：构建有状态的 Agent](../chapter_langgraph/README.md)
> 推荐但非必须：[第20章 Agent 的评估与优化](../chapter_20_evaluation/README.md)
>
> **同系列项目**：
> - 🔨 [第23章 项目实战：AI 编程助手](../chapter_23_coding_agent/README.md)
> - 🎨 [第25章 项目实战：多模态 Agent](../chapter_25_multimodal/README.md)

---

*下一节：[24.1 需求分析与架构设计](./01_requirements.md)*
