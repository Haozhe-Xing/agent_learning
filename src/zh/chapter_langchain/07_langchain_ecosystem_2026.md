# 12.7 LangChain 生态 2026

> 本节介绍 LangChain v1、Deep Agents 和托管运行的职责，以及如何迁移旧版工具调用代码。

---

## LangChain 生态全景

LangChain 已经从一个单一框架发展为一个完整的生态系统。截至 2026 年，LangChain 生态的核心成员如下：

| 工具 | 定位 | 核心价值 |
|------|------|---------|
| **LangChain** | 核心编排框架 | 组件抽象 + LCEL 表达式语言 |
| **LangGraph** | 有状态 Agent 框架 | 图结构编排、循环、人机协作 |
| **Deep Agents** | 可复用的 Agent Harness | 文件系统、上下文管理、子 Agent 与可选的规划和 Skills |
| **LangSmith Managed Agents（Beta）** | Deep Agents 的托管服务 | 声明 Agent 行为，由平台组装和运行 |
| **LangSmith Agent Server** | Agent 运行时 | 管理线程和运行任务，支持持久执行与流式输出 |
| **LangSmith** | Agent 工程平台 | 追踪、评估、Prompt 管理与部署运行 |

用研究助手串起这几层。LangChain 提供模型和工具接口，LangGraph 控制搜索、复核和重试的顺序。若还需要文件管理和子 Agent，可以用 Deep Agents。最后再决定由谁运行它。

---

## Deep Agents 与 LangSmith Managed Agents

第 7–9 章分别讨论了上下文工程、Harness 和 Skills。研究助手可以把查到的资料写进文件，把专题检索分给子 Agent，再按 Skill 描述的步骤汇总来源。**Deep Agents 将这些能力组合成可复用的 Harness**，通过 LangGraph 运行时支持持久执行、流式输出和人工审批。[5]

### Managed 增加了什么？

**LangSmith Managed Agents**（旧称 Managed Deep Agents，简称 MDA）复用开源 Deep Agents Harness，在 LangSmith Agent Server 上运行。你定义研究助手要用的模型、指令和工具，平台负责组装和运行。旧资料中的 `mda` 命令和 `managed_deepagents` 导入名仍能在[官方指南](https://docs.langchain.com/langsmith/python/managed-agents-overview)中看到。

| 关注点 | Deep Agents SDK 自行运行 | LangSmith Managed Agents 托管运行 |
|--------|----------------------|-----------------------------|
| Agent 定义 | `create_deep_agent` 返回编译后的 Agent | `define_deep_agent` 返回定义，由平台编译 |
| 业务行为 | 配置模型、指令、工具和可选能力 | 在项目文件中声明模型、指令、工具和可选能力 |
| 运行基础设施 | 自行配置 backend、store、checkpointer 和服务 | 由托管运行时提供相关组件和生命周期管理 |
| 选择依据 | 需要自行运行或自定义底层组件 | 希望沿用现成 Harness，减少基础设施工作 |

### 将 Agent 行为组织为项目文件

研究助手可以从一个小目录开始，只添加任务需要的能力：

```text
research-assistant/
├── agent.py          # 模型与核心配置
├── instructions.md   # 行为指令
├── tools/            # 搜索等业务工具
└── skills/           # 按需加载的研究流程
```

`agent.py` 声明 Agent 定义，工具实现在 `tools/` 中。指令说明如何完成研究任务，Skills 封装可复用的操作流程。上传项目后，托管运行时负责将定义组装成可运行的 Agent。[6]

这与前文的能力划分一致：**Tool 提供动作，Skill 描述流程，Harness 管理执行，托管运行时负责运行基础设施**。掌握这一划分后，可以按任务需要逐步添加能力；完整配置和部署步骤见官方文档。[6]

> **如何选择？** 简单工具调用可使用 LangChain Agent。需要显式控制流程时可编写 LangGraph 工作流。即使选择托管，开发者仍需验证业务工具的正确性、设置权限并评估效果。详见 [22.1 Agent 应用的部署架构](../chapter_22_deployment/01_deployment_architecture.md)。

> 截至 2026 年 12 月，官方将 **LangSmith Managed Agents** 标为 Beta。开源 Deep Agents SDK 和底层 Agent Server 各有自己的版本说明。部署前请核对[托管服务的环境要求](https://docs.langchain.com/langsmith/python/managed-agents-overview)和 [CLI 与 SDK 更新记录](https://docs.langchain.com/langsmith/python/managed-agents-changelog)。

---

## 部署与 MCP 集成

LangSmith Agent Server 提供持久执行、线程状态和流式接口，可部署到 LangSmith Cloud、自有云或自托管环境。选择前明确谁管理执行环境、检查点、故障恢复和身份校验。维护 LangServe 项目时参考其仓库文档，部署有状态 Agent 时参考 [LangSmith Agent Server 部署指南](https://docs.langchain.com/langsmith/deploy-overview)及[第 22 章](../chapter_22_deployment/README.md)。

本地开发时，用 `langgraph.json` 注册图的 Python 导出对象，执行 `langgraph dev` 测试线程、调用和流式返回。生产前可用 `langgraph up` 验证带 PostgreSQL 的运行环境。参见[本地开发与测试](https://docs.langchain.com/langsmith/local-dev-testing)。

LangChain 的 `MCPAdapter` 通过 `list_tools()` 发现远程工具，供 `create_agent` 使用。`langchain.mcp` 接口也处于 Beta，要求 `langchain[mcp]>=1.4.0`。从 `langchain` 1.6 起，适配器创建的客户端默认每次请求超时为 5 分钟。工具调用超时或断连时，模型会收到表示错误的 `ToolMessage`。如果工具会写入外部服务，重试前要先确认上一次请求是否已经生效。参见 [LangChain MCP 集成](https://docs.langchain.com/oss/python/langchain/mcp)、[12 月 10 日更新记录](https://docs.langchain.com/oss/python/releases/changelog)和 [19.5 SDK 示例](../chapter_19_protocol/05_practice_mcp_integration.md)。

## 从旧版迁移到 v1

| 旧写法 | v1 写法 |
|---|---|
| `AgentExecutor` + `create_openai_tools_agent` | `create_agent(model, tools, system_prompt=...)` |
| `langgraph.prebuilt.create_react_agent` | `langchain.agents.create_agent` |
| `input`、`chat_history`、`agent_scratchpad` | `messages` 和可选 checkpointer；用 `thread_id` 区分会话 |
| 手工插入前置或后置 hook | Agent middleware |
| `LLMChain` 等旧组件 | 固定流程用 LCEL，兼容需求用 `langchain-classic` |

迁移后比较工具参数、返回消息和失败行为。标准工具调用可从[第 12.3 节](./03_langchain_agents.md)开始。需要直接控制图的状态和执行顺序时，编写 [LangGraph 状态图](../chapter_langgraph/README.md)。详见 [LangChain v1 迁移指南](https://docs.langchain.com/oss/python/migrate/langchain-v1)。

## 参考资料

[5] LangChain Team. [Deep Agents Overview](https://docs.langchain.com/oss/python/deepagents/overview). 查阅日期：2026-12-27。

[6] LangChain Team. [LangSmith Managed Agents](https://docs.langchain.com/langsmith/python/managed-agents-overview). 查阅日期：2026-12-27。
