# 12.7 LangChain Ecosystem 2026

> This section covers the roles of LangChain v1, Deep Agents, and managed execution, and how to migrate older tool-calling code.

---

## The LangChain Ecosystem at a Glance

LangChain has grown from a single framework into a complete ecosystem. As of 2026, the core members of the LangChain ecosystem are:

| Tool | Positioning | Core value |
|------|-------------|------------|
| **LangChain** | Core orchestration framework | Component abstractions + the LCEL expression language |
| **LangGraph** | Stateful Agent framework | Graph-based orchestration, loops, human-in-the-loop |
| **Deep Agents** | Reusable Agent Harness | Filesystem, context management, subagents, and optional planning and Skills |
| **LangSmith Managed Agents (beta)** | Managed service for Deep Agents | Declare agent behavior and let the platform assemble and run the agent |
| **LangSmith Agent Server** | Agent runtime | Threads, runs, durable execution, and streaming |
| **LangSmith** | Agent engineering platform | Tracing, evaluation, prompt management, and deployment |

Consider a research assistant. LangChain provides the model and tool interfaces. LangGraph controls the order of searches, reviews, and retries. Deep Agents adds file management and subagents. You can then decide who runs the assistant.

---

## Deep Agents and LangSmith Managed Agents

Chapters 7–9 covered context engineering, harnesses, and skills. Our assistant can save findings to files, delegate focused searches to subagents, and follow a skill to compile the sources. **Deep Agents combines those capabilities in a reusable harness** and uses the LangGraph runtime for durable execution, streaming, and human approval.[5]

### What Does Managed Execution Add?

**LangSmith Managed Agents** (formerly Managed Deep Agents, or MDA) runs the open-source Deep Agents harness on LangSmith Agent Server. You define the research assistant’s model, instructions, and tools. The platform assembles and runs the agent. The [official guide](https://docs.langchain.com/langsmith/python/managed-agents-overview) still uses the `mda` command and the `managed_deepagents` import name.

| Concern | Run the Deep Agents SDK yourself | Use LangSmith Managed Agents |
|---------|-----------------------------|---------------------------------------|
| Agent definition | `create_deep_agent` returns a compiled Agent | `define_deep_agent` returns a definition that the platform compiles |
| Business behavior | Configure the model, instructions, tools, and optional capabilities | Declare the model, instructions, tools, and optional capabilities in project files |
| Runtime infrastructure | Configure your own backend, store, checkpointer, and server | The managed runtime supplies these components and manages their lifecycle |
| Selection criterion | You need to run it yourself or customize underlying components | You want the ready-made Harness with less infrastructure work |

### Organizing Agent Behavior as Project Files

A research assistant can start with a small directory, adding only the capabilities its task needs:

```text
research-assistant/
├── agent.py          # Model and core configuration
├── instructions.md   # Behavioral instructions
├── tools/            # Business tools such as search
└── skills/           # Research workflows loaded on demand
```

`agent.py` declares the Agent definition, with tool implementations in `tools/`. Instructions describe how to complete research tasks, while Skills package reusable procedures. After the project is uploaded, the managed runtime assembles the definition into a runnable Agent.[6]

This follows the capability boundaries introduced earlier: **Tools provide actions, Skills describe procedures, the Harness manages execution, and the managed runtime supplies runtime infrastructure**. With these boundaries in mind, add capabilities as the task requires them; see the official documentation for complete configuration and deployment steps.[6]

> **How should you choose?** For simple tool calls, use a LangChain agent. For explicit control flow, build a LangGraph workflow. With managed execution, you still need to test business tools, set permissions, and evaluate outcomes. See [22.1 Agent Application Deployment Architecture](../chapter_22_deployment/01_deployment_architecture.md).

> As of December 2026, **LangSmith Managed Agents** is in beta. The open-source Deep Agents SDK and the underlying Agent Server have separate release cycles. Before deploying, check the [managed service requirements](https://docs.langchain.com/langsmith/python/managed-agents-overview) and the [CLI and SDK changelog](https://docs.langchain.com/langsmith/python/managed-agents-changelog).

---

## Deployment and MCP integration

LangSmith Agent Server provides durable execution, thread state, and streaming APIs. It can run on LangSmith Cloud, in your cloud, or on self-hosted infrastructure. Decide who owns the runtime, checkpoint storage, recovery, and identity checks. Consult the LangServe repository when maintaining an existing LangServe app, and the [Agent Server deployment guide](https://docs.langchain.com/langsmith/deploy-overview) and [Chapter 22](../chapter_22_deployment/README.md) when deploying a stateful agent.

For local development, register a Python graph export in `langgraph.json` and use `langgraph dev` to test threads, invocation, and streaming. Use `langgraph up` to check the PostgreSQL-backed environment before deployment. See [local development and testing](https://docs.langchain.com/langsmith/local-dev-testing).

LangChain’s `MCPAdapter` discovers remote tools with `list_tools()` for use with `create_agent`. The `langchain.mcp` interface is also in beta and requires `langchain[mcp]>=1.4.0`. Since `langchain` 1.6, clients created by the adapter default to a five-minute timeout per request. Tool-call timeouts and dropped connections reach the model as an error `ToolMessage`. Before retrying a write, check whether the first request took effect. See the [LangChain MCP guide](https://docs.langchain.com/oss/python/langchain/mcp), the [December 10 release notes](https://docs.langchain.com/oss/python/releases/changelog), and the [SDK example in 19.5](../chapter_19_protocol/05_practice_mcp_integration.md).

## Migrate an existing agent to v1

| Legacy pattern | v1 pattern |
|---|---|
| `AgentExecutor` + `create_openai_tools_agent` | `create_agent(model, tools, system_prompt=...)` |
| `langgraph.prebuilt.create_react_agent` | `langchain.agents.create_agent` |
| `input`, `chat_history`, `agent_scratchpad` | `messages` with an optional checkpointer and a `thread_id` per thread |
| Manually attached pre- or post-model hooks | Agent middleware |
| Legacy components such as `LLMChain` | LCEL for fixed pipelines, or `langchain-classic` for compatibility |

After migration, compare tool arguments, returned messages, and failure behavior. Start with [12.3](./03_langchain_agents.md) for a standard tool loop. Build a [LangGraph state graph](../chapter_langgraph/README.md) when you need direct control over state and execution order. See the [LangChain v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1).

## References

[5] LangChain Team. [Deep Agents Overview](https://docs.langchain.com/oss/python/deepagents/overview). Accessed 2026-12-27.

[6] LangChain Team. [LangSmith Managed Agents](https://docs.langchain.com/langsmith/python/managed-agents-overview). Accessed 2026-12-27.
