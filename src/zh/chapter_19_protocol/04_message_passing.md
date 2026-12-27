# 19.4 Agent 间的消息传递与状态共享

> **本节目标**：学习 Agent 间消息传递的实现方式，并通过 MCP 工具集成实战加深理解。

![Agent 间消息传递与状态共享架构](../svg/chapter_19_protocol_04_message_passing.svg)

---

## 用 MCP 传递消息，观察状态

使用与 19.5 相同的 Python SDK v2。把四种资源先放在内存里，便于只看消息和状态的变化。客户端调用 `list_tools()` 发现工具，SDK 根据签名生成参数模式。先调用 `write_file("draft.txt", "18:00")`，再在同一进程里读取，应该看到 `18:00`。换一个进程试试，草稿还在吗？重启会清空临时状态。

`read_file` 和 `write_file` 操作虚拟文件，`query_database` 按馆址查固定目录，`http_get` 读本地快照。实际接入前，服务器要校验资源权限，限制路径、查询参数、网络目的地和返回大小，为写操作设置审批和幂等键。拒绝访问要向客户端报告失败。

```python
{{#include ../../../examples/chapter19/workspace_server.py}}
```

迁移提示见 [SDK 指南](https://py.sdk.modelcontextprotocol.io/migration/)。v2 用 `MCPServer` 和 `@server.tool()` 注册函数。旧式低层装饰器不能原样照搬。JSON 中的 `inputSchema`、`isError` 对应 Python 属性 `input_schema`、`is_error`。脚本直接运行使用 stdio。下一节在进程内完成发现、调用和结果检查。
## 在 Claude Desktop 中使用 MCP

MCP Server 编写完成后，需要在客户端（Host）中注册才能使用。以 Claude Desktop 为例，只需在配置文件中指定 MCP Server 的启动命令和路径。Claude 会在启动时自动连接这些 Server，并在对话中展示可用的工具列表。

```json
{
  "mcpServers": {
    "my-tools": {
      "command": "python",
      "args": ["/path/to/workspace_server.py"],
      "env": {
        "PYTHONPATH": "/path/to/your/project"
      }
    }
  }
}
```

---

## 小结

Agent 通信协议的核心：

| 协议 | 定位 | 主要场景 |
|------|------|---------|
| MCP | LLM ↔ 工具/数据源 | 标准化工具调用 |
| A2A | Agent ↔ Agent | 跨框架 Agent 协作 |

两者互补：MCP 解决工具集成，A2A 解决 Agent 互操作。

---

*下一节：[19.5 实战：基于 MCP 的工具集成](./05_practice_mcp_integration.md)*
