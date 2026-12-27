# 19.4 Inter-Agent Message Passing and State Sharing

> **Section Goal**: Learn how to implement message passing between Agents, and deepen understanding through a hands-on MCP tool integration exercise.

![Inter-Agent Message Passing and State Sharing Architecture](../svg/chapter_19_protocol_04_message_passing.svg)

---

## Pass messages and observe state with MCP

Use the Python SDK v2 from Section 19.5. Keep four resources in memory to isolate the effects of each message. A client discovers tools with `list_tools()`. The SDK derives the input schema from each signature. Call `write_file("draft.txt", "18:00")` and read it back in the same process. Will a new process still see the draft? Restarting clears temporary state.

The file tools operate on virtual notes, `query_database` reads a fixed catalog and `http_get` uses a saved page. Before connecting real resources, enforce permissions, restrict paths, query parameters, destinations and response sizes, and require approval and idempotency for writes. Report refused operations as errors.

```python
{{#include ../../../examples/chapter19/workspace_server.py}}
```

See the [SDK migration guide](https://py.sdk.modelcontextprotocol.io/migration/). In v2, register functions on `MCPServer` with `@server.tool()`. Older low-level decorators require migration. The JSON fields `inputSchema` and `isError` correspond to Python attributes `input_schema` and `is_error`. Running this script directly uses stdio. Section 19.5 demonstrates discovery, invocation and result checking in process.
## Using MCP in Claude Desktop

Once the MCP Server is written, it needs to be registered in the client (Host) before it can be used. Taking Claude Desktop as an example, you simply specify the MCP Server's startup command and path in the configuration file. Claude will automatically connect to these servers at startup and display the list of available tools in the conversation.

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

## Summary

The core of Agent communication protocols:

| Protocol | Role | Main Use Cases |
|----------|------|---------------|
| MCP | LLM ↔ tools/data sources | Standardized tool calls |
| A2A | Agent ↔ Agent | Cross-framework Agent collaboration |

The two are complementary: MCP solves tool integration; A2A solves Agent interoperability.

---

*Next section: [19.5 Practice: MCP-Based Tool Integration](./05_practice_mcp_integration.md)*
