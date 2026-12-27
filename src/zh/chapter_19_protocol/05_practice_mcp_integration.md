# 19.5 实战：发现并调用 MCP 工具

![MCP 工具集成架构](../svg/chapter_19_protocol_05_mcp_integration.svg)

## 在进程内运行示例

用 Python 3.11 或更高版本和官方 MCP Python SDK v2 在进程内连接一个服务器。示例通过 `server/discover` 探测协议版本，列出工具，再调用 `add`。进程内传输便于在 CI 里验证完整调用，无需启动网络服务或配置模型密钥。

[标准传输](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)包括 stdio 和 Streamable HTTP。后者可用 SSE 返回流式结果。WebSocket 需要另做适配。

```bash
python -m pip install "mcp>=2,<3"
python examples/chapter19/mcp_demo.py
```

```python
{{#include ../../../examples/chapter19/mcp_demo.py}}
```

预期先输出 `2026-07-28: add`，再输出 `20`。SDK 自动处理发现和请求元数据。连接到独立工具进程或远程服务时，可以按 SDK 文档更换客户端的[传输配置](https://py.sdk.modelcontextprotocol.io/client/transports/)。进入客户端上下文后再加载和调用工具。如果工具包装器持有客户端引用，它的使用期必须在客户端上下文内。

## 读懂同一次调用的 HTTP 请求

假设把同一个 `add` 工具部署在 `https://tools.example.com/mcp`。下面给出 MCP `2026-07-28` 的 [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) 请求示意，省略 HTTP 客户端自动生成的长度字段。示例域名仅作说明，前面的进程内程序不会向它发请求。

```http
POST /mcp HTTP/1.1
Host: tools.example.com
Content-Type: application/json
Accept: application/json, text/event-stream
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: add

{
  "jsonrpc": "2.0",
  "id": 7,
  "method": "tools/call",
  "params": {
    "name": "add",
    "arguments": {"a": 12, "b": 8},
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientInfo": {"name": "math-demo", "version": "1.0"},
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

每次请求单独发一个 POST。`Accept` 必须同时声明 JSON 和 SSE，服务器可以直接返回 JSON，也可以用本次请求的 SSE 流返回结果。如果还想接收[进度通知](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/progress)，可在 `params._meta` 中加上 `"progressToken": "add-7"`。服务器可选择是否发送进度。用 `id: 7` 找到最终响应。本例成功时，`result.resultType` 是 `complete`，`result.content` 中的文本是 `20`。

请求头复制正文里的部分字段，便于网关路由。核对 `MCP-Protocol-Version` 与 `params._meta` 中的协议版本、`Mcp-Method` 与 `method`、`Mcp-Name` 与 `params.name`。改成 `tools/list` 时，保留三项元数据，更新方法名，去掉工具名、参数和 `Mcp-Name`。

### 同样是 HTTP 400，先看 JSON-RPC 错误码

| 现象 | 原因 | 处理 |
|---|---|---|
| `-32020`（`HeaderMismatch`） | 例如只把请求头改成 `Mcp-Name: sum`，正文仍是 `add` | 从正文重新生成请求头，并检查代理有没有改写或删除必需的头部 |
| `-32022`（`UnsupportedProtocolVersionError`） | 头部和正文的版本相同，但服务器不支持该版本 | 查看 `error.data.supported`，按双方共同支持的版本构造新请求。没有共同版本时报告不兼容 |

这两个错误都能帮助识别新版服务器。仅凭 HTTP 400 就退回旧版 `initialize` 会掩盖真正的问题。若收到的是 `result.isError: true`，说明工具报告了执行错误，应检查参数和工具返回的诊断信息。参见[版本兼容规则](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)和[工具结果](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)。

## 接入 Agent

在 Agent 中接入工具时，由主机决定模型可见的工具集合，由工具代码验证参数和权限。含写入的工具还需要服务端授权、必要的审批和幂等处理。远程工具的返回值可能含第三方内容，交给模型时按普通数据处理。

在已安装 `reference-agent` 包的环境中，`python -m reference_agent.mcp_server` 是 **MCP 2024-11-05 的最小兼容示例**，用来查看原始 stdio 消息。新版和握手版 SDK 用法见[版本说明](https://py.sdk.modelcontextprotocol.io/protocol-versions/)。
