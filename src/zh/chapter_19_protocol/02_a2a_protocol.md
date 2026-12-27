# 19.2 A2A（Agent-to-Agent）协议

A2A 让独立 Agent 发现彼此的能力、发送消息、跟踪委托任务并接收产物。A2A 的交互对象是远程 Agent。MCP 的交互对象是工具、数据源或提示服务。同一个系统可以用 A2A 委托同伴，用 MCP 接入工具。

![MCP 与 A2A 的职责](../svg/chapter_19_protocol_02_mcp_vs_a2a.svg)

## 发现接口

[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)列出了三种获取 Agent Card 的方式。已知域名时可读取 `/.well-known/agent-card.json`，也可以查询注册表，或由应用直接配置卡片的 URL 或内容。卡片描述技能、能力、可用接口和可选的安全要求。

从 `supportedInterfaces` 中按顺序选择第一个能使用的接口。每项把 `url`、`protocolBinding` 和 `protocolVersion` 绑定在一起。标准绑定的字段值是 `JSONRPC`、`GRPC` 和 `HTTP+JSON`。如果接口包含 `tenant`，后续请求须按所选绑定携带同一个租户值。

下面的 `version: "1.2.0"` 表示服务版本。规范的补丁号不参与协议协商，因此 `protocolVersion` 和 `A2A-Version` 使用 `1.0`。

```json
{
  "name": "Release Notes Assistant",
  "description": "Summarizes release notes.",
  "version": "1.2.0",
  "supportedInterfaces": [
    {
      "url": "https://research.example.com/a2a",
      "protocolBinding": "HTTP+JSON",
      "protocolVersion": "1.0"
    }
  ],
  "capabilities": {
    "streaming": true
  },
  "defaultInputModes": [
    "text/plain"
  ],
  "defaultOutputModes": [
    "text/plain"
  ],
  "skills": [
    {
      "id": "summarize",
      "name": "Summarize",
      "description": "Summarizes the supplied notes.",
      "tags": [
        "release-notes"
      ]
    }
  ]
}
```

## HTTP+JSON 示例

先从域名根路径读取卡片。域名和 ID 是示例值。实际连接时先核验接口和权限，按卡片声明的安全要求提供凭据。

```http
GET /.well-known/agent-card.json HTTP/1.1
Host: research.example.com
A2A-Version: 1.0
```

所选接口的基础路径为 `/a2a`。在这个路径后加上 `/message:send`，发送消息。HTTP+JSON 绑定推荐使用 `application/a2a+json`。如果选择的是 JSON-RPC 绑定，同一操作对应 `SendMessage` 方法，请求应发往该绑定的 URL。

```http
POST /a2a/message:send HTTP/1.1
Host: research.example.com
Content-Type: application/a2a+json
A2A-Version: 1.0

{
  "message": {
    "messageId": "note-001",
    "role": "ROLE_USER",
    "parts": [{"text": "Summarize these release notes: CSV export added. Import timeout fixed."}]
  },
  "configuration": {"returnImmediately": true}
}
```

`returnImmediately` 让服务端可以先返回任务状态。假设响应正文如下。

```json
{
  "task": {
    "id": "task-001",
    "contextId": "ctx-001",
    "status": {"state": "TASK_STATE_WORKING"}
  }
}
```

从 `task.id` 取出 `task-001` 查询进度。`messageId` 标识发送的消息，不能替代任务 ID。

```http
GET /a2a/tasks/task-001 HTTP/1.1
Host: research.example.com
A2A-Version: 1.0
```

## 消息、任务和产物

发送消息也可能直接得到 `message`，此时无需查询任务。若返回 `task`，先检查 `status.state`。任务进入终态就停止轮询，若有交付物，从 `artifacts` 读取。收到 `TASK_STATE_INPUT_REQUIRED` 时，用新的 `messageId` 发送补充信息，并把原来的 `task.id` 填入 `message.taskId`。若同时提供 `contextId`，它必须与原任务一致。

![简化的任务状态流程](../svg/chapter_19_protocol_02_a2a_state_machine.svg)

图中省略了部分状态，标签是简写。若卡片声明 `capabilities.streaming` 为 `true`，可用 `POST /a2a/message:stream` 发送消息并从 SSE 接收更新，也可用 `POST /a2a/tasks/{id}:subscribe` 订阅未结束的任务。请求取消用 `POST /a2a/tasks/{id}:cancel`。推送通知需要单独声明 `capabilities.pushNotifications`。

跨系统委托时，保存任务标识与终态，并按服务端的幂等约定处理重试。
