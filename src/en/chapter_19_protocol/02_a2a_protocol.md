# 19.2 A2A (Agent-to-Agent) Protocol

A2A lets independent agents discover each other's capabilities, send messages, track delegated work, and receive artifacts. A2A connects remote agents. MCP connects a host to tools, data sources, and prompts. A system can use A2A to delegate work and MCP to call tools.

![A coordinator uses A2A to request a summary. The summary agent reads release notes via MCP and returns the result.](../svg/chapter_19_protocol_02_mcp_vs_a2a.svg)

## Discover the interface

The [A2A v1.0.1 specification](https://a2a-protocol.org/v1.0.1/specification/) lists three ways to obtain an Agent Card. Read `/.well-known/agent-card.json` from a known domain, query a registry, or configure the card URL or contents directly. The card describes skills, capabilities, interfaces, and optional security requirements.

Select the first compatible entry in the ordered `supportedInterfaces` list. Each entry pairs a `url` with a `protocolBinding` and a `protocolVersion`. The standard binding identifiers are `JSONRPC`, `GRPC`, and `HTTP+JSON`. If the interface declares a `tenant`, carry that exact value in subsequent requests using the selected binding.

The top-level `version: "1.2.0"` identifies the service. Protocol negotiation uses only the major and minor versions, so both `protocolVersion` and `A2A-Version` use `1.0`.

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

## HTTP+JSON example

Read the card from the well-known path at the domain root. The hostname and IDs are illustrative. Verify the endpoint and your permissions, and supply credentials according to the card’s security requirements.

```http
GET /.well-known/agent-card.json HTTP/1.1
Host: research.example.com
A2A-Version: 1.0
```

The selected interface has a base path of `/a2a`. Append `/message:send` to send a message. HTTP+JSON recommends the media type `application/a2a+json`. For a JSON-RPC interface, the corresponding operation is the `SendMessage` method at that interface’s URL.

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

With `returnImmediately`, the server can return the task before it finishes. Suppose the response body looks like this.

```json
{
  "task": {
    "id": "task-001",
    "contextId": "ctx-001",
    "status": {"state": "TASK_STATE_WORKING"}
  }
}
```

Use `task.id` (`task-001`) to poll for progress. The `messageId` identifies the outgoing message and cannot serve as a task ID.

```http
GET /a2a/tasks/task-001 HTTP/1.1
Host: research.example.com
A2A-Version: 1.0
```

## Messages, tasks, and artifacts

A send operation may instead return `message` directly, in which case there is no task to poll. For a `task`, check `status.state`. Stop polling at a terminal state and read any deliverables from `artifacts`. On `TASK_STATE_INPUT_REQUIRED`, send the extra information with a new `messageId` and set `message.taskId` to the original `task.id`. If included, `contextId` must match that task.

![Simplified task state flow](../svg/chapter_19_protocol_02_a2a_state_machine.svg)

The diagram uses short labels and omits some states. If the card declares `capabilities.streaming` as `true`, use `POST /a2a/message:stream` to send a message and receive updates over SSE, or `POST /a2a/tasks/{id}:subscribe` to follow an existing non-terminal task. Use `POST /a2a/tasks/{id}:cancel` to request cancellation. Push notifications require a separate `capabilities.pushNotifications` declaration.

When delegating across systems, persist task IDs and terminal states and follow the server’s idempotency rules for retries.
