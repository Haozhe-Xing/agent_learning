# 19.3 ANP（Agent Network Protocol）协议

> **本节目标**：理解 ANP 协议的设计理念，掌握去中心化智能体网络的核心机制，并与 MCP/A2A 进行对比分析。

---

## 为什么需要 ANP？

在前两节中，我们学习了 MCP 和 A2A 两种协议：
- **MCP** 解决了 Agent 与工具之间的"连接"问题
- **A2A** 解决了 Agent 与 Agent 之间的"协作"问题

但当我们面临**大规模智能体网络**的场景时，一个新的问题浮现了：

> **在一个有成千上万 Agent 的开放网络中，Agent 如何发现彼此、验证身份、安全地通信？**

这就是 **ANP（Agent Network Protocol）** 要解决的问题 [1]。

### 类比理解

| 协议 | 类比 | 核心问题 |
|------|------|---------|
| **MCP** | USB 接口标准 | Agent 如何接入工具？ |
| **A2A** | 即时通讯协议 | 两个 Agent 如何协作？ |
| **ANP** | 互联网 DNS + HTTPS | 大量 Agent 如何组网？ |

如果说 MCP 是"Agent 的 USB"，A2A 是"Agent 的微信"，那么 ANP 就是"**Agent 的互联网**"。

---

## 从域名找到 Agent

假设你知道一家气象服务商的域名，想找能提供未来七天预报的 Agent。用 [19.2 节](./02_a2a_protocol.md) 的 A2A，可以从已知地址读取一张 Agent Card，也可用注册表或直接配置。若服务商采用 [ANP-08 v1.2](https://agent-network-protocol.com/specs/1.2/agent-discovery)，可以先查这个域名公布了哪些 Agent，再分别读取描述文档。

### 1. 读取发现页

主动发现从 `GET /.well-known/agent-descriptions` 开始。域名下的公开 Agent 可以共用一个 JSON-LD 目录。下面是示例响应。

```json
{
  "@context": {
    "@vocab": "https://schema.org/",
    "ad": "https://agent-network-protocol.com/ad#"
  },
  "@type": "CollectionPage",
  "url": "https://weather.example.com/.well-known/agent-descriptions",
  "items": [
    {
      "@type": "ad:AgentDescription",
      "name": "Forecast",
      "@id": "https://weather.example.com/forecast/ad.json"
    },
    {
      "@type": "ad:AgentDescription",
      "name": "Observations",
      "@id": "https://weather.example.com/observations/ad.json"
    }
  ]
}
```

每个 `items[].@id` 指向一份 [Agent Description（ANP-07）](https://agent-network-protocol.com/specs/1.2/agent-description)。读取文档后才能确认预报天数、参数和实际调用接口。若发现页提供 `next`，可继续读取下一页。ANP 也支持被动发现，发布者可以把描述文档的 URL 提交给搜索服务收录。

### 2. 用应用策略筛选候选地址

将示例保存为 `discovery.json`。假设本地应用只批准了读取预报服务的描述文档。下面的代码按示例的字段格式筛选这一页，不发网络请求。允许列表属于应用策略。

```python
import json
from pathlib import Path


def approved_descriptions(page, approved_urls):
    if page["@type"] != "CollectionPage":
        raise ValueError("Expected an ANP discovery page")
    for item in page["items"]:
        if item["@type"] == "ad:AgentDescription" and item["@id"] in approved_urls:
            yield item["name"], item["@id"]


page = json.loads(Path("discovery.json").read_text(encoding="utf-8"))
approved = {"https://weather.example.com/forecast/ad.json"}
print(list(approved_descriptions(page, approved)))
# [('Forecast', 'https://weather.example.com/forecast/ad.json')]
```

### 3. 区分身份、能力和权限

[去中心化标识符（DID）](https://www.w3.org/TR/did-core/)标识通信参与方。例如，按 [did:wba 方法](https://agent-network-protocol.com/specs/1.2/did-method)，域名级标识符 `did:wba:weather.example.com` 对应 `https://weather.example.com/.well-known/did.json`。身份文档提供验证身份所需的信息。服务商能否提供七天预报，要看 Agent 描述。当前账号能否调用付费预报接口，要看服务端授权。

| 已知域名下的路径 | 读取到的内容 |
|---|---|
| `/.well-known/agent-descriptions` | ANP 发现页，列出描述文档地址 |
| `/.well-known/did.json` | 此例中域名级 `did:wba` 的身份文档 |
| `/.well-known/agent-card.json` | 若同时提供 A2A 发现服务，可读取 Agent Card |

## ANP 的三层协议栈

[ANP 架构](https://agent-network-protocol.com/)从下往上复用互联网基础设施、提供身份与通信机制、支持描述与发现等应用协议。实际接入时，可通过 HTTPS 获取目录，核验服务身份，再由应用选择可用服务。

![ANP 三层协议栈](../svg/chapter_19_protocol_03_anp_arch.svg)

---

## MCP vs A2A vs ANP 三协议对比

![三协议对比](../svg/chapter_19_protocol_03_three_protocols.svg)

| 维度 | MCP | A2A | ANP |
|------|-----|-----|-----|
| **核心目标** | Agent ↔ 工具连接 | Agent ↔ Agent 协作 | 大规模 Agent 组网 |
| **发现** | 连接已配置的服务器，用 `server/discover` 查能力、`tools/list` 查工具 | 通过约定路径、注册表或直接配置获取 Agent Card | 读取域名下的描述目录，或使用搜索服务 |
| **通信** | JSON-RPC，标准传输有 stdio 和 Streamable HTTP | 按卡片选择绑定，如 JSON-RPC、gRPC、HTTP+JSON | 按描述文档中公布的接口交互 |
| **身份和权限** | 按部署方式授权，服务端检查资源权限 | 卡片声明安全要求，服务端验证凭据和权限 | 支持 DID 身份验证，服务端另行授权 |
| **适用场景** | 工具/数据源接入 | 多 Agent 工作流 | 开放 Agent 生态 |

### 三协议的互补关系

若各方支持相应接口，应用可以将 ANP 发现的服务与其 A2A 接口对应起来，再由远程 Agent 通过 MCP 调用工具。

1. **ANP** 负责在开放网络中发现合适的 Agent
2. **A2A** 负责协调多个 Agent 的任务协作
3. **MCP** 负责每个 Agent 调用自己的工具

---

## ANP 的应用场景

### 场景 1：跨组织 Agent 协作

> 公司 A 的客服 Agent ↕ （ANP 发现 + 身份验证） ↕ 公司 B 的物流 Agent ↕ （A2A 任务协作） ↕ 公司 C 的支付 Agent
>
> 场景：用户向公司 A 的客服咨询退货。客服 Agent 通过 ANP 发现公司 B 的物流 Agent 查询物流状态，再通过公司 C 的支付 Agent 处理退款。支付服务按退款权限和审批规则执行。

### 场景 2：去中心化 Agent 市场

> 开发者发布 Agent → 注册 DID + 能力描述 → 用户描述需求 → 市场按自己的规则筛选服务 → 双方确认价格、SLA 和数据权限 → 执行任务 → 按约定结算

### 场景 3：物联网 Agent 网络

> 智能家居 Agent 集群：温控 Agent / 照明 Agent / 安防 Agent / 能源 Agent，通过 ANP 组成自治网络，无需中央控制器：
>
> 安防 Agent 检测到异常 → 通知照明 Agent 开灯 → 通知能源 Agent 进入警戒模式

---

## 当前进展与挑战

### 进展

- ANP-07 和 ANP-08 已发布 v1.2，分别定义描述文档和发现机制。
- 与 W3C DID 标准对齐
- 多个开源实现正在开发中

### 主要挑战

| 挑战 | 说明 |
|------|------|
| **性能** | DID 解析和加密通信增加延迟 |
| **信任机制** | 如何在去中心化网络中建立可靠的信任评估 |
| **标准化** | 尚未形成广泛共识的行业标准 |
| **生态建设** | 需要足够多的 Agent 加入网络才能产生网络效应 |
| **隐私保护** | 在能力发现和通信过程中如何保护隐私 |

> **🏭 生产实践**
>
> 先用测试域名验证发现页、描述文档和实际接口三者是否匹配。再检验过期地址、跨域链接和无权限请求的处理方式。部署时，应用还需决定如何筛选服务、核验身份和审批操作。

---

*下一节：[19.4 Agent 间的消息传递与状态共享](./04_message_passing.md)*

---

## 参考文献

[1] ANP Community. [Agent Network Protocol](https://agent-network-protocol.com/).

[2] W3C. [Decentralized Identifiers (DIDs) v1.0](https://www.w3.org/TR/did-core/).

[3] [Model Context Protocol 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28).

[4] [A2A v1.0.1](https://a2a-protocol.org/v1.0.1/specification/).
