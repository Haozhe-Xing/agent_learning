# 19.3 ANP (Agent Network Protocol)

> **Section Goal**: Understand the design philosophy of the ANP protocol, master the core mechanisms of decentralized Agent networks, and compare it with MCP/A2A.

---

## Why Do We Need ANP?

In the previous two sections, we learned about two protocols — MCP and A2A:
- **MCP** solves the "connection" problem between Agents and tools
- **A2A** solves the "collaboration" problem between Agents

But when we face the scenario of **large-scale Agent networks**, a new problem emerges:

> **In an open network with thousands of Agents, how do Agents discover each other, verify identities, and communicate securely?**

This is the problem that **ANP (Agent Network Protocol)** is designed to solve [1].

### Understanding Through Analogy

| Protocol | Analogy | Core Problem |
|----------|---------|-------------|
| **MCP** | USB interface standard | How does an Agent connect to tools? |
| **A2A** | Instant messaging protocol | How do two Agents collaborate? |
| **ANP** | Internet DNS + HTTPS | How do large numbers of Agents form a network? |

If MCP is "the USB of Agents" and A2A is "the messaging app of Agents," then ANP is "**the internet of Agents**."

---

## Find agents under a known domain

Suppose you know a weather provider’s domain and need a seven-day forecast. With [A2A in Section 19.2](./02_a2a_protocol.md), you can obtain an Agent Card from a known URL, a registry, or direct configuration. With [ANP-08 v1.2](https://agent-network-protocol.com/specs/1.2/agent-discovery), you can first list the public agents under the domain and then read their individual descriptions.

### 1. Read the discovery page

Active discovery starts with `GET /.well-known/agent-descriptions`. A domain can list multiple public agents in a JSON-LD collection. Here is an example response.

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

Each `items[].@id` links to an [Agent Description (ANP-07)](https://agent-network-protocol.com/specs/1.2/agent-description). Read that document to check the forecast horizon, parameters, and actual invocation endpoint. Follow `next` for more pages if present. ANP also supports passive discovery, where a publisher submits a description URL to a search service for indexing.

### 2. Apply a local policy to candidate URLs

Save the example as `discovery.json`. Suppose the application has approved only the forecast description for retrieval. This offline filter reads one page in the format shown above. The application supplies the allowlist.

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

### 3. Check identity, capability, and permission separately

A [decentralized identifier (DID)](https://www.w3.org/TR/did-core/) identifies a participant. Under the [did:wba method](https://agent-network-protocol.com/specs/1.2/did-method), the domain-level identifier `did:wba:weather.example.com` resolves to `https://weather.example.com/.well-known/did.json`. The DID document supplies information for verifying identity. The Agent Description tells you whether the service offers a seven-day forecast. Server authorization determines whether your account may use the paid endpoint.

| Path under the known domain | Document |
|---|---|
| `/.well-known/agent-descriptions` | ANP discovery page listing description URLs |
| `/.well-known/did.json` | DID document for this domain-level `did:wba` |
| `/.well-known/agent-card.json` | Agent Card if the domain also offers A2A discovery |

## ANP’s three layers

The [ANP architecture](https://agent-network-protocol.com/) builds on existing internet infrastructure, adds identity and communication mechanisms, and supports application protocols such as description and discovery. In a deployment, use HTTPS to retrieve the directory, verify the service identity, and apply local rules to select a service.

![ANP protocol layers](../svg/chapter_19_protocol_03_anp_arch.svg)

---

## MCP vs. A2A vs. ANP: Three-Protocol Comparison

![Three-Protocol Comparison](../svg/chapter_19_protocol_03_three_protocols.svg)

| Dimension | MCP | A2A | ANP |
|-----------|-----|-----|-----|
| **Core goal** | Agent ↔ tool connection | Agent ↔ Agent collaboration | Large-scale Agent networking |
| **Discovery** | Connect to a configured server. Use `server/discover` for capabilities and `tools/list` for tools | Obtain an Agent Card via a well-known path, registry, or direct configuration | Read a domain’s directory or use a search service |
| **Communication** | JSON-RPC over standard transports such as stdio and Streamable HTTP | Use a binding advertised by the card, such as JSON-RPC, gRPC, or HTTP+JSON | Use an interface published in the Agent Description |
| **Identity and access** | Deployment-specific authorization and server-side access checks | The card declares security requirements. The server checks credentials and permissions | DID-based authentication with separate service authorization |
| **Use cases** | Tool/data source integration | Multi-Agent workflows | Open Agent ecosystems |

### The Complementary Relationship of the Three Protocols

When participants support the relevant interfaces, an application can map an ANP discovery result to an A2A endpoint. The remote agent can then call tools over MCP.

1. **ANP** is responsible for discovering suitable Agents in the open network
2. **A2A** is responsible for coordinating task collaboration among multiple Agents
3. **MCP** is responsible for each Agent calling its own tools

---

## ANP Use Cases

### Scenario 1: Cross-Organization Agent Collaboration

```
Company A's customer service Agent
    ↕ (ANP discovery + authentication)
Company B's logistics Agent
    ↕ (A2A task collaboration)
Company C's payment Agent

Scenario: A user asks Company A's customer service about a return.
The customer service Agent uses ANP to discover Company B's logistics
Agent to check shipping status, then processes the refund through
Company C's payment Agent. The payment service enforces its refund permissions and approval rules.
```

### Scenario 2: Decentralized Agent Marketplace

```
Developer publishes Agent → registers DID + capability description
                                ↓
User describes need → Marketplace applies its selection rules
                                ↓
            Agree on price, SLA, and data permissions
                                ↓
              Execute task → settle under agreed terms
```

### Scenario 3: IoT Agent Network

```
Smart home Agent cluster:
  - HVAC Agent (DID: did:wba:hvac.example.com)
  - Lighting Agent (DID: did:wba:light.example.com)
  - Security Agent (DID: did:wba:security.example.com)
  - Energy Agent (DID: did:wba:energy.example.com)

Forms an autonomous network via ANP, no central controller needed:
  Security Agent detects anomaly → notifies Lighting Agent to turn on lights
                                 → notifies Energy Agent to enter alert mode
```

---

## Current Progress and Challenges

### Progress

- ANP-07 and ANP-08 v1.2 define descriptions and discovery, respectively.
- Aligned with the W3C DID standard
- Multiple open-source implementations are under development

### Main Challenges

| Challenge | Description |
|-----------|-------------|
| **Performance** | DID resolution and encrypted communication add latency |
| **Trust mechanism** | How to establish reliable trust evaluation in a decentralized network |
| **Standardization** | No widely accepted industry standard has yet emerged |
| **Ecosystem building** | Enough Agents need to join the network to create network effects |
| **Privacy protection** | How to protect privacy during capability discovery and communication |

> **🏭 Production Practice**
>
> Start with a test domain. Check that the discovery page links to the expected descriptions and that the advertised endpoints work. Test stale addresses, cross-domain links, and denied requests. The application also needs policies for selecting services, verifying identity, and approving operations.

---

*Next section: [19.4 Inter-Agent Message Passing and State Sharing](./04_message_passing.md)*

---

## References

[1] ANP Community. [Agent Network Protocol](https://agent-network-protocol.com/).

[2] W3C. [Decentralized Identifiers (DIDs) v1.0](https://www.w3.org/TR/did-core/).

[3] [Model Context Protocol 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28).

[4] [A2A v1.0.1](https://a2a-protocol.org/v1.0.1/specification/).
