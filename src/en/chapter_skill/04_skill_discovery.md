# 9.4 Skill Discovery and Registration

A data agent can summarize a sales table in plain text or plot the same numbers as a bar chart. Listing these capabilities and their supported formats in a directory is **skill registration**. Finding a capability that fits a task is **skill discovery**.

## Filtering by input and output format {#why-is-skill-discovery-needed}

![The CSV contains 12, 30 and 21. One skill returns a text summary with a total of 63. The other returns a PNG bar chart.](../svg/chapter_skill_04_agents_skills.svg)

Suppose you need a PNG chart for a slide. Both skills can read a CSV, but only `data-visualization` can produce a PNG.

## Method 1: Agent Card — Static Skill Declaration

### Skill Declaration in the A2A Protocol

In [A2A v1.0.1](https://a2a-protocol.org/v1.0.1/specification/), an **Agent Card** describes an agent’s skills, media types, and interfaces. If you know the domain, you can fetch the card at `https://data-agent.example.com/.well-known/agent-card.json`. A directory or local configuration can also supply it.

On the card below, check the skills and their input and output types. Then select the first compatible entry in the ordered `supportedInterfaces` list.

```json
{
  "name": "Data Analysis Agent",
  "description": "Turns tabular data into summaries, charts, or reports.",
  "version": "2.0",
  "supportedInterfaces": [
    {
      "url": "https://data-agent.example.com/a2a",
      "protocolBinding": "HTTP+JSON",
      "protocolVersion": "1.0"
    }
  ],
  "capabilities": {},
  "securitySchemes": {
    "accessToken": {"httpAuthSecurityScheme": {"scheme": "Bearer"}}
  },
  "securityRequirements": [{"schemes": {"accessToken": {}}}],
  "defaultInputModes": ["text/csv"],
  "defaultOutputModes": ["text/plain"],
  "skills": [
    {
      "id": "csv-analysis",
      "name": "CSV analysis",
      "description": "Cleans missing values in CSV data and summarizes each column.",
      "tags": ["csv", "statistics"]
    },
    {
      "id": "data-visualization",
      "name": "Data visualization",
      "description": "Plots CSV data as a PNG chart.",
      "outputModes": ["image/png"],
      "tags": ["csv", "chart"]
    },
    {
      "id": "report-generation",
      "name": "Report generation",
      "description": "Turns a text summary into a Markdown or PDF report.",
      "inputModes": ["text/plain"],
      "outputModes": ["text/markdown", "application/pdf"],
      "tags": ["report", "summary"]
    }
  ]
}
```

The agent’s own `version` is separate from the A2A major and minor version in `protocolVersion`. A skill can override either default using `inputModes` or `outputModes`. The chart skill inherits `text/csv` input and overrides the output to `image/png`. The card declares Bearer authentication. The client obtains credentials separately.

### Register and filter skills locally

Save the JSON as `agent-card.json` in the current directory. This offline example assumes a client that supports only the `HTTP+JSON` binding for A2A `1.0`. The application chooses to filter its registry by tag and media type.

```python
import json
from pathlib import Path


def discover(registry, tag, input_type, output_type):
    for card in registry:
        interface = next((
            item for item in card["supportedInterfaces"]
            if item["protocolBinding"] == "HTTP+JSON"
            and item["protocolVersion"] == "1.0"
        ), None)
        if interface is None:
            continue
        for skill in card["skills"]:
            inputs = skill.get("inputModes", card["defaultInputModes"])
            outputs = skill.get("outputModes", card["defaultOutputModes"])
            if tag in skill["tags"] and input_type in inputs and output_type in outputs:
                yield skill["id"], interface


registry = [json.loads(Path("agent-card.json").read_text(encoding="utf-8"))]
for skill_id, interface in discover(registry, "csv", "text/csv", "image/png"):
    print(skill_id, interface["url"])
# data-visualization https://data-agent.example.com/a2a
```

Change the output type to `text/plain` to select `csv-analysis`. Both skills use the same interface. The skill ID identifies the capability. To delegate work, verify the endpoint and authorization, then send a message using the [binding shown in 19.2](../chapter_19_protocol/02_a2a_protocol.md).

### Write a useful skill description

![Input, operation and output with the matching fields on an Agent Card](../svg/chapter_skill_04_good_bad_desc.svg)

“Analyze data” leaves the coordinator guessing whether the service accepts CSV or creates charts. “Read a CSV, count missing values in each column, and return a plain-text summary” identifies the input, operation, and deliverable. Add keywords such as `csv` and `statistics` to `tags` and declare the supported formats using media types.

---

## Method 2: Semantic Retrieval — Dynamic Skill Discovery

Agent Cards are static and require skills to be predefined. **Semantic retrieval** enables more flexible dynamic discovery — searching the skill library for semantically matching skills based on task descriptions.

### Basic Principle

```
Static discovery (keyword matching):
  Query: "Analyze customer churn rate"
  Match: tags containing "analysis" → finds 3 Agents
  Problem: not precise enough, may return irrelevant "text analysis" Agents

Dynamic discovery (semantic retrieval):
  Query: "Analyze customer churn rate"
  Embed query vector → calculate similarity with all skill description vectors
  → Precisely matches "customer behavior analysis" skill (similarity 0.92)
  → Rather than "text sentiment analysis" skill (similarity 0.45)
```

### Implementation

```python
from sentence_transformers import SentenceTransformer
import numpy as np

class SemanticSkillDiscovery:
    """Skill discovery based on semantic retrieval"""
    
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.skills = []
        self.embeddings = []
    
    def register_skill(self, skill: dict):
        """Register skill and compute embedding"""
        # Concatenate skill name, description, and tags
        text = f"{skill['name']}: {skill['description']}. " \
               f"Tags: {', '.join(skill.get('tags', []))}"
        embedding = self.model.encode(text)
        
        self.skills.append(skill)
        self.embeddings.append(embedding)
    
    def discover(self, task: str, top_k: int = 3) -> list:
        """Discover best-matching skills based on task description"""
        task_embedding = self.model.encode(task)
        
        # Calculate cosine similarity
        similarities = []
        for i, emb in enumerate(self.embeddings):
            sim = np.dot(task_embedding, emb) / (
                np.linalg.norm(task_embedding) * np.linalg.norm(emb)
            )
            similarities.append((i, sim))
        
        # Sort and return top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, sim in similarities[:top_k]:
            results.append({
                "skill": self.skills[idx],
                "similarity": float(sim)
            })
        
        return results

# Usage example
discovery = SemanticSkillDiscovery()

# Register skills
discovery.register_skill({
    "name": "Customer Churn Analysis",
    "description": "Analyze customer behavior data, predict churn risk, provide retention strategies",
    "agent_url": "https://crm-agent.example.com",
    "tags": ["customer", "churn", "prediction", "retention"]
})

discovery.register_skill({
    "name": "Text Sentiment Analysis",
    "description": "Analyze the sentiment tendency of text: positive, negative, neutral",
    "agent_url": "https://nlp-agent.example.com",
    "tags": ["NLP", "sentiment", "text"]
})

# Discover skills
results = discovery.discover("I want to see which customers might be about to churn")
# → [{"skill": {"name": "Customer Churn Analysis", ...}, "similarity": 0.92}]
```

---

## Method 3: MCP and the Skill Ecosystem

[Section 19.1](../chapter_19_protocol/01_mcp_protocol.md) covers MCP. The host discovers tools with `tools/list` and selects which ones to expose to the model.

![A coordinator delegates via A2A. The data agent lists and calls tools via MCP and returns a PNG.](../svg/chapter_skill_04_mcp_skill.svg)

### MCP and A2A Collaboration

For example, a coordinator can use A2A to ask the data analysis agent for a chart. That agent can call a local plotting tool via MCP and return the PNG as a task artifact.

---

## Skill Version Management

In production environments, skills need version management — new versions of skills may change behavior and require compatibility handling:

```python
class VersionedSkillRegistry:
    """Skill registry with version management support"""
    
    def __init__(self):
        self.skills = {}  # skill_name → {version → skill_definition}
    
    def register(self, name: str, version: str, definition: dict):
        """Register a specific version of a skill"""
        if name not in self.skills:
            self.skills[name] = {}
        self.skills[name][version] = definition
    
    def get_skill(self, name: str, version: str = "latest") -> dict:
        """Get skill (supports version specification)"""
        if name not in self.skills:
            raise ValueError(f"Skill not found: {name}")
        
        if version == "latest":
            versions = sorted(self.skills[name].keys())
            version = versions[-1]
        
        return self.skills[name][version]
    
    def list_versions(self, name: str) -> list:
        """List all versions of a skill"""
        return sorted(self.skills[name].keys())

# Usage
registry = VersionedSkillRegistry()
registry.register("data_analysis", "1.0", {
    "description": "Basic data analysis",
    "capabilities": ["descriptive_stats"]
})
registry.register("data_analysis", "2.0", {
    "description": "Advanced data analysis",
    "capabilities": ["descriptive_stats", "predictive_modeling", "anomaly_detection"]
})
```

---

## Skill Orchestration: From Discovery to Invocation

Putting it all together — a complete skill orchestration workflow:

```python
class SkillOrchestrator:
    """Skill orchestrator: discover → select → invoke → combine"""
    
    def __init__(self, discovery: SemanticSkillDiscovery, llm):
        self.discovery = discovery
        self.llm = llm
    
    def execute(self, task: str) -> dict:
        """Execute task: automatically discover and orchestrate skills"""
        
        # 1. Task decomposition
        subtasks = self._decompose_task(task)
        
        # 2. Discover skills for each subtask
        skill_plan = []
        for subtask in subtasks:
            candidates = self.discovery.discover(subtask, top_k=3)
            best_skill = self._select_best(subtask, candidates)
            skill_plan.append({
                "subtask": subtask,
                "skill": best_skill
            })
        
        # 3. Execute in sequence
        results = []
        for step in skill_plan:
            result = self._invoke_skill(
                step["skill"], 
                step["subtask"],
                context=results  # Pass results from previous steps
            )
            results.append(result)
        
        # 4. Integrate results
        return self._combine_results(task, results)
    
    def _decompose_task(self, task: str) -> list:
        """Use LLM to decompose task"""
        prompt = f"Decompose the following task into 2-5 subtasks:\n{task}"
        return self.llm.generate(prompt)
    
    def _select_best(self, subtask: str, candidates: list) -> dict:
        """Select the most suitable skill"""
        if not candidates:
            return None
        # Select the one with highest similarity
        return candidates[0]["skill"]
```

## Summary

| Discovery Method | Mechanism | Pros | Cons |
|-----------------|-----------|------|------|
| **Agent Card** | Static declaration | Standardized, reliable | Requires predefinition |
| **Semantic retrieval** | Vector similarity | Flexible, intelligent | Depends on embedding quality |
| **MCP tool discovery** | `tools/list` | Retrieves tool definitions and parameters | Requires host filtering and authorization |
| **Hybrid approach** | Combination of above | Most comprehensive | Higher complexity |

> **Quick check** — What changes if the chart service moves? Refresh the Agent Card and read the URL from `supportedInterfaces`. The endpoint and the skill ID can change independently.

---

*Next section: [9.5 Practice: Building a Reusable Skill System](./05_practice_skill_system.md)*