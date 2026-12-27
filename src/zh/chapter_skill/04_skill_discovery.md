# 9.4 技能发现与注册

数据分析 Agent 可以把同一份销售表做成文字摘要，也可以把它画成柱状图。把这些能力和支持的文件格式登记到目录里，叫作**技能注册**。协调 Agent 根据任务要求查找合适的能力，叫作**技能发现**。

## 按输入和输出格式筛选技能 {#为什么需要技能发现}

![同一份表格的三个数值为 12、30 和 21。统计技能可以返回合计 63，绘图技能可以返回 PNG 柱状图。](../svg/chapter_skill_04_agents_skills.svg)

这次需要一张能插入幻灯片的 PNG 图表。两项技能都能读取 CSV，只有 `data-visualization` 能输出 PNG。

## 方式一：Agent Card——静态技能声明

### A2A 协议中的技能声明

在 [A2A v1.0.1](https://a2a-protocol.org/v1.0.1/specification/) 中，Agent 用 **Agent Card** 说明自己能做什么、接受哪些媒体类型、支持哪些接口。已知域名时，可从 `https://data-agent.example.com/.well-known/agent-card.json` 获取卡片。也可以从目录或本地配置读取。

在下面的卡片中，先看 `skills` 和输入输出类型，再从 `supportedInterfaces` 中按顺序选择客户端支持的第一个接口。

```json
{
  "name": "数据分析 Agent",
  "description": "将表格数据转换成统计摘要、图表或报告。",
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
      "name": "CSV 数据分析",
      "description": "清理 CSV 中的缺失值，返回各列的统计摘要。",
      "tags": ["csv", "statistics"]
    },
    {
      "id": "data-visualization",
      "name": "数据可视化",
      "description": "读取 CSV 数据并绘制 PNG 图表。",
      "outputModes": ["image/png"],
      "tags": ["csv", "chart"]
    },
    {
      "id": "report-generation",
      "name": "分析报告生成",
      "description": "将文字摘要整理成 Markdown 或 PDF 报告。",
      "inputModes": ["text/plain"],
      "outputModes": ["text/markdown", "application/pdf"],
      "tags": ["report", "summary"]
    }
  ]
}
```

`version` 是服务版本。`protocolVersion` 使用协议的主次版本号 `1.0`。技能可以用 `inputModes`、`outputModes` 分别覆盖整张卡片的默认值。图表技能继承了 `text/csv` 输入，输出改为 `image/png`。卡片还声明了 Bearer 认证方式，凭据由客户端另行获取。

### 在本地注册和筛选技能

将上面的 JSON 保存为当前目录的 `agent-card.json`。下面的脚本只读取本地文件，假设客户端只支持 `HTTP+JSON` 绑定和 A2A `1.0`。注册表用标签和媒体类型筛选候选项，这套筛选规则由应用决定。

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

试着把输出改为 `text/plain`，命中的技能会变成 `csv-analysis`。两个技能共用同一个接口，`skill.id` 用来标识技能。真正委托任务时，先核验接口来源和调用权限，再按 [19.2 的绑定示例](../chapter_19_protocol/02_a2a_protocol.md)向该接口发送消息。

### 如何写清楚技能描述

![把“分析数据”拆成输入、处理和输出，并标明对应的匹配字段](../svg/chapter_skill_04_good_bad_desc.svg)

比较两条描述。只写“分析数据”，协调 Agent 很难判断服务是否接受 CSV、能否生成图表。改成“读取 CSV，按列统计缺失值并返回纯文本摘要”，输入、处理方式和交付物都清楚了。再用 `tags` 补充 `csv`、`statistics` 等关键词，用媒体类型声明支持的格式。

---

## 方式二：语义检索——动态技能发现

Agent Card 是静态的，需要预先定义好技能。而**语义检索**可以实现更灵活的动态发现——根据任务描述，在技能库中搜索语义最匹配的技能。

### 基本原理

> **静态发现（关键词匹配）**：查询"分析一下客户流失率" → 匹配 tags 中包含"分析"→ 找到 3 个 Agent（问题：不够精确，可能返回无关的"文本分析"Agent）
>
> **动态发现（语义检索）**：查询"分析一下客户流失率" → 嵌入查询向量 → 与所有技能描述向量计算相似度 → 精确匹配到"客户行为分析"技能（相似度 0.92），而不是"文本情感分析"技能（相似度 0.45）

### 实现

```python
from sentence_transformers import SentenceTransformer
import numpy as np

class SemanticSkillDiscovery:
    """基于语义检索的技能发现"""
    
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.skills = []
        self.embeddings = []
    
    def register_skill(self, skill: dict):
        """注册技能并计算嵌入"""
        # 拼接技能的名称、描述和标签
        text = f"{skill['name']}: {skill['description']}. " \
               f"标签: {', '.join(skill.get('tags', []))}"
        embedding = self.model.encode(text)
        
        self.skills.append(skill)
        self.embeddings.append(embedding)
    
    def discover(self, task: str, top_k: int = 3) -> list:
        """根据任务描述发现最匹配的技能"""
        task_embedding = self.model.encode(task)
        
        # 计算余弦相似度
        similarities = []
        for i, emb in enumerate(self.embeddings):
            sim = np.dot(task_embedding, emb) / (
                np.linalg.norm(task_embedding) * np.linalg.norm(emb)
            )
            similarities.append((i, sim))
        
        # 排序并返回 top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, sim in similarities[:top_k]:
            results.append({
                "skill": self.skills[idx],
                "similarity": float(sim)
            })
        
        return results

# 使用示例
discovery = SemanticSkillDiscovery()

# 注册技能
discovery.register_skill({
    "name": "客户流失分析",
    "description": "分析客户行为数据，预测流失风险，给出留存策略",
    "agent_url": "https://crm-agent.example.com",
    "tags": ["客户", "流失", "预测", "留存"]
})

discovery.register_skill({
    "name": "文本情感分析",
    "description": "分析文本的情感倾向：正面、负面、中性",
    "agent_url": "https://nlp-agent.example.com",
    "tags": ["NLP", "情感", "文本"]
})

# 发现技能
results = discovery.discover("我想看看哪些客户可能要流失了")
# → [{"skill": {"name": "客户流失分析", ...}, "similarity": 0.92}]
```

---

## 方式三：MCP 与技能生态

[19.1 节](../chapter_19_protocol/01_mcp_protocol.md)介绍 MCP。主机通过 `tools/list` 发现工具，再决定把哪些工具提供给模型。

![协调者通过 A2A 委托绘图，数据分析 Agent 通过 MCP 查询并调用工具，最后把 PNG 交还协调者](../svg/chapter_skill_04_mcp_skill.svg)

### MCP 与 A2A 的协作

例如，协调 Agent 可以通过 A2A 委托数据分析 Agent 绘图。后者可用 MCP 调用本地绘图工具，最后将 PNG 作为任务产物返回。

---

## 技能版本管理

在生产环境中，技能需要版本管理——新版本的技能可能改变了行为，需要兼容性处理：

```python
class VersionedSkillRegistry:
    """支持版本管理的技能注册中心"""
    
    def __init__(self):
        self.skills = {}  # skill_name → {version → skill_definition}
    
    def register(self, name: str, version: str, definition: dict):
        """注册特定版本的技能"""
        if name not in self.skills:
            self.skills[name] = {}
        self.skills[name][version] = definition
    
    def get_skill(self, name: str, version: str = "latest") -> dict:
        """获取技能（支持版本指定）"""
        if name not in self.skills:
            raise ValueError(f"未找到技能: {name}")
        
        if version == "latest":
            versions = sorted(self.skills[name].keys())
            version = versions[-1]
        
        return self.skills[name][version]
    
    def list_versions(self, name: str) -> list:
        """列出技能的所有版本"""
        return sorted(self.skills[name].keys())

# 使用
registry = VersionedSkillRegistry()
registry.register("data_analysis", "1.0", {
    "description": "基础数据分析",
    "capabilities": ["descriptive_stats"]
})
registry.register("data_analysis", "2.0", {
    "description": "高级数据分析",
    "capabilities": ["descriptive_stats", "predictive_modeling", "anomaly_detection"]
})
```

---

## 技能编排：从发现到调用

把所有部分串起来——一个完整的技能编排流程：

```python
class SkillOrchestrator:
    """技能编排器：发现 → 选择 → 调用 → 组合"""
    
    def __init__(self, discovery: SemanticSkillDiscovery, llm):
        self.discovery = discovery
        self.llm = llm
    
    def execute(self, task: str) -> dict:
        """执行任务：自动发现和编排技能"""
        
        # 1. 任务分解
        subtasks = self._decompose_task(task)
        
        # 2. 为每个子任务发现技能
        skill_plan = []
        for subtask in subtasks:
            candidates = self.discovery.discover(subtask, top_k=3)
            best_skill = self._select_best(subtask, candidates)
            skill_plan.append({
                "subtask": subtask,
                "skill": best_skill
            })
        
        # 3. 按顺序执行
        results = []
        for step in skill_plan:
            result = self._invoke_skill(
                step["skill"], 
                step["subtask"],
                context=results  # 传递之前步骤的结果
            )
            results.append(result)
        
        # 4. 整合结果
        return self._combine_results(task, results)
    
    def _decompose_task(self, task: str) -> list:
        """用 LLM 分解任务"""
        prompt = f"将以下任务分解为 2-5 个子任务：\n{task}"
        return self.llm.generate(prompt)
    
    def _select_best(self, subtask: str, candidates: list) -> dict:
        """选择最合适的技能"""
        if not candidates:
            return None
        # 选择相似度最高的
        return candidates[0]["skill"]
```

## 小结

| 发现方式 | 机制 | 优点 | 缺点 |
|---------|------|------|------|
| **Agent Card** | 静态声明 | 标准化、可靠 | 需要预先定义 |
| **语义检索** | 向量相似度 | 灵活、智能 | 依赖嵌入质量 |
| **MCP 工具发现** | `tools/list` | 获取工具及参数定义 | 需要主机筛选和授权 |
| **混合方式** | 以上结合 | 最全面 | 复杂度高 |

> **自测**：如果图表服务换了接口地址，应该更新哪里？先刷新 Agent Card，再读取 `supportedInterfaces` 里的 URL。服务地址和技能 ID 可以独立变化。

---

*下一节：[9.5 实战：构建可复用的技能系统](./05_practice_skill_system.md)*
