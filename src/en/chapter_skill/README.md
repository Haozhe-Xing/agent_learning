# Chapter 9: Agent Skill System

## Chapter Overview

This chapter uses sales analysis to show how to write a reusable skill, select it by the requested output and combine it with other skills to produce a report.

## From a tool call to a skill {#why-a-dedicated-chapter}

`read_csv` reads a table. Producing a monthly report also takes a check for missing values, monthly sales totals and a chart that shows the trend.

![Reading the file is one tool call in a workflow that validates the data, plots totals and writes a report.](../svg/chapter_skill_readme_tool_vs_skill.svg)

## Chapter Goals

After completing this chapter, you will be able to:

- ✅ Understand the core differences and hierarchical relationship between Skills and Tools
- ✅ Master three skill encapsulation methods: Prompt-based, Code-based, Workflow-based
- ✅ Understand how Agents autonomously learn new skills from experience (Voyager paradigm)
- ✅ Master skill discovery and registration mechanisms (A2A Agent Card, MCP, etc.)
- ✅ Build a reusable skill system in practice

## Chapter Structure

| Section | Content | Difficulty |
|---------|---------|------------|
| 9.1 Skill System Overview | Skill vs Tool, three-layer skill architecture | ⭐⭐ |
| 9.2 Skill Definition and Encapsulation | Three encapsulation methods with practice | ⭐⭐⭐ |
| 9.3 Skill Learning and Acquisition | Voyager, CRAFT, autonomous skill evolution | ⭐⭐⭐ |
| 9.4 Skill Discovery and Registration | A2A Skill declaration, dynamic discovery | ⭐⭐⭐ |
| 9.5 Practice: Building a Reusable Skill System | Complete project implementation | ⭐⭐⭐⭐ |
| 9.6 Paper Readings: Frontier Research in Skill Systems | Voyager, CRAFT and other paper readings | ⭐⭐⭐ |
| 9.7 Tool, Skill, and Sub-Agent: Three-Layer Capability Abstraction | Three-layer capability model and collaboration patterns | ⭐⭐⭐ |
| 9.8 The Skills Bible: Superpowers Engineering Practice Guide | obra/superpowers complete workflow | ⭐⭐⭐⭐ |

## ⏱️ Estimated Study Time

Approximately **90–120 minutes** (including hands-on exercises)

## 💡 Prerequisites

- Completed Chapter 3 (Tool Calling / Function Calling)
- Familiar with JSON Schema and Python decorators
- Basic understanding of Agent workflows

## 🔗 Learning Path

> **Prerequisites**: [Chapter 3 Tool Calling](../chapter_tools/README.md)
>
> **Recommended Next**:
> - 👉 [Chapter 18 Multi-Agent Collaboration](../chapter_18_multi_agent/README.md) — sharing and discovering skills in multi-Agent systems
> - 👉 [Chapter 19 Communication Protocols](../chapter_19_protocol/README.md) — skill declaration mechanisms in MCP/A2A

---

*Next section: [9.1 Skill System Overview](./01_skill_overview.md)*
