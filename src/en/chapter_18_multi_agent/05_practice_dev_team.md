# 18.5 Practice: Multi-Agent Software Development Team

Combining all the knowledge from this chapter, we'll build a complete multi-Agent software development system that simulates real development team collaboration.

## System Design

This project simulates a complete software development team with 6 roles: Product Manager, Architect, Developer, QA Engineer, DevOps Engineer, and Documentation Engineer. Each role is handled by an independent Agent node, and they pass work results through **shared state** (`DevState`).

### Follow one failed test

The developer supplies both `app.py` and `app_test.py`. The tester runs pytest in a fresh workspace and reads its exit code. Imagine that `add(2, 3)` returns −1. Keep the expected value at 5. When the second attempt restores addition, the tester can authorize delivery. If all three attempts fail, the team retains the files and test output for human review. Neither the Dockerfile nor the README is produced. A pass on the third attempt still qualifies.

An old Dockerfile could make a failed run look successful. By default, `develop` creates a fresh temporary directory. If you supply `workspace_dir`, use an empty directory or a new path.

![Six roles with a retry path from testing to development and a separate manual exit](../svg/chapter_18_multi_agent_05_dev_team_flow.svg)

### Running the team offline

```bash
cd examples/dev_team
python -m pip install -e .
python -m pytest -v
python dev_team.py
```

The tests cover the graph and its routing decisions. Look at `iteration`, `test_passed` and `current_phase` in the returned state. The local developer generates the same addition and multiplication module every time. `ScriptedDeveloper` in the tests injects a mistake for a specified number of attempts. The optional `LLMDeveloper` is an extension point. Keep independent acceptance tests and isolate untrusted generated code before execution. The subprocess below is only for reviewed local fixtures.

### Complete implementation

```python
{{#include ../../../examples/dev_team/dev_team.py}}
```

### When can roles run in parallel?

A factory such as `create_agent_node(role, task)` works for interchangeable text generation steps. Here each role has a different contract. Both delivery steps depend on passing tests. They run in sequence and write `current_phase` in turn. To fan out independent tasks, assign them separate state keys or define how concurrent updates will merge, then join the branches before reading their results.

## Summary

Key points for multi-Agent collaboration:

| Element | Key Practice |
|---------|-------------|
| Role design | Specialized, clear boundaries |
| Communication mechanism | Shared state (LangGraph) or message queue |
| Architecture choice | Supervisor (recommended) or decentralized |
| Parallel execution | Tasks without dependencies run simultaneously |
| Error handling | Send unresolved failures to human review |

---

*Next chapter: [Chapter 19: Agent Communication Protocols](../chapter_19_protocol/README.md)*