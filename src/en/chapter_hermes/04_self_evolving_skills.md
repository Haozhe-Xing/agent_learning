# 15.4 Core: Self-Evolving Skills Loop

In [Hermes](https://hermesagent.com/docs/user-guide/features/skills), `skills.write_approval` defaults to `false`. When enabled, writes through `skill_manage` are staged for approval. Direct filesystem writes fall outside this gate. The loader, `status: draft` field, commands and review thresholds below illustrate an optional policy for our own implementation.

Suppose you teach an assistant to sort your inbox into work, personal mail and bills. A week later, it files a promotion under work. How could it propose a better rule while keeping tomorrow’s mail safe until you review the change?

---

## The Problem

Traditional Agent skills are **hand-written** (OpenClaw / Claude Code's `SKILL.md`). Two ceilings: incomplete coverage (humans can't pre-write everything) and no adaptation (skills don't follow a user's workflow change).

Hermes' answer is **Self-Evolving Skills** — after a task, the Agent **itself** distills the trajectory into a skill, then improves it in use.

![Self-evolving loop](../svg/chapter_hermes_04_self_evolving_loop.svg)

---

## The 5-Stage Loop

```
task done → ① evaluate → ② extract → ③ save draft → ④ iterate in use → ⑤ prune/reinforce
```

### ① Evaluate (should I extract?)

| Signal | Threshold | Meaning |
|--------|-----------|---------|
| Task steps | ≥ 5 | complex enough to persist |
| Repetition | same task ≥ 2 times | repetitive = automate |
| Explicit feedback | "remember this flow" | strong signal |
| Success | task succeeded | don't distill failures |

### ② Extract (SKILL.md)

Feed the trajectory to an LLM to produce structured `SKILL.md` (frontmatter + trigger + flow + constraints).

### ③ Save as Draft

```text
practice_skills/summarize-inbox/
├── SKILL.md      # frontmatter status: draft
└── meta.json     # source trajectory, created time, confidence
```

In our exercise the loader checks for approval before activating the draft.

### ④ Iterate in Use (offline self-improve)

The exercise logs each call and checks the most recent 20 results offline. With no calls yet, keep the skill under observation. A review can propose changes using the failed cases.

### ⑤ Prune / Reinforce

For the last 20 calls, keep a skill above 90%, improve it from 50% through 90% inclusive, and flag it for possible removal below 50%. Thus 9, 10, 18 and 19 successes yield `prune`, `improve`, `improve` and `keep` respectively.

Weekly review classifies skills: healthy (keep) / needs-improvement (self-improve) / dying (prompt user).

---

## A Concrete Example

User: "organize my inbox, categorize by topic, and summarize."

1. **Execute**: Agent does it in 8 steps;
2. **Evaluate**: 8 ≥ 5 → worth distilling;
3. **Extract**: generates `summarize-inbox` skill (read→categorize→summarize→report);
4. **Review** the draft and approve the first version in the exercise loader;
5. **Next time**: "organize email" triggers the skill instead of re-planning;
6. **Iterate**. Two errors in 20 calls give 90%, so the loader requests an improvement. Test the proposed promotion rule on labeled messages, including ordinary bills. Approve the new draft only after checking that both categories work.

> 📌 A normal Agent re-plans from scratch on the 6th run; Hermes' 6th run uses its own skill, refined through 5 iterations.

---

## vs a Human-Maintained Skill Library

| Dimension | Hand-written (OpenClaw) | Self-evolving (Hermes) |
|-----------|-------------------------|------------------------|
| Source | human | human + Agent |
| Iteration | human releases | Agent offline auto |
| Coverage | human imagination | actual task trajectories |
| Personalization | generic | user-specific |
| Audit | easy | needs draft + audit |

---

## Safeguards in the Exercise

Our loader implements the following checks. The commands below are pseudocode.

1. **Draft mechanism** — new skills are `status: draft` until approved;
2. **Security audit** — distilled SKILL.md passes permission checks (`tools`/`permissions`);
3. **Rollback** — skills keep versions;
4. **User veto** — `hermes skills disable <name>` anytime.

```text
hermes skills list              # active/draft/disabled with versions
hermes skills approve summarize-inbox
hermes skills rollback summarize-inbox v2
```

---

## Section Summary

| Topic | Key point |
|-------|-----------|
| 5 stages | evaluate → extract → save draft → iterate → prune |
| Signals | steps / repetition / feedback / success |
| Iteration | Review the latest 20 calls offline |
| Safety | draft + audit + rollback + veto |
| Essence | from "human writes skills" to "Agent writes + iterates" |

---

*Next section: [15.5 Three-Layer Memory](./05_memory.md)*
