# 14.6 Practice: Build a Personal Assistant

> 🦞 *"From zero to a 24/7 personal assistant, in five steps."*

---

## Goal

Build a Telegram assistant that summarizes mail, lists events, records notes, reports free disk space and prepares a daily digest. Run `node examples/chapter14/assistant.mjs` from the repository root. It works offline with two messages, one meeting and a simulated disk. Predict the digest after a guest and the owner each try to save a note.

![Practice message flow](../svg/chapter_openclaw_06_practice_flow.svg)

---

## Step 1: Install & Initialize

The optional deployment uses the Compose setup in 14.2. Run `docker compose ps` in the deployment directory to check the gateway. For the offline exercise, skip deployment and use the fictional owner ID below. The skills and permissions belong to the exercise application.

## Step 2: Configure Telegram

Set the token during onboarding. Merge these [Telegram settings](https://docs.openclaw.ai/channels/telegram) into `~/.openclaw/openclaw.json`, replacing the placeholder with your numeric user ID. Direct messages are restricted and groups are disabled. Message access grants no shell permissions.

```json
{
  "channels": {
    "telegram": {
      "dmPolicy": "allowlist",
      "allowFrom": [
        "123456789"
      ],
      "groupPolicy": "disabled"
    }
  }
}
```

## Step 3: Register the Five Operations

A skill description can help the model choose a tool. The application decides whether to run it. The channel adapter supplies the authenticated sender ID. The caller cannot grant itself permission by writing “I am the owner” in a prompt.

```js
{{#include ../../../examples/chapter14/assistant.mjs}}
```

## Step 4: Restrict Access

This YAML sketches the exercise policy. Keep it separate from OpenClaw’s JSON5 configuration.

```yaml
operations:
  owner: [email_summary, today, save_note, disk_usage, digest]
  everyone_else: []
  shell: false
limits:
  messages_per_minute: 3
```

A request for free disk space needs no command string. The handler returns a fixed reading and rejects extra arguments. Checking only the first word of a command cannot constrain what the remaining arguments do. A real adapter should expose a narrow read-only operation with a fixed scope, output limit and timeout.

## Step 5: Monitor the Gateway

In a test deployment, check `docker compose logs --tail 50 openclaw-gateway`. If a reminder repeats, pause the gateway with `docker compose stop openclaw-gateway`. Check outstanding jobs and any effects already delivered. Replay one reminder offline before resuming with `docker compose start openclaw-gateway`.

## Acceptance: Three Commands

| Command | Expected | Capability |
|---------|----------|-----------|
| "What’s in my inbox?" | Two subjects | `email_summary` |
| "Save a note for Friday" | Owner saves one note, guest is refused | `save_note` |
| "How much space is free?" | 12 GiB out of 20 GiB | `disk_usage` |

The final digest counts two messages, one event and one note. The rejected request left no trace in the note list.

---

## Failure Modes & Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| bot doesn't reply | gateway down / bad token | `docker compose ps` and gateway logs |
| "permission denied" | dmPolicy too strict | check `allowFrom` |
| operation blocked | unknown tool or extra input | inspect the operation contract |
| repeated alerts | duplicated scheduled job | check job IDs before restarting |

---

## Section Summary

| Topic | Key point |
|-------|-----------|
| 5 steps | install → Telegram → skills → permissions → monitoring |
| Security | fixed operations, refuse unknown senders |
| Gateway | Docker Compose with persistent state |
| Acceptance | mail, notes and disk readings |

---

*Next section: [14.7 Lessons for Engineers](./07_lessons_for_engineers.md)*
