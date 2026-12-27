# 14.4 Multi-Channel Routing: WhatsApp / Telegram / Discord / Slack / Signal

> 🦞 *"The user key is already in your pocket — put the Agent into that key."*

---

## Five Channels at a Glance

| Channel | Protocol | Group chat | Attachments | Char limit |
|---------|----------|-----------|-------------|------------|
| WhatsApp | Web multi-device | ✅ | ✅ | 65536 |
| Telegram | Bot API | ✅ (@bot) | ✅ | 4096 |
| Discord | Bot API + Gateway | ✅ | ✅ | 2000 |
| Slack | Bolt SDK | ✅ | ✅ | 40000 |
| Signal | signal-cli | ✅ | ✅ | 2000 |

Character limits vary 30× — OpenClaw handles this with **auto-chunking** (split long replies by paragraph to fit each platform's limit).

---

## Group Chat & DM Policies

For the Compose deployment in 14.2, run `docker compose run --rm openclaw-cli channels login` and follow the WhatsApp QR instructions. For a dedicated test number, merge this [WhatsApp example](https://docs.openclaw.ai/channels/whatsapp) into `~/.openclaw/openclaw.json`. The number is a placeholder. QR linking establishes the session. Access rules decide who may use it.

```json
{
  "channels": {
    "whatsapp": {
      "dmPolicy": "allowlist",
      "allowFrom": [
        "+12025550123"
      ],
      "groupPolicy": "disabled"
    }
  }
}
```

Group admission (`groupPolicy`) can be `disabled`, `allowlist` or `open`. A separate `requireMention` rule controls when to respond in admitted groups. A mention cannot reopen a disabled group.

| dmPolicy | Who may send direct messages | Use case |
|---|---|---|
| `pairing` | Senders approved through pairing | Review each new contact |
| `allowlist` | Numbers listed in `allowFrom` | Small trial |
| `open` | Anyone, with an explicit wildcard | Public inbox, higher risk |
| `disabled` | Nobody | Pause direct messages |

---

## Cross-Channel Identity

**Design sketch for a custom application. Keep this YAML out of the OpenClaw JSON5 file.**

```yaml
session:
  cross_channel_identity: true   # default false (privacy)
  identity_resolver: "phone"     # match by phone number
```

When enabled, the same human's WhatsApp/Telegram/Signal conversations merge into one session — shared memory, shared skills, consistent persona. (Claude Code, by contrast, keeps each terminal window as an independent session.)

![Cross-channel identity: session merge](../svg/chapter_openclaw_04_session_merge.svg)

---

## WhatsApp: QR-Linking Engineering Impact

WhatsApp uses QR linking (not a token), which means:

1. Persist session data so you can recreate the container without losing the pairing.
2. Your application can monitor the connection and back off between retries.
3. Rate limits can reduce bursts, but platform restrictions still apply. Use a test number.

**Design sketch for a custom application. Keep this YAML out of the OpenClaw JSON5 file.**

```yaml
channels:
  whatsapp:
    phone: "+12025550100"          # a spare number
    test_senders: ["+12025550123"]
    accept_groups: false
    rate_limit: "3/m"
  watchdog:
    enabled: true
    check_interval_s: 60
```

---

## Telegram / Discord / Slack Special Cases

- **Telegram** topic/thread → separate session (per `message_thread_id`); merge with `merge_threads: true` if you want global group memory.
- **Discord / Slack** → maintain an `allowed_channels` allow-list; use minimal bot permissions; slash commands are a natural user key.
- **Signal** → via `signal-cli`; best privacy (no Meta/Google data sharing), but needs a dedicated daemon.

---

## Section Summary

| Topic | Key point |
|-------|-----------|
| Channels | 5 platforms (WhatsApp/Telegram/Discord/Slack/Signal) |
| Group policy | Check admission and mentions separately |
| DM policy | Use allowlist with allowFrom for a trial |
| Cross-channel | `cross_channel_identity: true` merges one human's sessions |
| Auto-chunking | split replies per platform limit |

---

*Next section: [14.5 Skills & Plugin Ecosystem](./05_skills_and_plugins.md)*
