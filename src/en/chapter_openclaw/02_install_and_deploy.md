# 14.2 Installation & 4 Deployment Modes

> 🦞 *"Four ways to run OpenClaw — from 'try it out' to 'production'."*

---

## Overview

| Mode | Command | For | Persistence | Isolation |
|------|---------|-----|-------------|-----------|
| **A. npx** | `npx openclaw@2026.12.21 onboard` | Try / demo | `~/.openclaw/` | None |
| **B. Install script** | `curl -fsSL openclaw.ai/install.sh \| bash` | Daily long-term use | Local | None |
| **C. Source build** | `git clone` + `pnpm install` | Development / reading source | Local | None |
| **D. Docker gateway** | `docker compose` | Production / isolation | Volume | ✅ |

![Four deployment modes](../svg/chapter_openclaw_02_deploy_modes.svg)

---

## Mode A: npx (Try It Out)

```bash
npx openclaw@2026.12.21 --version
npx openclaw@2026.12.21 onboard
```

This chapter uses [OpenClaw 2026.12.21](https://github.com/openclaw/openclaw/releases/tag/v2026.12.21). Its [installation guide](https://github.com/openclaw/openclaw/blob/v2026.12.21/docs/install/index.md) recommends Node.js 26. Check the version before starting the wizard. `npx` can reuse local packages and the npm cache. A missing version may need downloading.

Onboarding configures model access, the gateway and optional channels. Prompts vary by release and earlier choices. The default [configuration](https://docs.openclaw.ai/gateway/configuration) lives in `~/.openclaw/openclaw.json` (JSON5). After installing the CLI, check `openclaw gateway status` and use `openclaw dashboard` to open the UI. Choose `openclaw onboard --install-daemon` for automatic startup. Skip the extra onboarding command if the installer ran it already.

## Mode B: Install Script (Recommended for Daily Use)

```bash
# macOS / Linux / WSL2
curl -fsSL https://openclaw.ai/install.sh | bash
# The installer can select a newer version and usually starts onboarding.
openclaw --version

# Windows (PowerShell)
powershell -c "irm https://openclaw.ai/install.ps1 | iex"
```

Three update channels: `stable` (production) / `beta` / `dev`.

## Mode C: Source Build

```bash
git clone --branch v2026.12.21 https://github.com/openclaw/openclaw.git
cd openclaw
corepack enable
pnpm install && pnpm build && pnpm ui:build
pnpm add --global "openclaw@link:$PWD"
openclaw onboard
```

If you only want to read the source, stop after cloning. To run it, make sure Corepack is available, build the backend and UI, then link the CLI to this checkout.

Source layout (per `main`): `src/` (agent / gateway / config / memory), `extensions/` (channel plugins), `skills/`, `packages/`.

## Mode D: Run the Gateway with Docker Compose

Follow the [Docker guide for this release](https://github.com/openclaw/openclaw/blob/v2026.12.21/docs/install/docker.md) in a separate practice directory. If you have the checkout from Mode C, start at `export` in its root. Review mounts and port bindings first and keep the dashboard local.

```bash
git clone --branch v2026.12.21 https://github.com/openclaw/openclaw.git
cd openclaw
export OPENCLAW_IMAGE="ghcr.io/openclaw/openclaw:2026.12.21"
./scripts/docker/setup.sh
docker compose ps
docker compose logs --tail 50 openclaw-gateway
```

Setup runs onboarding, generates a gateway token and starts the gateway through Compose. Keep the local `.env` containing the token private. Check `docker compose ps` for service status.

Persist the configuration directory (normally `~/.openclaw` on the host). A WhatsApp session stored only inside a removed container may need a new QR scan after recreation. Mount only the files needed for practice, read-only when possible. The gateway can still modify writable mounts. Configure tool sandboxing separately.

## Verify: `openclaw doctor`

The checklist below illustrates what to look for. Output varies by release.

```text
$ openclaw doctor
✓ Node.js / pnpm / API key / Config / Memory
✓ Channels: Telegram ● online / WhatsApp ○ not configured
✓ Skills: 28 loaded
✓ Sandbox: local (no isolation) — consider Docker for production
```

## Decision Summary

| Goal | Pick |
|------|------|
| 5-minute try | A (npx) |
| Daily 24/7 | B + `--install-daemon` |
| Read source / modify | C (source) |
| Team / production | D (Docker) |

---

*Next section: [14.3 Architecture: Gateway / Agent Loop / Skills](./03_architecture.md)*
