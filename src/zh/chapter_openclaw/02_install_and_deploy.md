# 14.2 安装与四种部署方式

> 🦞 *"四种姿势把 OpenClaw 跑起来——从'尝鲜'到'生产'。"*

---

## 一、四种部署方式一览

OpenClaw 支持从"一条命令尝鲜"到"容器化生产"的完整光谱。选哪种，取决于你的目标——**是只想花 5 分钟看它长什么样，还是要一个 24/7 不挂、出问题能秒回滚的生产实例**：

| 方式 | 命令 | 适合 | 持久化 | 隔离 |
|------|------|------|--------|------|
| **A. npx 一键** | `npx openclaw@2026.12.21 onboard` | 尝鲜 / demo | 本地 `~/.openclaw/` | 无 |
| **B. 官方安装脚本** | 见下 | 日常长期使用 | 本地 | 无 |
| **C. 源码构建** | `git clone` + `pnpm install` | 二次开发 / 读源码 | 本地 | 无 |
| **D. Docker 网关** | `docker compose` | 生产 / 隔离 | volume 挂载 | ✅ |

![四种部署方式的取舍](../svg/chapter_openclaw_02_deploy_modes.svg)

**这四个方式的本质区别，只有两个维度**：① 要不要常驻（决定是否值得配守护进程）；② 要不要隔离（决定是否用 Docker）。其余都是细节。

---

## 二、方式 A：npx 一键（尝鲜）

这是最快的上手方式，一条命令起一个交互式向导：

```bash
npx openclaw@2026.12.21 --version
npx openclaw@2026.12.21 onboard
```

本章以 [OpenClaw 2026.12.21](https://github.com/openclaw/openclaw/releases/tag/v2026.12.21) 为例。先检查版本，再启动向导。该版[安装说明](https://github.com/openclaw/openclaw/blob/v2026.12.21/docs/install/index.md)推荐 Node.js 26。`npx` 可复用本地依赖和 npm 缓存，缺少相应版本时可能要下载。

`onboard` 用于初始化模型访问、网关和可选渠道，具体步骤随版本和选择变化。[默认配置](https://docs.openclaw.ai/gateway/configuration)位于 `~/.openclaw/openclaw.json`，使用 JSON5。安装 CLI 后，`openclaw gateway status` 检查网关，`openclaw dashboard` 打开控制台。需要自动启动才用 `openclaw onboard --install-daemon`。安装脚本若已完成初始化，跳过重复的向导。

## 三、方式 B：官方安装脚本（推荐日常使用）

安装脚本会检查运行环境并安装 CLI。它可能选择比本章更新的版本。需要逐条复现实验时，选方式 A 或 C。

### 3.1 macOS / Linux / WSL2

```bash
# 1) 下载并执行官方安装脚本
curl -fsSL https://openclaw.ai/install.sh | bash

# 脚本通常会进入向导。仅当跳过初始化时，另行运行 openclaw onboard
openclaw --version
```

**`curl | bash` 安全吗？** 这是很多人第一次装会犹豫的地方。它的风险在于"你执行了一个还没看过内容的远程脚本"。稳妥做法是先下载、读一遍、再执行：

```bash
# 更稳妥的两步法
curl -fsSL https://openclaw.ai/install.sh -o install.sh   # 先下载
less install.sh                                          # 读一遍，确认没猫腻
bash install.sh                                          # 再执行
```

### 3.2 Windows（PowerShell）

```powershell
powershell -c "irm https://openclaw.ai/install.ps1 | iex"
```

原理和 macOS 一样：`irm`（Invoke-RestMethod）下载脚本，`iex`（Invoke-Expression）执行它。

### 3.3 三个更新 channel

装好后可以用 `openclaw update --channel <name>` 切换更新通道。**这是很多新手忽略、但生产很重要的一项**：

| channel | 定位 | 适合谁 |
|---------|------|--------|
| `stable` | 稳定版，经过充分测试 | 生产 / 日常（**默认，别乱切**） |
| `beta` | 新特性，基本稳定 | 想提前用新功能的尝鲜者 |
| `dev` | 前沿构建，可能坏 | 贡献者 / 想跟踪最新代码的人 |

> 💡 **生产环境永远用 `stable`**。`beta`/`dev` 可能引入未测试的破坏性变更，你不想让一个 24/7 跑着的个人助理在某次自动更新后悄悄挂掉。

---

## 四、方式 C：源码构建（读源码 / 二次开发）

如果你想**读源码**（本书第 14.3/14.4/14.5 的架构讲解就建立在这上面）或**改功能**，就该从源码跑：

```bash
git clone --branch v2026.12.21 https://github.com/openclaw/openclaw.git
cd openclaw
corepack enable
pnpm install && pnpm build && pnpm ui:build
pnpm add --global "openclaw@link:$PWD"
openclaw onboard
```

源码由多个 pnpm 工作区包组成。先确认 Corepack 可用，按项目声明选择 pnpm 版本。依次构建后端和界面，再把 CLI 链接到这份源码。若只想阅读代码，克隆完成就可以停下。

源码结构（以 `main` 分支为准，目录名可能随版本微调）：

```
openclaw/
├── src/
│   ├── agent/            # Agent Loop + 工具实现（14.3 节 Layer 3/4）
│   ├── gateway/          # 消息中枢 + 渠道适配器（14.3 节 Layer 1/2）
│   ├── config/           # 配置加载 + schema 校验
│   ├── memory/           # 记忆系统（SQLite + 摘要）
│   └── ...
├── extensions/           # 各平台的渠道插件（Telegram/WhatsApp/Discord...）
├── skills/               # 内置 Skills（14.5 节讲）
└── packages/             # 共享工具包
```

> 📌 **读源码的正确姿势**：从 `src/gateway/` 和 `src/agent/` 开始——这是第 14.3 节四层架构的落点，也是理解"消息怎么流动"最直接的入口。

---

## 五、方式 D：用 Docker Compose 运行网关

在独立的练习目录里，按[该版本的 Docker 指南](https://github.com/openclaw/openclaw/blob/v2026.12.21/docs/install/docker.md)选择镜像。已有方式 C 的同版本源码时，从仓库根目录的 `export` 这一步开始。配置前先核对端口、挂载和权限，练习时只向本机开放控制台。

```bash
git clone --branch v2026.12.21 https://github.com/openclaw/openclaw.git
cd openclaw
export OPENCLAW_IMAGE="ghcr.io/openclaw/openclaw:2026.12.21"
./scripts/docker/setup.sh
docker compose ps
docker compose logs --tail 50 openclaw-gateway
```

脚本调用向导，生成网关令牌，并通过 Compose 启动网关。保管好含令牌的 `.env`，不要把它提交到仓库。`docker compose ps` 可检查服务是否在运行。

| 检查项 | 例子 | 影响 |
|---|---|---|
| 持久化目录 | 默认主机目录 `~/.openclaw` | 保留配置和已配对的 WhatsApp 会话。若只写在容器内部，删除并重建容器后可能需要重新扫码 |
| 工作区挂载 | 只共享练习所需的文件 | 容器能读写获准挂载的主机文件。只需读取时选只读挂载 |
| 模型访问 | 通过向导配置 | 避免在镜像、命令行和日志里写入密钥 |
| 工具沙箱 | 单独限制工具权限 | 网关运行在容器里并不会自动启用工具沙箱 |

---

## 六、验证安装：`openclaw doctor`

装完先跑自检，别急着上线。`doctor` 会逐项检查依赖、配置、渠道、记忆、沙箱：

```bash
$ openclaw doctor
```

以下是读日志时可用的检查清单。示例值和排版因版本而异。

```
✓ Node.js      v26.15.1
    # 先对照所安装版本的运行时要求

✓ pnpm         project version
    # 包管理器（仅源码方式需要）

✓ Anthropic    API key set (sk-ant-...)
    # LLM 密钥已配置，Agent 能调模型了

✓ Config       /Users/you/.openclaw/openclaw.json
    # 配置文件存在且能解析

✓ Memory       SQLite ok (0 sessions)
    # 记忆库正常（0 sessions 表示还没有历史会话）

✓ Channels
    Telegram   ● online (bot @openclaw_bot)     # 这个渠道已连上
    WhatsApp   ○ not configured                 # 这个渠道还没配

✓ Skills       28 loaded                        # 内置 Skills 加载了 28 个

✓ Sandbox      local (no isolation) — consider Docker for production
    # ⚠️ 关键警告：当前沙箱无隔离，生产建议换 Docker
```

**`doctor` 的核心价值在于最后一行**——它会主动提醒你"当前沙箱等级不足"。很多人在本地跑得好好的，直接照搬上生产，结果 Agent 一个误操作 `run_command` 就把生产环境搞坏了。**上线前看 `doctor` 的 Sandbox 一行，是无沙箱还是 Docker，决定你能不能放心让 Agent 跑。**

---

## 七、部署决策小结

| 目标 | 选方式 | 为什么 |
|------|--------|--------|
| 5 分钟尝鲜 | A（npx） | 可利用本地缓存，适合短期体验 |
| 日常 24/7 个人用 | B（脚本）+ `--install-daemon` | 系统级命令 + 开机自启 + 崩溃自动拉起 |
| 读源码 / 改功能 | C（源码） | 能直接看到 `src/` 下的实现 |
| 团队 / 生产 / 隔离 | D（Docker） | 独立网关、持久化挂载，另配工具沙箱 |

**一个务实的判断原则**：先 A 尝鲜 → 觉得好用切 B 日常用 → 要改功能才上 C → 涉及敏感数据/多人共享才上 D。**不要一上来就 Docker**——它带来的隔离是有代价的（配置、日志、调试都更麻烦），个人本地用方式 B 完全够。

---

*下一节：[14.3 架构深度解析：Gateway / Agent Loop / Skills](./03_architecture.md)*
