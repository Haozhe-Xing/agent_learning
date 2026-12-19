# 18.5 实战：多 Agent 软件开发团队

开发节点已经改了三次，测试仍然报错：`add(2, 3)` 返回了 `-1`。这时工作流该结束吗？该生成交付文件吗？

**应该结束，但不能交付。** 次数上限决定还能不能再试，测试结果决定能不能交付。下面用一个离线的 LangGraph 项目，把这两个判断分别写进图里。

## 先跑通一次

从仓库根目录开始，用 Python 3.10 或更高版本。以下是 macOS / Linux 命令；Windows PowerShell 用 `.venv\Scripts\Activate.ps1` 激活环境。首次安装需要下载依赖，运行时不需要 API key 或模型服务。

```bash
cd examples/dev_team
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python dev_team.py
```

第一行应为 `attempts=1 passed=True phase=docs`，随后会打印工作目录和 pytest 的结果（`2 passed`）。打开那个目录，按文件的用途检查：

- `app.py` 和 `app_test.py` 是本轮的实现和测试。仅凭它们存在，还不能说通过了验收。
- `Dockerfile` 和 `README.md` 分别由 DevOps 和文档节点在测试通过后写入。这里的“交付”只指生成这两个文件，没有构建镜像或部署服务。

每次运行默认使用新的临时目录。自己传入 `workspace_dir` 时，请用空目录，避免把上次成功留下的文件当成本次产物。

## 沿着状态追一次决策

产品经理把整数加法、乘法写进规格，架构师约定模块接口。开发节点调用 `DeterministicDeveloper` 写入固定的实现和测试，每写一次就把 `iteration` 加一。测试节点在工作目录里启动 pytest 子进程，把输出存入 `test_output`，只有退出码为 0 才把 `test_passed` 设为真。六个角色通过 `DevState` 交接，另有一个节点专门记录失败。

| 本轮测试 | 已用次数（最多三次，含首次） | 路由 | 下一步 |
| --- | --- | --- | --- |
| 通过 | 1、2 或 3 | `deliver` | DevOps → 文档 → 结束 |
| 未通过 | 1 或 2 | `fix` | 回到开发节点，重写后再测 |
| 未通过 | 3 | `fail` | 记为 `failed`，保留最后一次测试输出，结束 |

如果写成 `passed or hit_cap`，第三次失败也会生成交付文件。反过来，先判断次数用完就直接报错，又会拒绝第三次才修好的版本。对照[可运行源码](https://github.com/Haozhe-Xing/agent_learning/blob/main/examples/dev_team/dev_team.py)里的条件顺序和边：

```python
{{#include ../../../examples/dev_team/dev_team.py:delivery_gate}}
```

为什么不把测试、DevOps 和文档同时启动？测试还没结束，后两者就可能把未通过的版本标成可交付。即使只把后两者放到通过之后并行，它们也会在同一步写入同一个标量 `current_phase`。这里按顺序执行，任何一步都有唯一的阶段值。

## 让最后一次测试决定结果

先预测两组实验中哪些文件会出现，再在同一目录执行：

```bash
python -m pytest -q -k last_attempt
```

[回归测试](https://github.com/Haozhe-Xing/agent_learning/blob/main/examples/dev_team/tests/test_dev_team.py)里的 `ScriptedDeveloper` 只改实现，把 `a + b` 换成 `a - b`，保持测试不变。这样两组都用完三次机会，唯一差别是第三次是否修正了加法。

| 参数 | 三次测试 | 最终阶段 | 交付文件 |
| --- | --- | --- | --- |
| `bad_attempts=3` | 失败、失败、失败 | `failed` | 两个都没有；`test_output` 中能找到 `test_add` |
| `bad_attempts=2` | 失败、失败、通过 | `docs` | 两个都有，内容与状态中的记录一致 |

这里也应看到 `2 passed`。这次通过的是两条**工作流回归测试**：第一条恰恰要求内部的加法测试失败，而且图没有误交付。执行 `python -m pytest -q` 可跑完整套件。

## 哪些结论还不能下？

本例验证的是调度规则。开发者按预设轮次改代码，不会读取报错自行修复，换一段需求文字也不会生成别的应用。实现和测试还来自同一开发者，测试通过不代表完整需求已满足。试想两者都把加法写成了减法：要发现这个问题，需要把 `add(2, 3) == 5` 这样的验收用例放到开发者不能改写的独立测试集中。

本例只运行仓库中受信任的固定代码。普通子进程不是沙箱，不要直接用它执行外部或模型生成的未知代码。

下一节：[18.6 论文解读：多 Agent 系统前沿研究](./06_paper_readings.md)
