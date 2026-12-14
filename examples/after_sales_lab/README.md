# 售后工单实验 / After-sales ticket lab

**工单已创建，但 Agent 没收到回执。重试会再开一张吗？**<br>
**The ticket was created, but the Agent missed the reply. Will retrying open a second one?**

从仓库根目录运行。只需 Python 3.10+ 标准库。演示在临时目录中模拟审批，结束后自动清理。<br>
Run from the repository root with Python 3.10+ (standard library only). The demo simulates approval in a temporary directory and cleans up after itself.

```sh
python3 examples/after_sales_lab/demo.py
```

这是离线工作流实验：确定性规划器调用订单和政策工具，生成待审草稿。只在本地 SQLite 里创建虚构的审核工单，不调用模型或外部服务，不发邮件，不退款。<br>
This offline workflow uses a deterministic planner, order lookup and policy check. The only effect is a fictional review ticket in local SQLite. No LLM, network, email or refunds.

## 动手试 / Try it yourself

在同一个终端（Bash 或 Zsh）中逐段运行。先读草稿，核对订单、政策依据和拟执行的动作。<br>
Run each block in the same Bash or Zsh session. Inspect the order, policy evidence and proposed action before approving.

```sh
db="$(mktemp -d)/workflow.db"
lab() { python3 examples/after_sales_lab/lab.py --db "$db" "$@"; }
draft=$(lab draft --order ORD-1001 --issue damaged)
printf '%s\n' "$draft"
id=$(printf '%s\n' "$draft" | python3 -c 'import json,sys; print(json.load(sys.stdin)["draft_id"])')
```

只有 `approve` 才能批准指定草稿。审批前直接执行 `run` 会失败。**预测：** 如果审批之后、写入之前中断，和工单已写入但回执丢失相比，哪一个字段能区分两种情况？<br>
Only `approve` authorizes a particular draft. A premature `run` fails. **Predict:** Which field distinguishes stopping before the write from losing the reply after it?

```sh
lab approve --draft-id "$id"
lab status --draft-id "$id"
```

现在模拟工单服务已提交、本地尚未记录核验结果的中断。退出码 75 是预期结果。<br>
Now interrupt the run after the provider commits but before the workflow records verification. Exit code 75 is intentional.

```sh
code=0
lab run --draft-id "$id" --stop-after-write || code=$?
test "$code" -eq 75
lab status --draft-id "$id"
```

**答案：** 两次都是 `approved`，本地 `ticket_id` 都为 `null`，但服务端的 `ticket_count` 从 0 变为 1。重试两次，核对工单号和数量。<br>
**Answer:** Both snapshots say `approved` with a local `ticket_id` of `null`, but the provider's `ticket_count` changes from 0 to 1. Retry twice and compare the IDs and counts.

```sh
lab run --draft-id "$id"
lab run --draft-id "$id"
lab status --draft-id "$id"
```

结果应为 `verified`，工单号不变，数量始终为 1。再试边界：同为 `damaged`，`ORD-1002` 在第 7 天可建草稿，`ORD-1003` 在第 8 天会被拒绝。<br>
Expect `verified`, the same ticket ID, and exactly one ticket. Try the policy boundary with `damaged`: `ORD-1002` qualifies on day 7; `ORD-1003` is rejected on day 8.

## 读代码 / Read the code

- **第 3、12 章 / Chapters 3 and 12:** [`plan`](lab.py) 调用两个带类型标注的只读工具。草稿只是建议，审批由应用控制。<br>
  The planner uses two typed, read-only tools. It proposes an action; the application controls approval.
- **第 8 章 / Chapter 8:** [原示例 / Original example](../chapter08/resumable_task.py) 把写入和检查点放在一个事务中。这里 `$db` 保存工作流，`$db.provider.sqlite3` 保存工单，两者独立提交。重试复用同一幂等键，服务端唯一约束阻止重复写入；`receipt` 核对完整内容，`run` 才记录工单号。<br>
  The original example commits the effect and checkpoint together. Here `$db` tracks workflow state and `$db.provider.sqlite3` holds tickets in separate transactions. Retries reuse the same key. Provider-side uniqueness prevents duplicates; `receipt` checks the full payload before `run` saves the ticket ID.

**边界 / Limits:** 本实验用草稿内容的 SHA-256 作 ID 和幂等键。同一订单、问题和政策等内容完全相同就视为同一案件。生产系统应另设请求 ID，允许两起内容相同的合法案件，并做身份和权限校验。这里假定本地文件可信，命令行审批不是身份认证。请成对保留数据库。<br>
The SHA-256 digest of the proposal doubles as the draft ID and idempotency key. Identical order, issue, policy and other draft details mean one lab case. In production, separate the request ID from the digest so two legitimate identical cases can coexist, and authenticate and authorize the approver. The CLI trusts the local files; it is not an identity check. Keep both databases together.

首次启动时，工作流数据库先加写锁，再初始化工单数据库。工单表先提交，工作流表和第一份草稿一起提交；如果中途中断，重试可以复用尚无工单的工单数据库。反过来，已有工作流时缺少工单数据库，或者只剩有工单的数据库，都必须恢复原来的文件对。<br>
First startup takes the workflow database's write lock before bootstrapping the provider. The provider schema commits first; the workflow schema and first draft commit together. If interrupted, a retry can reuse a provider with no tickets. A missing provider for an existing workflow, or a surviving provider with tickets and no workflow, requires restoring the original pair.

## 验收 / Test

```sh
python3 -m unittest discover -s examples/after_sales_lab -v
```
