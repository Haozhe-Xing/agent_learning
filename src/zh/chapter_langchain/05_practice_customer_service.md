# 12.5 实战：多功能客服 Agent

## 离线项目：中断后恢复售后工单，不重复创建

这个项目用固定订单和带版本的政策生成不可变草稿；由应用检查**这份草稿**是否获批，然后才写入一张**模拟售后工单**。不会发邮件、退款或连接真实业务系统。流程是确定性的，不调用模型。

从仓库根目录运行：

```bash
python3 examples/after_sales_lab/demo.py
```

演示会启动多个独立进程。刻意中断发生在**模拟工单系统提交写入之后、工作流保存核验状态之前**。恢复时，同一份草稿仍用同一个防重复键，工单系统返回已有的工单。

| 观察到的结果 | 这说明什么 |
|---|---|
| 草稿待确认、工单数是 0，提前执行被拒绝 | 生成草稿不等于获准写入。 |
| 模拟中断后工单数是 1，草稿仍显示已确认 | 工单系统写入和工作流检查点是两件事。 |
| 两次重试返回同一个工单 ID，数量始终是 1 | 恢复没有重复产生副作用。 |

这里只验证本地两个持久化存储之间的恢复行为，不保证任意外部 API 都能防重。逐条操作见[项目双语指南与源码](https://github.com/Haozhe-Xing/agent_learning/tree/main/examples/after_sales_lab)，并可对照[§8.7](../chapter_harness/07_resumable_tasks.md)的检查点实验。

## 接入真实模型的示例

客服实战用固定数据演示 FAQ、订单查询、商品推荐和投诉草稿。工具函数封装业务逻辑，`create_agent` 根据会话选择工具。示例只生成投诉草稿。真实工单写入时，应用应验证身份、授权和业务审批。

![多功能客服 Agent 系统架构](../svg/chapter_langchain_05_customer_service.svg)

在仓库根目录设置 `OPENAI_API_KEY`，然后运行脚本。可通过 `CUSTOMER_SERVICE_MODEL` 指定支持 Chat Completions 工具调用的模型。

```bash
python -m pip install "langchain>=1,<2" "langchain-openai>=1,<2"
python examples/chapter12/customer_service.py
```

```python
{{#include ../../../examples/chapter12/customer_service.py}}
```

`InMemorySaver` 搭配固定的 `thread_id` 保留该 CLI 会话的上下文，退出后状态消失。先问 `Where is ORD-12345678?`，再问 `What did I order?`。生产环境需要持久化 checkpointer，并在服务端验证调用者与会话的归属关系。参见[第 13 章](../chapter_langgraph/README.md)。
