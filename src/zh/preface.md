# 前言

学完这本书，你能做一个会调用工具的 **Agent（智能体）**。第 12 章里，你会用模拟订单做一个客服助手。你可以让它查书有没有发货，再问“我买的是哪本？”它还记得你问的是哪笔订单。

先试试自己当助手。周五晚上，有人问：“明早八点能进图书馆吗？”**用一句话回答，并说出依据。** 不用写代码。

- 作息表上写着，每天早上八点开门。
- 今天的新通知说，本周六推迟到九点开放。

<details>
<summary>看看你有没有把日期对上</summary>

“明早八点还进不去。图书馆今天通知，本周六九点才开门。”周五的“明早”正好是周六，所以这条临时通知适用。

</details>

[第一次用 ChatGPT、Claude 和 Gemini](./getting_started/first_chat.md) 介绍了怎样在网页上提问、上传文档和核对图片中的信息。

**[先读第 1.3 节的带伞小例子](./chapter_intro/03_architecture.md)**

读完第 1.3 节开头的两段，试着说出助手已经查到了什么。如果你要在外面待到晚上，它还得查什么？能回答这两个问题，你就知道 Agent 怎样决定下一步做什么了。

## 从一次答错开始

假如校园助手仍然回答“八点开门”，它在哪一步漏掉了通知？先看它查到了什么，再看它把哪些内容交给了模型。

| 在程序里看到了什么 | 下一步可以试什么 |
| --- | --- |
| 搜到了上学期的旧公告 | [把日期和校区加进检索条件](./chapter_rag/01_rag_concepts.md) |
| 通知在检索结果里，发给模型时却少了最后一段 | [算算输入和输出还剩多少空间](./chapter_llm/05_model_parameters.md) |
| 代码里写了查开放时间的函数，运行记录里却找不到它的返回值 | [跟着一次工具调用读消息记录](./chapter_langchain/03_langchain_agents.md) |
| 这次答对了，换个问法又错了 | [把两个问法都留作测试](./chapter_20_evaluation/01_evaluation_methods.md) |

## 如何使用这本书？

从[第 1 章](./chapter_intro/README.md)可以了解 Agent 怎样接下任务、调用工具、根据结果继续行动。想先练习把问题问清楚，可以读[入门篇](./part1.md)。

![推荐学习路线](./svg/preface_learning_path.svg)

会读 Python 函数和字典，就能跟着[核心能力篇](./part2.md)试用工具。已经写过小工具的话，打开[编程助手的完整实现](./chapter_23_coding_agent/05_full_implementation.md)，找出它在什么情况下会再调用一次工具，什么时候会停下来。

**回来继续学？** 试试这三项新练习。

- [同一天气工具，两种 API](./chapter_tools/02_function_calling.md)　删掉一座城市的返回值，观察助手何时应该停下来。
- [人工审批与恢复](./chapter_langgraph/05_human_in_the_loop.md)　拒绝一次发信请求，检查队列里有没有多出邮件。
- [多轮对话评分](./chapter_20_evaluation/06_agent_evaluation.md#dialogue-success)　移动两次失败的位置，看有几位学生能办完事。

想读研究案例，可以从[搜索助手如何改进自己](./chapter_self_evolving/04_recursive_self_improvement.md#search-evolution)开始。

## 技术栈概览

写代码时再按例子准备环境。书中的 Python 示例使用 Python 3.11 或更高版本。不同项目会用到 LangChain、LangGraph、OpenAI Agents SDK 等框架，读第一章时都可以先跳过安装。
