# 11.4 递归自我改进（RSI）

上一节介绍了如何把运行轨迹变成训练数据。递归自我改进（Recursive Self-Improvement，RSI）关注另一个问题：**这一轮通过评估的改动，会怎样影响下一轮产生改进的方式？**

设想一个整理图书标签的 Agent。它先学会去掉首尾空格。以后生成改进提案时，它也用新版的标签规则处理提示，于是能识别之前被空格挡住的线索，进而提出处理 Unicode 大小写的改动。第一轮更新了做事的方法，也改变了第二轮发现改进的条件。基础模型的权重可以全程保持固定。

## 11.4.1 找出递归发生的位置

| 场景 | 一轮结束后留下什么 | 产物怎样被使用 |
| --- | --- | --- |
| 单次反思 | 一份修改过的回答 | 当前任务用这份回答收尾 |
| 经验积累 | 失败记录、偏好或可复用技能 | 后续任务检索并复用这些经验 |
| 递归自我改进 | 经过评估的 Agent 版本 | 新版参与生成或测试下一轮改动 |

判断时，沿着版本产物往下追踪。若第 2 版更新了任务调度策略，而这个调度策略也负责安排第 3 版的候选试验，改动就进入了递归闭环。若优化器按固定方式反复打分，只把最佳结果交给使用者，这是常见的搜索流程。实际系统也可能同时积累经验和改进生成下一版的流程。

![同一条提示带有首尾空格。第二轮，只有用新规则读提示的提案器能识别 unicode。](../svg/chapter_self_evolving_04_rounds.svg)

一轮通常从可重现的基线开始。候选与基线使用相同的任务和资源预算。接纳条件可以结合任务成功率、改进所需的尝试数、成本与关键用例回归。拒绝候选时，后续仍从已接纳版本开始。每轮记录父版本、改动、分数和接纳理由，以便比较与回退。

## 11.4.2 离线练习：对照两种提案方式

把同一个图书标签整理程序运行两遍。两组从同一初始规则出发，使用相同的提示、开发集、回归集和留出集。每组有两轮，每轮最多评估一个候选。两组都用已接纳的规则整理标签，也都在该规则的基础上创建候选。实验只改变提案时用哪套规则读取提示。

- **固定提案器**每轮用初始规则读取提示。
- **随版本更新的提案器**每轮用当前已接纳的规则读取提示。

复制下面的代码，用 Python 3 运行。

```python
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class TagPolicy:
    strip_space: bool = False
    unicode_fold: bool = False


def normalize(text, policy):
    if policy.strip_space:
        text = text.strip()
    return text.casefold() if policy.unicode_fold else text.lower()


def propose(current, hint_policy):
    recognized = {"space": "strip_space", "unicode": "unicode_fold"}
    for hint in ("SPACE", " UNICODE "):
        field = recognized.get(normalize(hint, hint_policy))
        if field is not None and not getattr(current, field):
            return field
    return None


def score(policy, cases):
    return sum(normalize(text, policy) == expected for text, expected in cases)


development = [
    (" RED ", "red"),
    ("Straße", "strasse"),
    ("BLUE", "blue"),
    ("kit", "kit"),
]
regressions = [("isbn-10", "isbn-10"), ("sci-fi", "sci-fi")]
holdout = [("  CAFÉ ", "café"), ("Maße", "masse"), ("MATH", "math")]
round_budget = 2


def run_experiment(name, update_proposer):
    initial = current = TagPolicy()
    evaluated = accepted = 0
    print(name)

    for number in range(1, round_budget + 1):
        hint_policy = current if update_proposer else initial
        field = propose(current, hint_policy)
        if field is None:
            print(f"  Round {number}: no candidate")
            continue

        evaluated += 1
        candidate = replace(current, **{field: True})
        before = score(current, development)
        after = score(candidate, development)
        passed = score(candidate, regressions)
        if after <= before or passed != len(regressions):
            print(f"  Round {number}: rejected {field} (regression {passed}/{len(regressions)})")
            continue

        current = candidate
        accepted += 1
        print(f"  Round {number}: adopted {field} ({before} -> {after})")

    print(f"  Candidates evaluated: {evaluated}, accepted: {accepted}")
    print(f"  Development: {score(current, development)}/{len(development)}")
    print(f"  Holdout: {score(current, holdout)}/{len(holdout)}")


run_experiment("Fixed proposer", update_proposer=False)
run_experiment("Updated proposer", update_proposer=True)
```

两组的起始开发集成绩都是 2/4。第一轮都接纳 `strip_space`，提升到 3/4。第二轮，固定提案器把 `" UNICODE "` 转成 `" unicode "`，命中不了提示表。随版本更新的提案器使用首轮接纳的规则，把它转成 `"unicode"`，从而提出 `unicode_fold`。使用 `casefold()` 后，`Straße` 变成 `strasse`，这一项也通过了。

| 提案方式 | 使用轮数 | 已评估候选 | 已接纳候选 | 最终开发集 | 最终留出集 |
| --- | --- | --- | --- | --- | --- |
| 固定 | 2 | 1 | 1 | 3/4 | 2/3 |
| 随版本更新 | 2 | 2 | 2 | 4/4 | 3/3 |

**验证拒绝。** 在 `regressions` 里加入 `("Maße-id", "maße-id")`，模拟一类要求保留 `ß` 的标识。随版本更新的提案器仍会在第二轮发现 `unicode_fold`。这一候选虽然能把开发集提升到 4/4，却只能通过 2/3 的回归用例，因此会被拒绝。两组最终都保留首轮接纳的规则，开发集为 3/4，留出集为 2/3。

这个实验只验证给定提示和任务下的反馈路径。提示和改动都是预先设计的，三条留出用例只能检查这组标签行为。真实实验还需要报告更广泛的任务、多次运行和实际成本。最终留出集由独立评估器在版本选定后使用，可以减少根据留出结果反复调参的机会。

## 11.4.3 三项研究分别改变了什么

- **Darwin Gödel Machine（DGM，2025）**保留候选 Agent 的版本档案，从已有分支选出父版本，生成改动后用编程基准测试。论文报告 SWE-bench 得分从 20.0% 提升至 50.0%，Polyglot 从 14.2% 提升至 30.7%。这体现了特定设置下搜索与保留不同 Agent 版本的作用。论文指出，其外层搜索过程在该版本中是固定的。[Zhang 等，论文与实验](https://arxiv.org/abs/2505.22954)
- **AIDE²（2026）**让内部研究 Agent 做任务，外层通过改写这个研究 Agent 的代码来提升其研究效率。作者报告一项八天运行中有七次连续接纳的改进，并在四个留出基准上评估迁移。这些结果来自该实验的任务、基础模型和预算，后续轮次能否继续产生同样幅度的收益仍需验证。[Srikanth 等，论文与留出评估](https://arxiv.org/abs/2609.26457)
- **Dream-RSI（2026）**让基础 Agent 保持固定，改进负责分配探索预算的策略。历史发现树可用于低成本回放，筛选后的策略再进入新一轮在线探索，产生更多可回放的数据。论文在四个领域的九个任务中测试了方法，并报告部分设置下的效率提升。历史树只记录曾经发生的探索，新分支的表现仍要在真实运行中验证。[Zheng 等，论文与回放方法](https://arxiv.org/abs/2609.14858)

读这类论文时，先定位**什么产物被改动、谁负责评价、改动如何进入下一轮**。再看保留的任务、成本和多次运行结果。几轮提升足以说明闭环在特定设置里能工作。判断能否长期持续、跨任务迁移或加速改进，需要沿这些维度分别测量。

### 搜索助手怎样知道该改哪里？ {#search-evolution}

你让助手查“周六图书馆几点开门”，它答错了。检查记录时要分清三种情况。

| 看到的记录 | 下一轮只改一件事 |
|---|---|
| 从未搜到临时通知 | 查询里加入校区和日期 |
| 搜到了，摘要却删掉“本周六” | 保存证据时保留适用日期 |
| 找到常规时间就结束了 | 结束前检查是否存在例外通知 |

[SearchEvo 预印本](https://arxiv.org/abs/2612.15230)把检索工具、证据记忆、循环控制和研究计划列为可以调整的部分，把评分环境固定下来。沿用前面的练习，只允许助手在练习题上提出修改。把“普通周六”和“临时闭馆”留到最后检查，防止新规则只会记住这一次的答案。

## 11.4.4 怎样验证一轮改进

- **给基线和候选相同的机会。** 记录模型和任务版本，在同一预算下比较成功数、尝试数和成本。模型或任务带随机性时，报告多次运行的结果。
- **区分开发、回归与最终验证。** 用开发集找改进，用回归集保护已有能力，在选定版本后用未参与选择的留出任务检查迁移。反复用来筛选候选的任务属于选择集。
- **让运行边界由外部控制。** 由独立评估器保管评分规则、版本记录与停止条件。为实验限制可修改的字段、轮数和资源，并保留可恢复的父版本。
- **检查改进机制本身。** 在相同任务和预算下，让更新了改进流程的版本与固定改进流程的版本对比，观察最终任务表现和找到下一项有效改动的成本。

*上一节：[11.3 Agentic 数据飞轮](./03_data_flywheel.md)*

*延伸阅读：[第20章 Agent 评估](../chapter_20_evaluation/README.md)*
