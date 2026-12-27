# 5.4 反思与自我纠错机制

优秀的 Agent 不仅能完成任务，还能评估自己的输出质量，发现问题并自我改进。这种能力来自**反思（Reflection）机制**。

> 📄 **学术背景**：反思机制是 Agent 研究中增长最快的方向之一。其核心问题是：**LLM 能否意识到自己的错误，并自我修正？** 以下三篇论文从不同角度给出了肯定的回答，并提出了不同的反思框架：
>
> - **Reflexion**（*Reflexion: Language Agents with Verbal Reinforcement Learning*，Shinn et al., 2023）：提出了"语言强化学习"——Agent 在任务失败后不更新模型权重，而是将失败经验写成自然语言"反思笔记"，存入长期记忆。下次遇到类似任务时，这些反思笔记会被检索出来指导行为。在 HumanEval 编程任务上，Reflexion Agent 的通过率从 80% 提升到了 91%。
>
> - **Self-Refine**（*Self-Refine: Iterative Refinement with Self-Feedback*，Madaan et al., CMU, 2023）：更简洁的方案——让同一个 LLM 扮演"生成者"和"批评者"两个角色。先生成初稿，然后自我批评，再根据批评修改，如此循环直到满意。在代码生成、数学推理、对话摘要等任务上平均提升了约 20%。
>
> - **CRITIC**（*CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing*，Gou et al., 2023）：在自我批评的基础上引入**工具验证**——Agent 写完代码后运行单元测试，写完事实陈述后用搜索引擎核实。工具提供的客观反馈比纯自我批评更可靠。

![三大反思框架对比：Reflexion / Self-Refine / CRITIC](../svg/chapter_planning_04_reflection.svg)

## 基础反思循环

> **核心思想**：让 Agent 生成答案后，**再让同一个 LLM 扮演"批评者"审一遍自己的答案**，发现问题就改进。最简实现就是"生成 → 自我批评 → 改进"三段式（Self-Refine 思路），不需要额外模型，只需换一个 prompt 角色。

```python
from openai import OpenAI

client = OpenAI()

class ReflectiveAgent:
    """具备反思能力的 Agent"""
    
    def __init__(self, max_reflection_rounds: int = 3):
        self.max_rounds = max_reflection_rounds
    
    def generate(self, task: str, context: str = "") -> str:
        """生成初始答案"""
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": context or "你是一个专业助手"},
                {"role": "user", "content": task}
            ]
        )
        return response.choices[0].message.content
    
    def reflect(self, task: str, output: str, criteria: list[str]) -> dict:
        """
        反思评估：检查输出是否满足标准
        
        Returns:
            {"score": 0-10, "passed": bool, "feedback": str, "improvements": []}
        """
        criteria_text = "\n".join([f"- {c}" for c in criteria])
        
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {
                    "role": "user",
                    "content": f"""请评估以下输出是否满足要求，并给出改进建议。

【原始任务】
{task}

【生成输出】
{output}

【评估标准】
{criteria_text}

请返回JSON格式的评估：
{{
  "score": 0-10的评分,
  "passed": true/false（是否通过所有标准）,
  "feedback": "整体反馈",
  "failed_criteria": ["未满足的标准1", "未满足的标准2"],
  "improvements": ["改进建议1", "改进建议2"]
}}"""
                }
            ],
            response_format={"type": "json_object"}
        )
        
        import json
        return json.loads(response.choices[0].message.content)
    
    def revise(self, task: str, output: str, feedback: dict) -> str:
        """基于反思反馈修改输出"""
        improvements = "\n".join([f"- {i}" for i in feedback.get("improvements", [])])
        failed = "\n".join([f"- {c}" for c in feedback.get("failed_criteria", [])])
        
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {
                    "role": "user",
                    "content": f"""请改进以下输出，解决指出的问题。

【原始任务】
{task}

【当前输出】
{output}

【未满足的标准】
{failed}

【改进建议】
{improvements}

请给出改进后的版本："""
                }
            ]
        )
        return response.choices[0].message.content
    
    def run_with_reflection(self, task: str, criteria: list[str]) -> dict:
        """
        运行反思循环：生成 → 反思 → 改进 → 循环
        
        Returns:
            {"final_output": str, "rounds": int, "history": list}
        """
        history = []
        current_output = self.generate(task)
        
        print(f"\n任务：{task}")
        
        for round_num in range(self.max_rounds):
            print(f"\n=== 第 {round_num + 1} 轮反思 ===")
            
            # 评估
            evaluation = self.reflect(task, current_output, criteria)
            score = evaluation.get("score", 0)
            passed = evaluation.get("passed", False)
            
            print(f"评分：{score}/10 | 通过：{passed}")
            if evaluation.get("feedback"):
                print(f"反馈：{evaluation['feedback'][:100]}")
            
            history.append({
                "round": round_num + 1,
                "output": current_output,
                "score": score,
                "passed": passed
            })
            
            # 如果通过，停止
            if passed or score >= 8:
                print(f"✅ 输出质量满足要求，停止反思")
                break
            
            # 改进
            if round_num < self.max_rounds - 1:
                print("🔄 正在改进...")
                current_output = self.revise(task, current_output, evaluation)
        
        return {
            "final_output": current_output,
            "rounds": len(history),
            "history": history
        }


# 测试
agent = ReflectiveAgent(max_reflection_rounds=3)

result = agent.run_with_reflection(
    task="写一段Python代码，实现二分查找算法",
    criteria=[
        "代码能正确运行",
        "包含详细注释",
        "有类型注解",
        "有边界情况处理",
        "代码简洁易读"
    ]
)

print(f"\n最终输出（第{result['rounds']}轮）：")
print(result["final_output"])
```

## 自我纠错：发现并修复错误

给定一组整数，求其中偶数的平均值。没有偶数时返回 `0`。初始候选把所有数都算进了平均值。测试返回失败的输入、期望值和实际值，使修复规则能定位到奇数被计入这一问题。

下面的 Python 3.10+ 示例可离线运行。每个候选只能选择代码中预先定义的策略，测试人员提供固定的期望值。修复建议会成为下一轮的待测候选，通过开发用例和独立回归用例后才会接纳。

```python
from dataclasses import dataclass
from enum import Enum


class Strategy(Enum):
    ALL_VALUES = "all values"
    EVEN_VALUES = "even values"


@dataclass(frozen=True)
class Feedback:
    values: tuple[int, ...]
    expected: float
    actual: float


def average(values: tuple[int, ...], strategy: Strategy) -> float:
    selected = values
    if strategy is Strategy.EVEN_VALUES:
        selected = tuple(value for value in values if value % 2 == 0)
    return sum(selected) / len(selected) if selected else 0.0


def first_failure(strategy: Strategy, cases) -> Feedback | None:
    for values, expected in cases:
        actual = average(values, strategy)
        if actual != expected:
            return Feedback(values, expected, actual)
    return None


def propose_repair(strategy: Strategy, feedback: Feedback) -> Strategy:
    if strategy is Strategy.ALL_VALUES and any(value % 2 for value in feedback.values):
        return Strategy.EVEN_VALUES
    return strategy


DEVELOPMENT = (((2, 3, 6), 4.0), ((3, 5), 0.0), ((), 0.0))
REGRESSION = (((-6, -2, 3), -4.0), ((0, 1), 0.0))


def reflect(initial: Strategy, max_checks: int = 2) -> Strategy | None:
    candidate = initial
    for check in range(1, max_checks + 1):
        feedback = first_failure(candidate, DEVELOPMENT)
        if feedback is None:
            regression = first_failure(candidate, REGRESSION)
            if regression is None:
                print(f"Check {check}: {candidate.value} passed both test sets")
                return candidate
            print(f"Check {check}: regression failed: {regression}")
            return None

        print(f"Check {check}: {candidate.value} failed: {feedback}")
        if check == max_checks:
            break
        repaired = propose_repair(candidate, feedback)
        if repaired is candidate:
            break
        candidate = repaired

    return None


if __name__ == "__main__":
    accepted = reflect(Strategy.ALL_VALUES)
    assert accepted is Strategy.EVEN_VALUES

    unverified = reflect(Strategy.ALL_VALUES, max_checks=1)
    assert unverified is None
```

第一次检查时，`(2, 3, 6)` 的期望值是 `4.0`，初始策略得到约 `3.67`。修复规则从这条反馈识别出输入包含奇数，改用 `EVEN_VALUES`。第二次检查使用修复后的策略，并验证负偶数和 `0` 的边界用例。

第二次调用只给一次检查的预算。初始策略失败后没有剩余机会验证修复，因此返回 `None`。还可以把 `average` 的过滤条件临时改成 `value >= 0 and value % 2 == 0`，模拟遗漏负偶数的错误。开发用例仍能通过，但 `(-6, -2, 3)` 会触发回归失败，示例中的接纳断言也随之失败。

---

## 小结

反思机制的价值：
- **质量检查**：用明确的标准检查当前候选，发现测试覆盖的问题。
- **自动纠错**：把失败的输入、期望值和实际值交给修复规则，再验证改动。
- **迭代改进**：通过检查后才接纳候选。无法修复或达到预算上限时结束。
- **适用场景**：代码生成、内容写作、复杂分析

> 📖 **想深入了解反思与自我纠错的学术前沿？** 请阅读 [5.7 论文解读：规划与推理前沿研究](./06_paper_readings.md)，涵盖 Reflexion、Self-Refine、CRITIC 等论文的深度解读，以及自我纠错的边界与局限。
>
> 💡 **实践建议**：在实际 Agent 中实现反思时，**永远要设置最大迭代次数**（通常 2-3 轮就足够了），并优先使用有工具反馈的反思方式（如运行测试、查询数据库）。纯自我批评适合主观任务（如写作风格改进），而需要客观正确性的任务（如代码、数据分析）必须有外部验证。

---

*下一节：[5.5 实战：自动化研究助手 Agent](./05_practice_research_agent.md)*
