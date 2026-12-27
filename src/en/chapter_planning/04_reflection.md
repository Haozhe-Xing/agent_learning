# 5.4 Reflection and Self-Correction Mechanisms

An excellent Agent not only completes tasks but also evaluates the quality of its own output, identifies problems, and self-improves. This capability comes from the **Reflection mechanism**.

> 📄 **Academic Background**: Reflection mechanisms are one of the fastest-growing directions in Agent research. The core question is: **Can LLMs recognize their own mistakes and self-correct?** The following three papers answer this affirmatively from different angles, each proposing a different reflection framework:
>
> - **Reflexion** (*Reflexion: Language Agents with Verbal Reinforcement Learning*, Shinn et al., 2023): Proposes "verbal reinforcement learning" — after a task failure, the Agent doesn't update model weights but instead writes the failure experience as natural language "reflection notes" stored in long-term memory. The next time a similar task is encountered, these notes are retrieved to guide behavior. On the HumanEval coding task, the Reflexion Agent's pass rate improved from 80% to 91%.
>
> - **Self-Refine** (*Self-Refine: Iterative Refinement with Self-Feedback*, Madaan et al., CMU, 2023): A simpler approach — having the same LLM play both the "generator" and "critic" roles. First generate a draft, then self-critique, then revise based on the critique, repeating until satisfied. Average improvement of ~20% across code generation, mathematical reasoning, dialogue summarization, and other tasks.
>
> - **CRITIC** (*CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing*, Gou et al., 2023): Introduces **tool verification** on top of self-critique — after writing code, the Agent runs unit tests; after writing factual statements, it verifies them with a search engine. Objective feedback from tools is more reliable than pure self-critique.

![Comparison of Three Reflection Frameworks: Reflexion / Self-Refine / CRITIC](../svg/chapter_planning_04_reflection.svg)

## Basic Reflection Loop

```python
from openai import OpenAI

client = OpenAI()

class ReflectiveAgent:
    """An Agent with reflection capabilities"""
    
    def __init__(self, max_reflection_rounds: int = 3):
        self.max_rounds = max_reflection_rounds
    
    def generate(self, task: str, context: str = "") -> str:
        """Generate an initial answer"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": context or "You are a professional assistant"},
                {"role": "user", "content": task}
            ]
        )
        return response.choices[0].message.content
    
    def reflect(self, task: str, output: str, criteria: list[str]) -> dict:
        """
        Reflective evaluation: check whether the output meets the criteria.
        
        Returns:
            {"score": 0-10, "passed": bool, "feedback": str, "improvements": []}
        """
        criteria_text = "\n".join([f"- {c}" for c in criteria])
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": f"""Please evaluate whether the following output meets the requirements and provide improvement suggestions.

[Original Task]
{task}

[Generated Output]
{output}

[Evaluation Criteria]
{criteria_text}

Return a JSON evaluation:
{{
  "score": score from 0-10,
  "passed": true/false (whether all criteria are met),
  "feedback": "overall feedback",
  "failed_criteria": ["unmet criterion 1", "unmet criterion 2"],
  "improvements": ["improvement suggestion 1", "improvement suggestion 2"]
}}"""
                }
            ],
            response_format={"type": "json_object"}
        )
        
        import json
        return json.loads(response.choices[0].message.content)
    
    def revise(self, task: str, output: str, feedback: dict) -> str:
        """Revise the output based on reflection feedback"""
        improvements = "\n".join([f"- {i}" for i in feedback.get("improvements", [])])
        failed = "\n".join([f"- {c}" for c in feedback.get("failed_criteria", [])])
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": f"""Please improve the following output to address the identified issues.

[Original Task]
{task}

[Current Output]
{output}

[Unmet Criteria]
{failed}

[Improvement Suggestions]
{improvements}

Please provide the improved version:"""
                }
            ]
        )
        return response.choices[0].message.content
    
    def run_with_reflection(self, task: str, criteria: list[str]) -> dict:
        """
        Run the reflection loop: generate → reflect → improve → repeat.
        
        Returns:
            {"final_output": str, "rounds": int, "history": list}
        """
        history = []
        current_output = self.generate(task)
        
        print(f"\nTask: {task}")
        
        for round_num in range(self.max_rounds):
            print(f"\n=== Reflection Round {round_num + 1} ===")
            
            # Evaluate
            evaluation = self.reflect(task, current_output, criteria)
            score = evaluation.get("score", 0)
            passed = evaluation.get("passed", False)
            
            print(f"Score: {score}/10 | Passed: {passed}")
            if evaluation.get("feedback"):
                print(f"Feedback: {evaluation['feedback'][:100]}")
            
            history.append({
                "round": round_num + 1,
                "output": current_output,
                "score": score,
                "passed": passed
            })
            
            # Stop if passed
            if passed or score >= 8:
                print(f"✅ Output quality meets requirements, stopping reflection")
                break
            
            # Improve
            if round_num < self.max_rounds - 1:
                print("🔄 Improving...")
                current_output = self.revise(task, current_output, evaluation)
        
        return {
            "final_output": current_output,
            "rounds": len(history),
            "history": history
        }


# Test
agent = ReflectiveAgent(max_reflection_rounds=3)

result = agent.run_with_reflection(
    task="Write Python code implementing a binary search algorithm",
    criteria=[
        "Code runs correctly",
        "Includes detailed comments",
        "Has type annotations",
        "Handles edge cases",
        "Code is concise and readable"
    ]
)

print(f"\nFinal output (round {result['rounds']}):")
print(result["final_output"])
```

## Self-Correction: Detecting and Fixing Errors

Given a sequence of integers, compute the average of the even values. Return `0` when there are no even values. The initial candidate averages every value. A failed test reports the input, expected result, and actual result, giving the repair rule the evidence it needs to identify that odd values are included.

This Python 3.10+ example runs offline. A candidate can choose only from the predefined strategies. The expected values come from the tests. The loop makes the proposed repair its next candidate and accepts it after it passes the development cases and an independent regression set.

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

On the first check, `(2, 3, 6)` should produce `4.0`. The initial strategy produces about `3.67`. The repair rule uses the failing input to find an odd value and switches to `EVEN_VALUES`. The second check evaluates the repaired strategy, including regression cases for negative even numbers and `0`.

The second call allows one check. After the initial failure, the budget leaves no check for the repaired candidate, so the function returns `None`. To inspect the rejection path, temporarily change the filter in `average` to `value >= 0 and value % 2 == 0`. Development cases still pass. The regression case `(-6, -2, 3)` catches the missing negative evens, and the example's acceptance assertion fails.

---

## Summary

The value of reflection mechanisms:
- **Quality checks** evaluate the current candidate against explicit criteria and detect failures the tests cover.
- **Automatic error correction** uses the failing input, expected result, and actual result to propose a repair and verify it.
- **Iterative improvement** accepts a candidate after verification and stops when the budget runs out or the repair rule has no new candidate.
- **Use cases**: code generation, content writing, complex analysis

> 📖 **Want to dive deeper into the academic frontiers of reflection and self-correction?** Read [5.7 Paper Readings: Frontiers in Planning and Reasoning](./06_paper_readings.md), covering in-depth analyses of Reflexion, Self-Refine, CRITIC, and more, as well as the boundaries and limitations of self-correction.
>
> 💡 **Practical advice**: When implementing reflection in real Agents, **always set a maximum iteration count** (usually 2–3 rounds is sufficient), and prioritize reflection with tool feedback (e.g., running tests, querying databases). Pure self-critique is suitable for subjective tasks (like improving writing style), while tasks requiring objective correctness (like code or data analysis) must have external validation.

---

*Next: [5.5 Practice: Automated Research Assistant Agent](./05_practice_research_agent.md)*
