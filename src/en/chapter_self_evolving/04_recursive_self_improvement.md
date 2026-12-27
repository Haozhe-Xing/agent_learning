# 11.4 Recursive Self-Improvement (RSI)

The previous section turned execution traces into training data. Recursive self-improvement (RSI) asks **how a change accepted in one round affects the way the next round produces improvements**.

Imagine an agent that organizes book tags. It first learns to trim whitespace. The agent uses the updated tagging rule to process hints when it generates proposals. It can now recognize a hint that previously had surrounding whitespace and propose a change for Unicode case handling. The first update changes both how the agent does its work and how it discovers the next improvement. The base model's weights can stay fixed throughout.

## 11.4.1 Find where the recursion happens

| Scenario | What survives a round | How it is used |
| --- | --- | --- |
| One-off reflection | A revised answer | The current task uses the revised answer |
| Experience accumulation | Failure records, preferences, or reusable skills | Later tasks retrieve and reuse that experience |
| Recursive self-improvement | An evaluated agent version | The new version helps propose or test the next round of changes |

Trace what each version passes forward. Suppose version 2 changes how the agent schedules work. If the updated scheduler also organizes the trials for version 3, the update participates in a recursive loop. A fixed optimizer that repeatedly scores candidates and delivers its best result follows a conventional search process. A system can both accumulate experience and improve how it generates its next version.

![The hint has spaces at both ends. In round 2, only the proposer using the updated rule recognizes unicode.](../svg/chapter_self_evolving_04_rounds.svg)

A round usually starts with a reproducible baseline. Evaluate the candidate and baseline on the same tasks with the same resource budget. Acceptance criteria can cover task success, attempts needed to find an improvement, cost, and critical regressions. If evaluation rejects a candidate, the accepted version remains the starting point. Record the parent version, the change, the scores, and the decision so you can compare versions and roll back.

## 11.4.2 Offline exercise: compare two proposal strategies

Run the same book-tagging program twice. Both runs start with the same tagging rule and use the same hints, development cases, regression cases, and final holdout. Each run has two rounds and can evaluate at most one candidate per round. Both use the accepted rule to process tags and build new candidates from that rule. The experiment varies only which rule reads the hints during proposal generation.

- The **fixed proposer** reads hints with the initial rule each round.
- The **updated proposer** reads hints with the currently accepted rule each round.

Copy the code below and run it with Python 3.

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

Both runs start at 2/4 on the development cases. Both adopt `strip_space` in round 1 and improve to 3/4. In round 2, the fixed proposer turns `" UNICODE "` into `" unicode "`, which has no matching hint. With the rule accepted in round 1, the updated proposer turns it into `"unicode"` and proposes `unicode_fold`. Applying `casefold()` turns `Straße` into `strasse` and passes the remaining case.

| Proposer | Rounds used | Candidates evaluated | Candidates accepted | Final development | Final holdout |
| --- | --- | --- | --- | --- | --- |
| Fixed | 2 | 1 | 1 | 3/4 | 2/3 |
| Updated | 2 | 2 | 2 | 4/4 | 3/3 |

**Verify rejection.** Add `("Maße-id", "maße-id")` to `regressions` to represent an identifier that needs to preserve `ß`. The updated proposer still discovers `unicode_fold` in round 2. The candidate would raise the development score to 4/4, but it passes only 2/3 regression cases, so the loop rejects it. Both runs keep the rule accepted in round 1 and finish with 3/4 on development and 2/3 on the holdout.

This experiment shows the feedback path for these hints and tasks. The hints and allowed changes are predefined, and the three holdout cases check only this set of tagging behaviors. A larger experiment needs a broader set of tasks, repeated runs, and actual costs. An independent evaluator can run the final holdout after version selection to reduce opportunities for tuning to those results.

## 11.4.3 What three research systems change

- **Darwin Gödel Machine (DGM, 2025)** keeps an archive of agent variants, chooses a parent from the archive, and evaluates modifications on coding benchmarks. The paper reports SWE-bench scores rising from 20.0% to 50.0% and Polyglot scores from 14.2% to 30.7% in its experiments. These results illustrate what searching and retaining diverse agent versions achieved in that setup. The authors note that this version used a fixed outer search procedure. [Zhang et al., paper and experiments](https://arxiv.org/abs/2505.22954)
- **AIDE² (2026)** uses an inner research agent to work on tasks and an outer loop that rewrites the inner agent's code to improve research efficiency. The authors report seven successive accepted improvements in an eight-day run and evaluate transfer on four held-out benchmarks. The results reflect the tasks, foundation models, and budget of that experiment. Whether further rounds can sustain gains of similar size remains open. [Srikanth et al., paper and held-out evaluation](https://arxiv.org/abs/2609.26457)
- **Dream-RSI (2026)** keeps the base agent fixed and improves the policy that allocates its exploration budget. The system screens policies through low-cost replay of historical discovery trees. Selected policies then guide new online exploration, which generates more data for replay. The paper tests nine tasks across four domains and reports efficiency gains in several settings. Historical trees cover explorations that already happened. Fresh runs provide evidence about unexplored branches. [Zheng et al., paper and replay method](https://arxiv.org/abs/2609.14858)

When reading an RSI paper, identify **what changes, what evaluates it, and how it enters the next round**. Then check the held-out tasks, costs, and evidence across runs. A few successful rounds can demonstrate that the loop works in a specific setup. Sustained gains, transfer to new tasks, and faster improvement each require measurements of their own.

### What should a search agent change? {#search-evolution}

The assistant gives the wrong opening time for Saturday. Before editing the agent, inspect one run.

| What the record shows | Change one thing on the next run |
|---|---|
| The search never found the special notice | Include the campus and date in the query |
| The summary dropped “this Saturday” | Store the effective date with the evidence |
| The agent stopped at the regular schedule | Check for exceptions before stopping |

The [SearchEvo preprint](https://arxiv.org/abs/2612.15230) allows changes to retrieval tools, evidence memory, loop control and research planning while keeping the evaluation environment fixed. As in our exercise, let the agent propose changes on practice items only. Hold back a normal Saturday and a temporary closure for the final check. A rule that memorizes one opening time should fail at least one of them.

## 11.4.4 How to verify a round of improvement

- **Give the baseline and candidate the same opportunity.** Record model and task versions. Measure successes, attempts, and cost under the same budget. Report repeated runs when models or tasks introduce randomness.
- **Distinguish development, regression, and final validation.** Find improvements on a development set, use regression cases to protect existing behavior, and check transfer on a final holdout after version selection. A task used repeatedly to choose candidates belongs to the selection set.
- **Keep execution controls external.** Use an independent evaluator to manage the scoring rules, version record, and stopping conditions. Bound the fields, rounds, and resources available to the experiment. Keep a recoverable parent version.
- **Test the improvement mechanism itself.** Compare the version with an updated improvement process against one with a fixed process under the same tasks and budget. Measure final task performance and the cost of discovering the next useful change.

*Previous section: [11.3 Agentic Data Flywheel](./03_data_flywheel.md)*

*Further reading: [Chapter 20: Agent Evaluation](../chapter_20_evaluation/README.md)*
