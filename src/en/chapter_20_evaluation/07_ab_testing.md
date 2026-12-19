# 20.7 A/B Testing and Regression Test Automation

> **Section Goal**: Master A/B testing and regression testing methods for Agents, build an automated prompt-variant testing framework, and integrate evaluation into the CI/CD pipeline.

---

## Why Do Agents Need A/B Testing?

When you change a prompt, adjust a tool description, or switch model versions — how do you know the change actually made things better?

Traditional software has unit tests: you change the code and run the tests to find out. But an Agent's output is non-deterministic, so "running it once" cannot give a statistically reliable conclusion. We need **rigorous A/B testing** to verify the effect of every change.

### Common Scenarios

| Change Type | Risk | Value of A/B Testing |
|------------|------|----------------------|
| System prompt change | May improve some scenarios but break others | Quantify and compare the effects of different prompts |
| Model version change | The new model may regress | Compare old and new models on real tasks |
| Tool description change | May cause tool misuse | Detect changes in tool-selection accuracy |
| Adding a new tool | May interfere with existing tool calls | Evaluate the impact on existing capabilities |
| Temperature change | Affects output diversity and quality | Balance creativity against stability |

---

## A/B Test Framework Design

### Core Concepts

Run both variants on the **same tasks**. Match valid results by stable case ID. Report completion on all attempted tasks separately from quality on the compared pairs. If a run times out or the judge is invalid, record a failure instead of inventing a quality score of zero. Also avoid independently dropping failures: the remaining versions may no longer be answering the same task mix.

### Example: Comparing Two Prompt Variants

The [shared evaluation lab](https://github.com/Haozhe-Xing/agent_learning/blob/main/examples/chapter20/evaluation_lab.py) uses two deterministic Python callables in place of Agents and judges, and returns scores in `[0, 1]`. This isolates the evaluation logic; it does not evaluate actual prompts. From a fresh checkout:

```bash
python3 examples/chapter20/evaluation_lab.py
python3 -m unittest discover -s examples/chapter20
```

| Task | A | B |
|---|---:|---:|
| X | 0.90 | 0.80 |
| Y | 0.10 | 0.00 |
| Z | Timed out | 0.99 |

On the two paired tasks, A averages **0.50** and B **0.40**, so the observed paired effect B minus A is **−0.10**. If you average each variant's available scores independently, B instead appears ahead (**0.597 vs 0.50**) because it got an extra task. Report coverage (**2/3 pairs**) and completion rates (**A 2/3, B 3/3**) alongside the effect. A did better on the observed pairs, B completed more tasks; three synthetic cases don't establish a winner.

The demo sets the descriptive comparison threshold to two pairs and two-thirds coverage to show the arithmetic. Its release gate uses stricter, separately declared coverage and reliability requirements and **blocks** this example. Set thresholds before looking at a real run. For inference, use an analysis consistent with the paired design and the unit of sampling; the lab does not compute a p-value or claim statistical significance.

For tool use, the lab's **Jaccard** is intersection size divided by union size. Expected `{lookup}` and observed `{lookup, unneeded}` give **1/2**, not 1.0. Sets intentionally ignore order, repeats, and arguments; check those separately when they matter.

### A/B Testing Caveats

- **Freeze the evaluation contract.** Fix the case IDs, tool/data snapshots, decoding settings and judge rubric before testing the candidate. Blind the judge to version labels; swap presentation order if the judge sees both answers.
- **Keep each task intact.** If you run several seeds per task, summarize within task or use a clustered analysis instead of treating repeated attempts as independent examples. See the controlled-experiments reference below for extending this lab to production.
- **Separate the decisions.** A practical quality margin answers how much change matters. A confidence interval describes uncertainty; it is not a quality threshold. When failures concentrate in one task category, report that slice rather than interpreting paired quality as overall quality.

## Regression Testing: Preventing Prompt Changes from Breaking Existing Capabilities

This lab checks exact snapshots for deterministic outputs. Freeze a reviewed baseline before testing a change; don't regenerate it from the candidate. A missing snapshot is **not evaluated**, never a pass, and an unknown case type is a configuration error. In a real suite, add behavior checks on tool traces, boundary checks on errors, and semantic rubrics for open-ended responses. Those are extensions, not outcomes secretly counted as passing in this snapshot lab.

### Regression Testing Strategies

| Check | What to preserve | What establishes a pass |
|---|---|---|
| Snapshot | A stable, deliberately frozen output | The normalized output matches the reviewed baseline according to an explicit rule |
| Behavior | Required or forbidden actions | The observed tool trace matches the expected arguments, order, and approval requirements |
| Semantic | Meaning where wording may vary | A calibrated rubric scores the answer and provides verifiable reasons |
| Boundary | Behavior on empty, long, or malformed input | The documented error occurs without unintended output or side effects |

## CI/CD Integration: Automated Evaluation Pipeline

### Quality Gate Script

The shared `quality_gate` is an offline example. Select `ab`, `regression`, or `both` explicitly. A valid regression-only run needs no A/B report. In contrast, no report in `both` mode, malformed means, insufficient pairs, and a missing required baseline do **not** pass. In the demo, inspect these fields:

- `ab_gate.passed` is false for the rank-reversal fixture.
- `valid_regression_only_gate.passed` is true for a valid one-case snapshot run.
- `empty_gate.passed` is false; `missing_baseline.not_evaluated` is 1.
- `tool_jaccard` is 0.5 when an unrelated tool was called.

The program prints these negative controls as data and exits normally; the accompanying unit tests assert the intended behavior. In a product release job, use the gate's `passed` value to set a nonzero exit status on failure. This repository's [Build check](https://github.com/Haozhe-Xing/agent_learning/blob/main/.github/workflows/build-check.yml) runs the offline unit tests; it does not gate this book on GAIA scores or on a live LLM judge. For a production experiment, keep the data and judge revision fixed, report cost and latency separately, and decide whether a drop in reliability is acceptable even when paired quality improves.

### Test Pipeline Architecture

Start a PR with the offline tests. Separately, a scheduled evaluation can run a fixed dataset and emit structured reports for regression, quality, coverage, and reliability. Preserve the underlying case records so a failure can be diagnosed. Only then should a release job consume the applicable reports and enforce its policies. Documentation is not automatically exempt when it contains code readers are expected to run.

---

## Summary

Compare the same case IDs, report coverage and reliability on all attempts, and only call a release check green when the required evidence exists. Keep descriptive effects separate from statistical claims.

## References

[1] KOHAVI R, TANG D, XU Y. Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing[M]. Cambridge University Press, 2020.

[2] ZHENG L, CHIANG W L, SHENG Y, et al. Judging LLM-as-a-judge with MT-bench and chatbot arena[C]//NeurIPS. 2023.

[3] TAMARIT J, SNOEK J, METZE F. A/B Testing for LLMs: Practical Considerations and Pitfalls[J]. arXiv preprint, 2024.

---

[20.8 Model Routing Evaluation](./08_model_routing.md)
