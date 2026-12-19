# 18.5 Practice: Multi-Agent Software Development Team

The developer has written three versions of a module. On the third attempt, `add(2, 3)` still returns `-1`. Should the workflow stop? Should it prepare the files for delivery?

**Stop, but do not deliver.** The attempt limit determines whether to retry. The test result determines whether to deliver. In this offline LangGraph project, the graph makes those decisions separately.

## Run the passing case

Start at the repository root with Python 3.10 or later. These commands use macOS or Linux; in Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The initial installation downloads dependencies. Running the example requires no API key or model service.

```bash
cd examples/dev_team
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python dev_team.py
```

Expect `attempts=1 passed=True phase=docs` on the first line, followed by a workspace path and the pytest result (`2 passed`). Open that directory and check what each file tells you:

- `app.py` and `app_test.py` contain the implementation and its tests. Their presence alone does not mean the tests passed.
- The DevOps and documentation nodes write `Dockerfile` and `README.md` respectively after the tests pass. Here, “delivery” means writing those two files. Nothing builds an image or deploys a service.

Each run uses a fresh temporary directory by default. If you supply a `workspace_dir`, use an empty directory so files from a previous success cannot be mistaken for new output.

## Trace a decision through the state

The product manager specifies integer addition and multiplication. The architect defines the module interface. On each attempt, the developer node uses `DeterministicDeveloper` to write a fixed implementation and tests, incrementing `iteration` once. The tester runs pytest in a subprocess in that directory, saves the output in `test_output`, and sets `test_passed` to true only for exit code zero. The six roles pass work through `DevState`. A separate node records failure.

| Test result | Attempts used (three total, including the first) | Route | Next step |
| --- | --- | --- | --- |
| Pass | 1, 2, or 3 | `deliver` | DevOps → documentation → end |
| Fail | 1 or 2 | `fix` | Go back to the developer, rewrite, and test again |
| Fail | 3 | `fail` | Set the phase to `failed`, keep the last test output, and stop |

Routing on `passed or hit_cap` would deliver a broken third attempt. Checking the limit first and failing immediately would reject a fix that worked on the last try. Compare the order of the checks and the edges in the [runnable source](https://github.com/Haozhe-Xing/agent_learning/blob/main/examples/dev_team/dev_team.py):

```python
{{#include ../../../examples/dev_team/dev_team.py:delivery_gate}}
```

Why not run testing, DevOps, and documentation in parallel? The latter two could prepare a failed version for delivery before the test result arrives. Even if you ran just those two in parallel after a pass, both would write to the same scalar field, `current_phase`, in the same step. Sequential edges give each step a single phase.

## Make the last attempt decide

Predict which files will exist in each of the two cases below, then run this command in the same directory:

```bash
python -m pytest -q -k last_attempt
```

In the [regression tests](https://github.com/Haozhe-Xing/agent_learning/blob/main/examples/dev_team/tests/test_dev_team.py), `ScriptedDeveloper` replaces `a + b` with `a - b` in the implementation without changing the tests. Both cases use all three attempts. Only the third implementation differs.

| Parameter | Three test runs | Final phase | Delivery files |
| --- | --- | --- | --- |
| `bad_attempts=3` | Fail, fail, fail | `failed` | Neither file exists; `test_output` names `test_add` |
| `bad_attempts=2` | Fail, fail, pass | `docs` | Both files exist and match the contents recorded in state |

Expect `2 passed` again. This time, two **workflow regression tests** passed. The first actually requires the inner addition test to fail and the graph to withhold delivery. Run `python -m pytest -q` for the full suite.

## What remains unproven?

The experiment checks orchestration. The developer changes code on a schedule, not by diagnosing failures. Changing the requirement text will not produce a different application. The same developer supplies both implementation and tests, so a pass does not establish full requirements coverage. If both mistook addition for subtraction, you would need an independent acceptance check such as `add(2, 3) == 5` that the developer cannot rewrite.

Only run the trusted fixtures supplied here. A subprocess is not a sandbox. Do not use it to execute untrusted code from a model or an external source.

Next: [18.6 Paper Reading: Frontiers in Multi-Agent Systems](./06_paper_readings.md)
