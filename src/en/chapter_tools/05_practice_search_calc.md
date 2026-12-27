# 3.5 Hands-on: Search Engine + Calculator Agent

How far away is the Moon on average? How long would light take to travel that distance in a vacuum? Can you fill in the numerator before seeing the distance?

![Look up the distance, match units, divide and cite the source](../svg/chapter_tools_05_search_calc.svg)

A local fact card stands in for web search and a recorded response function plays the model. Run the following from the repository root. No key is needed. Omit `--demo` to enter arithmetic interactively.

```bash
python3 examples/chapter03/search_calc_agent.py --demo
```

| Round | Observation returned by the app | Next decision |
|---|---|---|
| 1 | `search_web` finds 384400 km on the Moon fact card | Multiply by 1000 for meters and divide by the speed of light |
| 2 | `calculate` returns 1.282220… | Cite the card and report about 1.28 seconds one way |

We know the speed of light in a vacuum, 299792458 m/s. The calculation depends on the search result, so the calls need separate rounds. Weather requests for two cities could be independent. Setting `parallel_tool_calls=True` permits multiple requests in one reply. The loop below still executes them in sequence. Concurrency requires a scheduler in the app.

## From an expression to a number

As in Appendix F.4, read a small arithmetic language. Limit input length and tree size, then check each number, operation and math function. Try `sqrt(81) + 4`, a list and `2**1000`. Only the first should produce 13. Removing built-ins cannot make arbitrary dynamic evaluation safe. For untrusted input, also isolate the process and limit time and memory.

```python
{{#include ../../../examples/chapter03/search_calc_agent.py:arithmetic}}
```

The model proposes an expression. The application decides which operations to accept. Compare the example above with the [bounded calculator](https://github.com/Haozhe-Xing/agent_learning/blob/main/reference-agent/src/reference_agent/tools/calculator.py) in the reference agent. Both check the syntax tree, but they set different exponent limits. Run this check from the repository root with Python 3.10 or later. It needs no API key.

```bash
python -m pip install ./reference-agent
python -c "from reference_agent.tools.calculator import safe_eval; assert safe_eval('sqrt(144) + 2 ** 3') == 20"
```

## Units and sources

One kilometer is 1000 meters. Meters and kilograms each have a factor of one in their own tables, but length cannot be converted to mass. Temperature also needs an offset, so 0°C becomes 32°F. The lookup returns an empty list on a miss. A web adapter should preserve sources and distinguish an empty result from a timeout.

```python
{{#include ../../../examples/chapter03/search_calc_agent.py:tools}}
```

## Declare inputs, then check the actual arguments

Follow the [Chat Completions function format](https://developers.openai.com/api/docs/guides/function-calling/). In strict mode list all fields as required. Setting `additionalProperties: false` rules out extra keys. The host still checks names, types, bounds and units. Request 11 results and look for an error message.

```python
{{#include ../../../examples/chapter03/search_calc_agent.py:schema}}
```

## Passing the result to the next round

Save the whole assistant message and append one tool message per call. Match `id` to `tool_call_id` even when both calls use `calculate`. Arguments arrive as a JSON string. Decode it before checking the dictionary. Eight rounds is our example budget. A model could correct a bad argument on its next turn. The replay stops with a hint instead.

```python
{{#include ../../../examples/chapter03/search_calc_agent.py:loop}}
```

For a model-backed version, pass the following adapter to `SearchCalcAgent`. It converts SDK responses to the same dictionaries. Keep `recorded_reply` for the offline exercise.

```python
def model_reply(messages, tools):
    choice = client.chat.completions.create(
        model="gpt-4.1-mini", messages=messages, tools=tools,
        parallel_tool_calls=False).choices[0]
    if choice.finish_reason not in ("stop", "tool_calls"):
        raise RuntimeError(choice.finish_reason)
    return choice.message.model_dump(exclude_none=True)
```

**Check your work.** Change the card to a hypothetical 300000 km. Round two should start its expression with 300000 and report about 1.00 second. If it still says 1.28, check where the calculation gets its distance.

---

*Next section: [3.6 Paper Readings: Frontier Advances in Tool Learning](./06_paper_readings.md)*
