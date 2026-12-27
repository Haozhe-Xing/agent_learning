# 3.2 Function Calling Mechanism Explained

Which city is warmer, Beijing or Shanghai? The model might ask for `get_weather` twice. If Shanghai’s lookup finishes first, how do you know which request the result belongs to?

**Follow the call ID.** The function name tells your code what to run. The call ID tells it where to send each result. We’ll start with one call and then query two cities using [both APIs from Section 2.4](../chapter_llm/04_api_basics.md).

![Shanghai returns first. The app matches call_sh to 18 °C and call_bj to Beijing’s 15 °C.](../svg/chapter_tools_02_function_calling_flow.svg)

## Five steps in a function call {#the-complete-function-calling-flow}

1. Describe the function’s name, purpose and parameters.
2. Send the question and the available tools to the model.
3. The model can answer directly or ask for one or more calls.
4. The application checks permissions and arguments, then runs the allowed functions.
5. Send each result back to the model. It may answer or ask for another tool.

![Function Calling flow](../svg/chapter_tools_02_function_calling.svg)

> The animation sketches two rounds. Email delivery is simulated and would require separate confirmation. In this Chat Completions exchange, find the matching call IDs.

```json
[{"role":"assistant","tool_calls":[{"id":"w1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Guangzhou\"}"}}]},
 {"role":"tool","tool_call_id":"w1","content":"25 C, light rain"}]
```
>
> <a href="../animations/function_calling.html" target="_blank" style="display:inline-block;padding:8px 16px;background:#9C27B0;color:white;border-radius:6px;text-decoration:none;font-weight:bold;">▶ Open Function Calling Interactive Animation</a>

![Complete Function Calling flow](../svg/chapter_tools_02_fc_flow.svg)

## Run it twice, once without Shanghai

Run these commands from the repository root. The script uses only the Python standard library. The `replay` function plays the part of the model and `get_weather` reads local sample data. Both commands stay offline even if you have an API key.

```bash
python3 examples/chapter03/weather_tools.py
python3 examples/chapter03/weather_tools.py --missing
```

With Beijing at 15°C and Shanghai at 18°C, both loops report `Shanghai is 3 °C warmer.` Now follow `call_bj` and `call_sh` in the second run. Beijing’s result is still there. Shanghai’s result reads `{"error": "No sample for this city"}`. We can’t compare the cities, and there’s no reason to assume the missing temperature was 0°C.

| Follow the Shanghai request | Responses API | Chat Completions |
|---|---|---|
| Name in the tool definition | `tools[0]["name"]` | `tools[0]["function"]["name"]` |
| Arguments to parse | `item.arguments` | `call.function.arguments` |
| ID to match | `item.call_id` is `call_sh` | `call.id` is `call_sh` |
| How to reply | `type="function_call_output"`, `call_id="call_sh"` | `role="tool"`, `tool_call_id="call_sh"` |
| Where the result goes | `output` | `content` |

### One weather function for both APIs

The following code comes directly from `examples/chapter03/weather_tools.py`. Look at where `FUNCTION` goes in each tool list. Responses puts the name, description and parameters at the top level. Chat Completions wraps them in `function`. Both pass `arguments` as a JSON string, so the application decodes it first.

```python
{{#include ../../../examples/chapter03/weather_tools.py:weather}}
```

[Strict mode](https://developers.openai.com/api/docs/guides/function-calling#strict-mode) constrains the shape of the arguments. We set `strict` explicitly, disallow extra fields in every object and list every property in `required`. The input `{"city":"London"}` satisfies that schema. Do we have any data for London? The application still decides which tools to run and how to report a missing city.

### Who runs the calls concurrently?

Setting `parallel_tool_calls=True` lets the model ask for several calls in one turn. The thread pool runs the two lookups concurrently. We submit all the jobs before reading their results. Shanghai keeps its ID, `call_sh`, even if it finishes first.

```python
{{#include ../../../examples/chapter03/weather_tools.py:batch}}
```

The example allows two workers and four function calls across the entire task. Two cities use two calls. A missing or repeated ID or an oversized batch stops the program before it runs any job in that batch. Local dictionary lookups hardly need threads. We use them here to show how to match independent requests. For remote services, set a timeout on each request and an overall task deadline.

### Continuing a Responses conversation

The model might say “Let me check” and request two calls in the same turn. There’s text in `output_text`, but we still have work to do. Check the status, preserve the entire turn with `history.extend(response.output)`, then select the `function_call` items to execute.

```python
{{#include ../../../examples/chapter03/weather_tools.py:responses}}
```

Find both IDs in the simulated request for Shanghai.

```json
{
  "type": "function_call",
  "id": "fc_Shanghai",
  "call_id": "call_sh",
  "name": "get_weather",
  "arguments": "{\"city\": \"Shanghai\"}"
}
```

The output item’s `id` is `fc_Shanghai`. The `function_call_output` needs the `call_id`, which is `call_sh`. Append one result per call and check the next response for more requests.

We keep our own history with `store=False`. If the model returns `reasoning` items, keep them in order with their encrypted content intact. Keep the assistant messages’ `phase` values too. An update marked `commentary` belongs in the history, so we skip it only when assembling the final answer. See OpenAI’s [function calling guide](https://developers.openai.com/api/docs/guides/function-calling) and [guide to preserving reasoning items](https://developers.openai.com/api/docs/guides/reasoning).

### The same lookups with Chat Completions

Here the assistant message contains the requests in `tool_calls`. Append the whole assistant message first, then one tool message for each `call.id` using the corresponding `tool_call_id`. Saving just `message.content` would lose the requests.

```python
{{#include ../../../examples/chapter03/weather_tools.py:chat}}
```

Both loops take a function named `create`. The script passes `replay` to keep everything offline. To use the SDK, start with the `client` from [Section 2.4](../chapter_llm/04_api_basics.md), work from the repository root and choose one of the following calls. Uncommenting a line sends real model requests and may incur charges. The temperatures still come from local samples and the results go to the model.

```python
from examples.chapter03.weather_tools import QUESTION, run_chat, run_responses

# print(run_responses(client.responses.create, QUESTION))
# print(run_chat(client.chat.completions.create, QUESTION))
```

A live model might request the two cities in separate turns and use different IDs and wording. The two models here follow the [official function calling examples](https://developers.openai.com/api/docs/guides/function-calling). Before switching models, check which endpoint supports tool calls and which reasoning settings it accepts.

## When to continue and when to stop

| Situation | What the application does |
|---|---|
| Two independent cities | Run the lookups together and collect both results before continuing. |
| Check the weather, then possibly send an email | Use separate turns. `parallel_tool_calls=False` limits a turn to one call. The app must still check the weather and confirm permission to send. |
| Missing city, invalid arguments or a timeout | Return a short error for that call and keep the other results. |
| Refusal, truncated response or invalid call ID | Stop and report why. Avoid acting on an incomplete or ambiguous request. |

The default `tool_choice="auto"` lets the model decide whether to call a tool. `"none"` disables tools and `"required"` requests at least one call. If only the first lookup is mandatory, switch back to `"auto"` so the model can finish. To force a specific function, use `{"type":"function","name":"get_weather"}` in Responses or `{"type":"function","function":{"name":"get_weather"}}` in Chat Completions.

## Check your work

Change Beijing’s temperature in `WEATHER` to 19 and rerun the first command. Both loops should now say Beijing is 1°C warmer. Restore 15 and run the tests from the repository root.

```bash
python3 -m unittest examples.chapter03.test_weather_tools
```

One test makes the Beijing lookup wait until Shanghai starts returning its result. Open `test_out_of_order_workers_keep_their_ids` to see how it checks the IDs.

### Optional schema generation with Pydantic

If your project already uses Pydantic v2, you can generate the parameters for the same tool. This is optional. The offline script above uses the handwritten version.

```python
from pydantic import BaseModel, ConfigDict, Field


class WeatherInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str = Field(description="English city name")


parameters = WeatherInput.model_json_schema()
print(parameters)
```

Use `parameters` as the value of `FUNCTION["parameters"]` before creating the two tool lists. Check that `city` is required and `additionalProperties` is false.

---

## How function calling fits with MCP

Here the model requests a function call and the app runs `get_weather` locally. If an MCP server supplies the weather data, the app could use [MCP’s tool protocol](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) to discover the tool with `tools/list` and request the lookup with `tools/call`.

There are now two IDs to track. The MCP client matches the server’s reply using the JSON-RPC `id`. The application returns the result to the model using the original model call ID. See [Section 19.1](../chapter_19_protocol/01_mcp_protocol.md).

---

## Summary

Pick one call ID and track it through three places. What did the model request? What did your code return? Can you find both the request and its matching result in the next turn? [Section 3.5](./05_practice_search_calc.md) uses this pattern for a calculation that depends on an earlier search.

---

*Next section: [3.3 Designing and Implementing Custom Tools](./03_custom_tools.md)*
