"""Two function-calling loops. The command line uses local data and a scripted model."""
# ANCHOR: weather
import json
from concurrent.futures import ThreadPoolExecutor

WEATHER = {"Beijing": 15, "Shanghai": 18}  # Sample temperatures in Celsius
FUNCTION = {
    "name": "get_weather",
    "description": "Look up one city's sample temperature in Celsius. Use its English name.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}
RESPONSES_TOOLS = [{"type": "function", **FUNCTION}]
CHAT_TOOLS = [{"type": "function", "function": FUNCTION}]


def get_weather(city):
    if city not in WEATHER:
        return {"error": "No sample for this city"}
    return {"city": city, "temperature_c": WEATHER[city]}


def execute(name, raw):
    if name != "get_weather":
        return {"error": "Unknown tool"}
    if not isinstance(raw, str) or len(raw) > 512:
        return {"error": "Expected a short JSON string"}
    try:
        args = json.loads(raw)
    except ValueError:
        return {"error": "Invalid JSON"}
    if not isinstance(args, dict) or set(args) != {"city"}:
        return {"error": "Supply only the city field"}
    city = args["city"]
    if not isinstance(city, str) or not city.strip():
        return {"error": "Expected a nonempty city name"}
    try:
        return get_weather(city.strip())
    except TimeoutError:
        return {"error": "Weather lookup timed out"}
# ANCHOR_END: weather


# ANCHOR: batch
MAX_CALLS = 4


def run_batch(calls, seen):
    ids = [key for key, name, raw in calls]
    if any(not isinstance(key, str) or not key.strip() for key in ids):
        raise ValueError("Missing call ID")
    if len(set(ids)) != len(ids) or seen.intersection(ids):
        raise ValueError("Repeated call ID")
    if len(seen) + len(ids) > MAX_CALLS:
        raise RuntimeError("Tool call limit reached")
    seen.update(ids)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {key: pool.submit(execute, name, raw) for key, name, raw in calls}
        return {key: json.dumps(job.result()) for key, job in jobs.items()}
# ANCHOR_END: batch


# ANCHOR: responses
def run_responses(create, question):
    history = [{"role": "user", "content": question}]
    seen = set()
    while True:
        response = create(model="gpt-6.3-astra", input=history.copy(), store=False,
                          tools=RESPONSES_TOOLS, parallel_tool_calls=True)
        if response.status != "completed":
            raise RuntimeError(f"Response status: {response.status}")
        history.extend(response.output)
        messages = [item for item in response.output if item.type == "message"]
        if any(part.type == "refusal" for msg in messages for part in msg.content):
            raise RuntimeError("Request refused")
        calls = [(item.call_id, item.name, item.arguments)
                 for item in response.output if item.type == "function_call"]
        if not calls:
            answer = "".join(part.text for msg in messages
                             if getattr(msg, "phase", None) != "commentary"
                             for part in msg.content if part.type == "output_text")
            if not answer.strip():
                raise RuntimeError("Missing answer")
            return answer
        for key, result in run_batch(calls, seen).items():
            history.append({"type": "function_call_output", "call_id": key,
                            "output": result})
# ANCHOR_END: responses


# ANCHOR: chat
def run_chat(create, question):
    messages = [{"role": "user", "content": question}]
    seen = set()
    while True:
        reply = create(model="gpt-5.6-terra", reasoning_effort="none",
                       messages=messages.copy(), tools=CHAT_TOOLS, parallel_tool_calls=True)
        choice = reply.choices[0]
        message = choice.message
        if message.refusal:
            raise RuntimeError("Request refused")
        if choice.finish_reason == "stop" and (message.content or "").strip():
            return message.content
        if choice.finish_reason != "tool_calls" or not message.tool_calls:
            raise RuntimeError(f"No usable answer: {choice.finish_reason}")
        messages.append(message)
        calls = [(call.id, call.function.name, call.function.arguments)
                 for call in message.tool_calls]
        for key, result in run_batch(calls, seen).items():
            messages.append({"role": "tool", "tool_call_id": key, "content": result})
# ANCHOR_END: chat


# Only the offline replay needs these stand-ins for SDK objects.
from types import SimpleNamespace as Item

QUESTION = ("Use get_weather to compare Beijing and Shanghai in the sample. "
            "Which is warmer and by how much? Report missing data.")
CITIES = {"call_bj": "Beijing", "call_sh": "Shanghai"}


def replay(**request):
    """Ask for both cities, then form an answer from the actual tool outputs."""
    responses = "input" in request
    history = request["input" if responses else "messages"]
    if len(history) == 1:
        calls = []
        for key, city in CITIES.items():
            args = dict(name="get_weather", arguments=json.dumps({"city": city}))
            if responses:
                calls.append(Item(type="function_call", id="fc_" + city, call_id=key, **args))
            else:
                calls.append(Item(type="function", id=key, function=Item(**args)))
        if responses:
            reasoning = Item(type="reasoning", id="rs_1", summary=[], encrypted_content="demo")
            return Item(status="completed", output=[reasoning, *calls], output_text="")
        message = Item(role="assistant", tool_calls=calls, content=None, refusal=None)
        return Item(choices=[Item(message=message, finish_reason="tool_calls")])

    results = {}
    for row in history[-len(CITIES):]:
        print(" ", json.dumps(row))
        key = row["call_id" if responses else "tool_call_id"]
        results[CITIES[key]] = json.loads(row["output" if responses else "content"])
    if any("error" in data for data in results.values()):
        answer = "Missing weather data. Cannot compare."
    else:
        delta = results["Shanghai"]["temperature_c"] - results["Beijing"]["temperature_c"]
        warmer = "Shanghai" if delta > 0 else "Beijing"
        answer = f"{warmer} is {abs(delta)} °C warmer." if delta else "Same temperature."
    if responses:
        text = Item(type="output_text", text=answer)
        final = Item(type="message", phase="final_answer", content=[text])
        return Item(status="completed", output=[final], output_text=answer)
    message = Item(role="assistant", tool_calls=None, content=answer, refusal=None)
    return Item(choices=[Item(message=message, finish_reason="stop")])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--missing", action="store_true", help="omit Shanghai's sample")
    if parser.parse_args().missing:
        del WEATHER["Shanghai"]
    for title, run in [("Responses", run_responses), ("Chat Completions", run_chat)]:
        print(title)
        print(" ", run(replay, QUESTION))
