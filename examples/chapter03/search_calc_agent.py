"""Offline tool calls. Run with --demo or enter arithmetic at the prompt."""
# ANCHOR: arithmetic
import ast
import math
import operator

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}
FUNCS = {name: getattr(math, name) for name in
         "sqrt sin cos tan asin acos atan log log2 log10 exp ceil floor".split()}
FUNCS.update(abs=abs, round=round, factorial=math.factorial)


def bounded(x):
    if type(x) not in (int, float) or not abs(x) <= 10**15:
        raise ValueError("Expected a finite number of magnitude <= 10^15")
    return x


def calculate(expression):
    if not isinstance(expression, str) or not 0 < len(expression) <= 160:
        raise ValueError("Use 1 to 160 characters")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Too many operations")

    def visit(node):
        if isinstance(node, ast.Constant):
            return bounded(node.value)
        if isinstance(node, ast.Name) and node.id in ("pi", "e"):
            return getattr(math, node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = visit(node.operand)
            return -x if isinstance(node.op, ast.USub) else x
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 12:
                raise ValueError("Exponent out of range")
            return bounded(OPS[type(node.op)](a, b))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCS and len(node.args) == 1 and not node.keywords):
            x = visit(node.args[0])
            if node.func.id == "factorial" and (type(x) is not int or not 0 <= x <= 17):
                raise ValueError("Use factorial on integers from 0 to 17")
            return bounded(FUNCS[node.func.id](x))
        raise ValueError("Unsupported expression")

    return visit(tree.body)
# ANCHOR_END: arithmetic


# ANCHOR: tools
SCALES = [
    dict(m=1, km=1000, cm=.01, mm=.001, inch=.0254, foot=.3048, mile=1609.344, yard=.9144),
    dict(kg=1, g=.001, mg=.000001, pound=.45359237, ounce=.028349523125, ton=1000),
    dict(m2=1, km2=1000000, cm2=.0001, acre=4046.8564224, hectare=10000),
]
TEMPS = {"°c": "celsius", "°f": "fahrenheit", "k": "kelvin"}


def unit_converter(value, from_unit, to_unit):
    bounded(value)
    a, b = (TEMPS.get(u.lower(), u.lower()) for u in (from_unit, to_unit))
    for scale in SCALES:
        if a in scale and b in scale:
            return value * scale[a] / scale[b]
    if a in TEMPS.values() and b in TEMPS.values():
        c = {"celsius": value, "fahrenheit": (value - 32) * 5 / 9,
             "kelvin": value - 273.15}[a]
        if c < -273.15:
            raise ValueError("Below absolute zero")
        return {"celsius": c, "fahrenheit": c * 9 / 5 + 32, "kelvin": c + 273.15}[b]
    raise ValueError("Unknown or incompatible units")


def search_web(query, num_results):
    # A recorded search result replaces the network in this exercise.
    rows = [{"source": "Moon fact card", "distance_km": 384400}]
    return rows[:num_results] if any(k in query.lower() for k in ("moon", "月")) else []
# ANCHOR_END: tools


# ANCHOR: schema
import json

REGISTRY = {fn.__name__: fn for fn in (search_web, calculate, unit_converter)}
PROPERTIES = {
    "search_web": {"query": {"type": "string", "description": "e.g. Earth Moon distance"},
                   "num_results": {"type": "integer", "minimum": 1, "maximum": 10}},
    "calculate": {"expression": {"type": "string", "description": "e.g. sqrt(81) + 4"}},
    "unit_converter": {"value": {"type": "number"}, "from_unit": {"type": "string"},
                       "to_unit": {"type": "string"}},
}
DESCRIPTIONS = {
    "search_web": "Look up Moon facts. Use calculate for arithmetic.",
    "calculate": "Evaluate a short arithmetic expression. Use unit_converter for units.",
    "unit_converter": "Convert length, mass, area or temperature. Excludes currencies.",
}
TOOLS = [{"type": "function", "function": {
    "name": name, "description": DESCRIPTIONS[name], "strict": True,
    "parameters": {"type": "object", "properties": props,
                   "required": list(props), "additionalProperties": False},
}} for name, props in PROPERTIES.items()]


def execute(call):
    if not isinstance(call.get("id"), str) or not call["id"]:
        raise ValueError("Missing call ID")
    try:
        fn = call["function"]
        name, raw = fn["name"], fn["arguments"]
        if call["type"] != "function" or name not in REGISTRY or len(raw) > 2048:
            raise ValueError("Invalid call")
        args = json.loads(raw)
        props = PROPERTIES[name]
        if not isinstance(args, dict) or args.keys() != props.keys():
            raise ValueError("Check the required fields")
        for key, spec in props.items():
            x = args[key]
            if spec["type"] == "string" and (not isinstance(x, str) or not x.strip()):
                raise ValueError("Expected nonempty text")
            if spec["type"] == "integer" and (type(x) is not int or not 1 <= x <= 10):
                raise ValueError("Request 1 to 10 results")
            if spec["type"] == "number":
                bounded(x)
        payload = {"result": REGISTRY[name](**args)}
    except (KeyError, ValueError, TypeError, SyntaxError, ArithmeticError, RecursionError) as exc:
        payload = {"error": str(exc)}
    return {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(payload)}
# ANCHOR_END: schema


# ANCHOR: loop
class SearchCalcAgent:
    MAX_STEPS = 8

    def __init__(self, respond):
        self.respond = respond
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content":
                          "Look up facts before calculating. Cite the source. Report missing data."}]

    def chat(self, question):
        self.messages.append({"role": "user", "content": question})
        for _ in range(self.MAX_STEPS):
            reply = self.respond(self.messages, TOOLS)
            self.messages.append(reply)
            calls = reply.get("tool_calls") or []
            if not calls:
                if not reply.get("content"):
                    raise ValueError("Missing answer")
                return reply["content"]
            if len(calls) > 8 or len({c["id"] for c in calls}) != len(calls):
                raise ValueError("Invalid batch")
            for call in calls:
                self.messages.append(execute(call))
        raise RuntimeError("Step limit reached")


def recorded_reply(messages, tools):
    def request(key, name, **args):
        return {"role": "assistant", "tool_calls": [
            {"id": key, "type": "function", "function": {
                "name": name, "arguments": json.dumps(args)}}]}

    last = messages[-1]
    if last["role"] == "user":
        return request("lookup", "search_web", query=last["content"], num_results=1)
    data = json.loads(last["content"])
    if "error" in data or data["result"] == []:
        return {"role": "assistant", "content": "Check the query or arguments."}
    if last["tool_call_id"] == "lookup":
        km = data["result"][0]["distance_km"]
        return request("time", "calculate", expression=f"{km} * 1000 / 299792458")
    row = json.loads(messages[-3]["content"])["result"][0]
    answer = f"{row['source']}: {row['distance_km']} km, {data['result']:.2f} s"
    return {"role": "assistant", "content": answer}
# ANCHOR_END: loop


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    if parser.parse_args().demo:
        agent = SearchCalcAgent(recorded_reply)
        print(agent.chat("Earth Moon distance"))
        for message in agent.messages[2:]:
            print(message)
    else:
        while expression := input("Arithmetic (Enter to quit): "):
            try:
                print(calculate(expression))
            except (ValueError, TypeError, ArithmeticError, SyntaxError) as exc:
                print(exc)
