"""Pack completed turns plus one new question. Count the serialized messages."""
import json


def pack(messages, count, max_tokens, max_turns=10, max_messages=None, summarize=None):
    if not messages or messages[-1]["role"] != "user" or max_turns < 0:
        raise ValueError("Expected a new question and a nonnegative history limit")
    system = [m for m in messages[:-1] if m["role"] == "system"]
    turns = []
    for m in messages[:-1]:
        if m["role"] == "system":
            continue
        if m["role"] == "user":
            turns.append([])
        if not turns:
            raise ValueError("History must start with a user")
        turns[-1].append(m)
    if any(t[-1]["role"] != "assistant" or t[-1].get("tool_calls") for t in turns):
        raise ValueError("Finish the previous turn first")

    def fits(rows):
        return ((max_messages is None or len(rows) <= max_messages)
                and count(json.dumps(rows, ensure_ascii=False)) <= max_tokens)

    kept = messages[-1:]
    if not fits(system + kept):
        raise ValueError("Shorten the question or increase the budget")
    omitted = len(turns)
    for turn in reversed(turns):
        if len(turns) - omitted >= max_turns or not fits(system + turn + kept):
            break
        kept = turn + kept
        omitted -= 1
    if summarize and omitted:
        summary = summarize([m for t in turns[:omitted] for m in t])
        note = [{"role": "user", "content": "Earlier context: " + summary}]
        if summary and fits(system + note + kept):
            return system + note + kept
    return system + kept
