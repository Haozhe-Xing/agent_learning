# 2.5 Tokens, sampling and answer length

You ask a study assistant to turn a page of notes into five questions. It stops halfway through question five. Before rewriting the prompt, check how much room the answer had. Suppose the model can read and write 1,024 tokens in all. The conversation and instructions take 700, and your notes take another 200. How many tokens are left?

![Two allocations of the same 1,024-token window. Trimming the notes from 200 to 144 raises the reply allowance from 124 to 180.](../svg/context_allowance.svg)

**Only 124.** If the questions need 180 tokens, cut at least 56 from the notes. In a real request, tool descriptions, retrieved passages and message formatting can also take up space. A separate output limit may cut the reply short even when there is room in the window.

## How text becomes tokens

A token is a unit of text the model reads or writes. A familiar word might occupy one token, sometimes together with its leading space. A single Chinese character can span several tokens. Predict whether `book` and ` book` will get the same ID.

Install `tiktoken` and replace the third string with your name. This experiment uses a fixed encoding so you can compare the strings. To estimate a real request, choose the tokenizer that matches the model.

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
for text in ("book", " book", "图书馆", "123456", "12.34"):
    ids = enc.encode(text)
    pieces = [enc.decode_single_token_bytes(i) for i in ids]
    assert b"".join(pieces).decode("utf-8") == text
    print(repr(text), len(ids), ids, pieces)
```

Read the last column. An individual piece may end in the middle of a character, so join the bytes before decoding them. Try the same check with punctuation, numbers or a line break.

Images need a separate estimate. Imagine a service that divides a picture into 512 by 512 tiles, counting partial tiles in full. It charges 85 units per image plus 170 per tile. A 1,920 by 1,080 screenshot needs four columns and **three** rows. That makes `85 + 4 × 3 × 170 = 2125` units. Cropping 56 pixels from the bottom saves a row. What if those pixels contain the final line of the question? Inspect the crop first. These rates are invented for the exercise.

## Work out the bill

Suppose a million input tokens cost 2 credits and a million output tokens cost 8. How can a shorter reply cost more than the prompt?

```python
def cost(inputs, outputs, in_rate=2, out_rate=8):
    return (inputs * in_rate + outputs * out_rate) / 1_000_000

print(cost(900, 124))              # 0.002792
print(cost(500, 3000) * 1000 * 30)  # 750.0
```

In the first call, output costs 992 millionths of a credit and input costs 1,800. Change 124 to 226 and the reply costs more. The second line estimates 30 days of a different workload. For an actual bill, use measured usage. A cap on output tells you little about how many tokens the reply used.

## Which token comes next?

Suppose there are only three choices, A, B and C, with probabilities of 60%, 30% and 10%. Both experiments in the diagram start from the first row.

![At a lower temperature, three tokens still have a chance. Applying top-p of 0.8 to the original distribution keeps just A and B.](../svg/chapter_llm_05_params_cheatsheet.svg)

- **Temperature** changes how concentrated the probabilities are. For positive `T`, raise each probability to the power `1/T` and divide by the new sum. At 0.5 the weights have ratio 36 to 9 to 1, giving A about 78%. Zero is usually a special case that selects a highest-scoring token. Repeated requests may still differ.
- **Top-p** orders the tokens by probability and keeps the shortest prefix whose total reaches the threshold. At 0.8, A alone provides only 0.6. Adding B brings the total to 0.9. After rescaling, A has two thirds of the probability.

Can you find a threshold that keeps only A?

```python
def distribution(T=1.0, p=1.0):
    if T < 0 or not 0 < p <= 1:
        raise ValueError((T, p))
    if T == 0:
        return {"A": 1.0}
    weights = {k: (v / 6) ** (1 / T) for k, v in zip("ABC", (6, 3, 1))}
    kept = {}
    for k, w in weights.items():  # A, B, C
        kept[k] = w
        if sum(kept.values()) >= p * sum(weights.values()):
            break
    return {k: round(w / sum(kept.values()), 4) for k, w in kept.items()}

print(distribution(T=0.5))
print(distribution(p=0.8))
assert distribution(p=0.5) == {"A": 1.0}
```

## Choose settings for the job

You want to copy closing times from notices into a table. The first reply says `18:00` and the next says “six in the evening”. Both convey the same time. Only one fits the column. Try a low temperature and check the format in code. For a headline, you might prefer several candidates and an editor’s choice.

| Setting | What it changes | What to check |
| --- | --- | --- |
| Output cap, e.g. `max_tokens` | How many tokens can be generated | Check the stop reason. Some models also count reasoning tokens against the cap |
| `stop` | Ends the response at a delimiter | Test a passage that includes the delimiter itself |
| `n` | Number of candidates | Count usage across all candidates. They can repeat |
| `presence_penalty` | Penalises a token once it has occurred | Check whether topic changes also distort proper names |
| `frequency_penalty` | Increases the penalty with repeated use | Look for altered names, units and identifiers in code |

The two tasks below share one calling function. Start with a local mock to test the failure cases. When using the [model client from 2.4](./04_api_basics.md), pass in a compatible call and model name. Adapt the fields to that interface.

```python
import re
from types import SimpleNamespace

def ask(call, model, task, prompt):
    presets = {"time": (0.1, 32), "headline": (0.8, 120)}
    temperature, limit = presets[task]
    result = call(model=model, messages=[{"role": "user", "content": prompt}],
                  temperature=temperature, max_tokens=limit)
    choice = result.choices[0]
    if choice.finish_reason != "stop":
        raise ValueError(choice.finish_reason)
    text = (choice.message.content or "").strip()
    if task == "time" and not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", text):
        raise ValueError(text)
    return text

def mock(**kwargs):
    reply = SimpleNamespace(content="18:00")
    return SimpleNamespace(choices=[SimpleNamespace(message=reply, finish_reason="stop")])

print(ask(mock, "demo", "time", "Closes at six pm. Return HH:MM."))
```

Change the mock reply to `28:00`, then to `19:00`. The first fails the check. The second slips through. To catch that error you need the original notice, which brings us to [evidence in Chapter 6](../chapter_rag/01_rag_concepts.md).

Next up is [choosing a model](./06_foundation_model_landscape.md).
