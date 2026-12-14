# 12.5 Practice: Multi-Function Customer Service Agent

## Offline lab: Recover an after-sales ticket without duplicating it

This project uses fixed orders and a versioned policy to build an immutable draft. The application, not the draft generator, checks that the exact draft was approved before creating a **simulated support ticket**. It never sends email, processes refunds, or writes to a real service. It uses a deterministic workflow, not a live model.

From the repository root, run:

```bash
python3 examples/after_sales_lab/demo.py
```

The demo starts separate CLI processes. The deliberate stop occurs **after the simulated provider commits, before the workflow records verification**. On retry, the same draft uses the same idempotency key, and the provider returns the existing ticket.

| Observation | What it proves |
|---|---|
| Pending draft, zero tickets; an early write is rejected | Drafting is not approval. |
| After the injected stop, one ticket exists but the draft is still approved | The provider's write and the workflow checkpoint are separate. |
| Two successful retries show the same ticket ID and a count of one | Recovery did not repeat the side effect. |

The demo tests a local two-store boundary, not a guarantee for an arbitrary external API. The [bilingual guide and source](https://github.com/Haozhe-Xing/agent_learning/tree/main/examples/after_sales_lab) show the individual commands. Compare with the checkpoint exercise in [§8.7](../chapter_harness/07_resumable_tasks.md).

## Model-powered example

This example uses fixture data for FAQs, order lookups, product recommendations, and complaint drafts. Tools encapsulate the business logic, and `create_agent` selects tools based on the conversation. Drafts stay local. A real ticketing integration needs identity and permission checks and business approval rules.

![Customer service agent](../svg/chapter_langchain_05_customer_service.svg)

Set `OPENAI_API_KEY` and run the script from the repository root. Use `CUSTOMER_SERVICE_MODEL` to select a model with Chat Completions tool calling.

```bash
python -m pip install "langchain>=1,<2" "langchain-openai>=1,<2"
python examples/chapter12/customer_service.py
```

```python
{{#include ../../../examples/chapter12/customer_service.py}}
```

`InMemorySaver` and a stable `thread_id` preserve context for the lifetime of the CLI. Try “Where is ORD-12345678?” followed by “What did I order?” Use a durable checkpointer in production and verify that the caller owns the requested thread. See [Chapter 13](../chapter_langgraph/README.md).
