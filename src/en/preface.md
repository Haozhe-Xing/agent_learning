# Preface

You’ll build **AI agents** that use tools. Your customer service agent in Chapter 12 can check a sample order. Ask “Has my book shipped?” then “Which book?” without repeating the order number.

Try being the assistant. It’s Friday. **Can I visit the library at 8 a.m. tomorrow?** Answer in one sentence and say why. No code needed.

- Regular hours start at 8 a.m. daily.
- Today’s notice gives a 9 a.m. opening this Saturday.

<details>
<summary>Check which date applies</summary>

“You’ll have to wait until nine because today’s notice changes Saturday’s hours.” Tomorrow morning is Saturday, so the temporary change applies.

</details>

[Your first chat with ChatGPT, Claude or Gemini](./getting_started/first_chat.md) covers asking follow-up questions, uploading documents and checking information in images.

**[Try Section 1.3’s umbrella example](./chapter_intro/03_architecture.md)**

Read the first two paragraphs of Section 1.3. What has the assistant found out? If you’ll be out until evening, what else should it check? Once you can answer both questions, you’ve seen how an agent chooses its next action.

## Follow one wrong answer

Suppose the campus assistant still says the library opens at eight. Where did the notice get lost? Check what the assistant found, then look at what the model actually received.

| What you find | What to try |
| --- | --- |
| The notice is from last semester. | [Filter by date and campus.](./chapter_rag/01_rag_concepts.md) |
| The right notice came back, but its last paragraph got cut off. | [Work out how much room the request and reply need.](./chapter_llm/05_model_parameters.md) |
| You wrote a function to look up hours, but its result never appeared in the conversation. | [Trace a tool call through the messages.](./chapter_langchain/03_langchain_agents.md) |
| The answer changes when you rephrase the question. | [Keep both versions as test cases.](./chapter_20_evaluation/01_evaluation_methods.md) |

## How to Use This Book?

[Chapter 1](./chapter_intro/README.md) follows an agent as it takes on a task, calls a tool and uses the result. To practise asking a clear question first, try [Part 1](./part1.md).

![Recommended Learning Path](./svg/preface_learning_path.svg)

If you can read a Python function and look up a key in a dictionary, try the tools in [Part 2](./part2.md). If you already build tools, open the [complete coding assistant](./chapter_23_coding_agent/05_full_implementation.md). When does it call another tool? When does it stop?

**Returning to the book?** Try one of these new exercises.

- [One weather tool, two APIs](./chapter_tools/02_function_calling.md). Withhold one city’s result and decide when the assistant should stop.
- [Pause and resume for approval](./chapter_langgraph/05_human_in_the_loop.md). Decline an email request and inspect the queue.
- [Score a conversation](./chapter_20_evaluation/06_agent_evaluation.md#dialogue-success). Move two failures and count how many students finish.

For a research example, see [how a search assistant can improve its own workflow](./chapter_self_evolving/04_recursive_self_improvement.md#search-evolution).

## Technology Stack Overview

You can read Chapter 1 without installing anything. When you reach the coding exercises, use Python 3.11 or later and follow the setup instructions for that example. Different projects use frameworks such as LangChain, LangGraph and the OpenAI Agents SDK.
