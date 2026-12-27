"""
GSSC Context Building Pipeline
Complete implementation code
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import json
import time


def estimate(text):
    return len(text.encode("utf-8"))


class InfoSource(Enum):
    """Information source types"""
    SYSTEM_PROMPT = "system_prompt"
    USER_MESSAGE = "user_message"
    CONVERSATION = "conversation"
    TOOL_RESULT = "tool_result"
    RETRIEVED_DOC = "retrieved_doc"
    TASK_STATE = "task_state"
    AGENT_NOTE = "agent_note"


@dataclass
class ContextItem:
    """An information fragment in the context"""
    content: str
    source: InfoSource
    priority: int = 5          # 1 (highest) to 10 (lowest)
    relevance_score: float = 1.0  # relevance to current task, 0~1
    token_count: int = 0
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.token_count == 0:
            # Simple token estimation
            self.token_count = estimate(self.content)


@dataclass
class ContextBudget:
    """Context budget configuration"""
    total_tokens: int = 128000
    output_reserve: int = 4096
    system_prompt_max: int = 2000
    task_state_max: int = 3000
    agent_notes_max: int = 2000
    recent_conversation_max: int = 20000
    tool_results_max: int = 40000
    retrieved_docs_max: int = 20000
    history_max: int = 30000

    @property
    def available_input_tokens(self) -> int:
        return self.total_tokens - self.output_reserve


class GatherStage:
    """
    G - Gather stage: collect all potentially needed information.
    Pull data from various sources to form a candidate information pool.
    """

    def __init__(self):
        self.items: list[ContextItem] = []

    def add_system_prompt(self, prompt: str):
        """Add system prompt"""
        self.items.append(ContextItem(
            content=prompt,
            source=InfoSource.SYSTEM_PROMPT,
            priority=1,  # highest priority
        ))

    def add_user_message(self, message: str):
        """Add current user message"""
        self.items.append(ContextItem(
            content=message,
            source=InfoSource.USER_MESSAGE,
            priority=1,  # highest priority
        ))

    def add_conversation_history(self, messages: list[dict]):
        """Add conversation history"""
        for i, msg in enumerate(messages):
            # More recent messages have higher priority
            recency = i / len(messages)  # 0 (oldest) to 1 (newest)
            priority = int(8 - recency * 5)  # 3 (newest) to 8 (oldest)

            self.items.append(ContextItem(
                content=f"[{msg['role']}]: {msg['content']}",
                source=InfoSource.CONVERSATION,
                priority=priority,
                metadata={"turn_index": i, "role": msg["role"]},
            ))

    def add_tool_result(self, tool_name: str, result: str,
                        is_recent: bool = True):
        """Add tool call result"""
        self.items.append(ContextItem(
            content=f"[Tool: {tool_name}]\n{result}",
            source=InfoSource.TOOL_RESULT,
            priority=2 if is_recent else 6,
            metadata={"tool_name": tool_name},
        ))

    def add_retrieved_doc(self, doc: str, score: float):
        """Add retrieved document"""
        self.items.append(ContextItem(
            content=doc,
            source=InfoSource.RETRIEVED_DOC,
            priority=4,
            relevance_score=score,
        ))

    def add_task_state(self, state: dict):
        """Add task state"""
        self.items.append(ContextItem(
            content=json.dumps(state, ensure_ascii=False, indent=2),
            source=InfoSource.TASK_STATE,
            priority=2,
        ))

    def add_agent_note(self, note: str):
        """Add Agent note"""
        self.items.append(ContextItem(
            content=note,
            source=InfoSource.AGENT_NOTE,
            priority=2,
        ))

    def get_all_items(self) -> list[ContextItem]:
        return self.items


class SelectStage:
    def __init__(self, budget):
        self.budget = budget

    def select(self, items):
        b, src = self.budget, InfoSource
        if not 0 <= b.output_reserve < b.total_tokens:
            raise ValueError("Invalid reserve")
        required = [i for i in items if i.source in (src.SYSTEM_PROMPT, src.USER_MESSAGE)]
        left = b.available_input_tokens - sum(i.token_count for i in required)
        if left < 0 or any(i.source == src.SYSTEM_PROMPT and i.token_count > b.system_prompt_max
                           for i in required):
            raise ValueError("Required input exceeds budget")
        caps = {src.TASK_STATE: b.task_state_max, src.AGENT_NOTE: b.agent_notes_max,
                src.TOOL_RESULT: b.tool_results_max, src.RETRIEVED_DOC: b.retrieved_docs_max,
                "recent": b.recent_conversation_max, "older": b.history_max}
        candidates = [i for i in items if i.source not in (src.SYSTEM_PROMPT, src.USER_MESSAGE)]
        selected = required.copy()
        for item in sorted(candidates, key=lambda i: (i.priority, -i.relevance_score, -i.timestamp)):
            key = item.source
            if key == src.CONVERSATION:
                key = "recent" if item.priority <= 5 else "older"
            if item.token_count <= min(left, caps[key]):
                selected.append(item)
                caps[key] -= item.token_count
                left -= item.token_count
        return selected


def finish(items, construct, budget, count):
    kept = list(items)
    while True:
        messages = construct.construct(kept)
        if count(json.dumps(messages, ensure_ascii=False)) <= budget.available_input_tokens:
            return messages
        if not kept or kept[-1].source in (InfoSource.USER_MESSAGE, InfoSource.SYSTEM_PROMPT):
            raise ValueError("Required messages and formatting exceed the input budget")
        kept.pop()


class SummarizeStage:
    """
    S2 - Summarize stage: compress overly long content.
    """

    def __init__(self, max_item_tokens: int = 2000):
        self.max_item_tokens = max_item_tokens

    def summarize(self, items: list[ContextItem]) -> list[ContextItem]:
        """Summarize overly long items"""
        result = []

        for item in items:
            if (item.source not in (InfoSource.USER_MESSAGE, InfoSource.SYSTEM_PROMPT)
                    and item.token_count > self.max_item_tokens):
                # Needs compression
                compressed = self._compress_item(item)
                result.append(compressed)
            else:
                result.append(item)

        return result

    def _compress_item(self, item):
        """Offline stand-in for the model. Preserve distinct lines and numbers."""
        content = "\n".join(dict.fromkeys(item.content.splitlines()))
        return ContextItem(content, item.source, item.priority, item.relevance_score,
                           timestamp=item.timestamp, metadata={**item.metadata, "compressed": True})


class ConstructStage:
    """
    C - Construct stage: assemble the final context with optimal layout.

    Layout strategy (based on the Lost-in-the-Middle effect):
    [High attention] System Prompt → Task State → Agent Notes
    [Medium attention] Conversation History → Retrieved Docs → Tool Results
    [High attention] Recent Conversation → User Message
    """

    def construct(self, items: list[ContextItem]) -> list[dict]:
        """Assemble the final messages list"""

        # Group by source
        groups: dict[InfoSource, list[ContextItem]] = {}
        for item in items:
            groups.setdefault(item.source, []).append(item)

        messages = []

        # === Beginning area (high attention) ===

        # 1. System Prompt
        if InfoSource.SYSTEM_PROMPT in groups:
            system_content = groups[InfoSource.SYSTEM_PROMPT][0].content

            # Embed task state and notes into system message
            extra_sections = []

            if InfoSource.TASK_STATE in groups:
                state_content = groups[InfoSource.TASK_STATE][0].content
                extra_sections.append(f"\n\n## Current Task State\n{state_content}")

            if InfoSource.AGENT_NOTE in groups:
                note_content = groups[InfoSource.AGENT_NOTE][0].content
                extra_sections.append(f"\n\n## Execution Notes\n{note_content}")

            messages.append({
                "role": "system",
                "content": system_content + "".join(extra_sections)
            })

        # === Middle area (lower attention → place auxiliary information) ===

        # 2. Retrieved documents
        if InfoSource.RETRIEVED_DOC in groups:
            docs = [item.content for item in groups[InfoSource.RETRIEVED_DOC]]
            messages.append({
                "role": "system",
                "content": "## Relevant Knowledge\n\n" + "\n\n---\n\n".join(docs)
            })

        # 3. Conversation history (in chronological order)
        if InfoSource.CONVERSATION in groups:
            conv_items = sorted(
                groups[InfoSource.CONVERSATION],
                key=lambda x: x.metadata.get("turn_index", 0)
            )
            for item in conv_items:
                role = item.metadata.get("role", "user")
                content = item.content
                # Remove the "[role]: " prefix
                if content.startswith(f"[{role}]: "):
                    content = content[len(f"[{role}]: "):]
                messages.append({"role": role, "content": content})

        # 4. Tool results
        if InfoSource.TOOL_RESULT in groups:
            for item in groups[InfoSource.TOOL_RESULT]:
                messages.append({
                    "role": "assistant",
                    "content": item.content,
                })

        # === End area (highest attention) ===

        # 5. Current user message (always at the very end)
        if InfoSource.USER_MESSAGE in groups:
            messages.append({
                "role": "user",
                "content": groups[InfoSource.USER_MESSAGE][0].content
            })

        return messages


class GSSCPipeline:
    """
    GSSC Context Building Pipeline
    Gather → Select → Summarize → Construct
    """

    def __init__(
        self,
        budget: Optional[ContextBudget] = None,
        max_item_tokens: int = 2000,
    ):
        self.budget = budget or ContextBudget()
        self.gather = GatherStage()
        self.select = SelectStage(self.budget)
        self.summarize = SummarizeStage(max_item_tokens)
        self.construct = ConstructStage()

    def build(
        self,
        system_prompt: str,
        user_message: str,
        conversation_history: list[dict] = None,
        tool_results: list[dict] = None,
        retrieved_docs: list[dict] = None,
        task_state: dict = None,
        agent_notes: str = None,
    ) -> list[dict]:
        """
        One-stop build of optimal context.

        Args:
            system_prompt: system prompt
            user_message: current user message
            conversation_history: [{"role": "user/assistant", "content": "..."}]
            tool_results: [{"tool": "name", "result": "...", "recent": True}]
            retrieved_docs: [{"content": "...", "score": 0.95}]
            task_state: {"current_step": 3, "completed": [...], ...}
            agent_notes: Agent's structured notes

        Returns:
            list[dict]: messages list ready to pass directly to LLM API
        """

        # === G: Gather ===
        self.gather = GatherStage()  # reset
        self.gather.add_system_prompt(system_prompt)
        self.gather.add_user_message(user_message)

        if conversation_history:
            self.gather.add_conversation_history(conversation_history)

        if tool_results:
            for tr in tool_results:
                self.gather.add_tool_result(
                    tr["tool"], tr["result"], tr.get("recent", False)
                )

        if retrieved_docs:
            for doc in retrieved_docs:
                self.gather.add_retrieved_doc(doc["content"], doc["score"])

        if task_state:
            self.gather.add_task_state(task_state)

        if agent_notes:
            self.gather.add_agent_note(agent_notes)

        all_items = self.gather.get_all_items()
        print(f"📥 Gather: collected {len(all_items)} information fragments")

        # === S1: Select ===
        selected_items = self.select.select(all_items)
        print(f"🔍 Select: filtered to {len(selected_items)} fragments")

        # === S2: Summarize ===
        summarized_items = self.summarize.summarize(selected_items)
        compressed_count = sum(
            1 for item in summarized_items
            if item.metadata.get("compressed", False)
        )
        print(f"📦 Summarize: compressed {compressed_count} overly long fragments")

        # === C: Construct ===
        return finish(summarized_items, self.construct, self.budget, estimate)

if __name__ == "__main__":
    budget = ContextBudget(total_tokens=1024, output_reserve=256)
    pipeline = GSSCPipeline(budget)
    messages = pipeline.build("s" * 100, "q" * 100,
                              retrieved_docs=[{"content": "d" * 700, "score": 1}])
    used = estimate(json.dumps(messages, ensure_ascii=False))
    assert len(messages) == 2 and used <= 768
    print(f"Input including formatting: {used}/768")
