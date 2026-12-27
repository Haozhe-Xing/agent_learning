"""Offline simulation of an explicit memory request, with inspectable tool schemas."""
import inspect

EXTRACT = "Only extract an explicit 'Remember key=value' request. Otherwise return no update."


class LayeredMemoryAgent:
    def __init__(self):
        self.core_memory = {}
        self.working_memory = []
        self.archive_memory = []
        self.conversation = []
        self.tools = {f.__name__: f for f in (
            self.update_core_memory, self.archive_content, self.search_archive)}

    def update_core_memory(self, key, value):
        self.core_memory[key] = value
        return "Remembered " + key

    def archive_content(self, content):
        self.archive_memory.append(content)
        return "Archived"

    def search_archive(self, query):
        return [s for s in self.archive_memory if query.casefold() in s.casefold()]

    def _get_memory_tools(self):
        for name, fn in self.tools.items():
            fields = list(inspect.signature(fn).parameters)
            yield {"type": "function", "function": {"name": name, "parameters": {
                "type": "object", "properties": {k: {"type": "string"} for k in fields},
                "additionalProperties": False, "required": fields}}}

    def _process_response(self, name, **args):
        if name not in self.tools or any(type(v) is not str for v in args.values()):
            raise ValueError("Invalid tool or argument")
        return self.tools[name](**args)

    def _auto_manage_memory(self, text):
        if text.startswith("Remember ") and "=" in text:
            key, value = text[9:].split("=", 1)
            return self._process_response("update_core_memory", key=key, value=value)
        if len(self.working_memory) == 5:
            self._process_response("archive_content", content=self.working_memory.pop(0))
        self.working_memory.append(text)
        return "Added to working memory"

    def chat(self, text):
        reply = self._auto_manage_memory(text)
        self.conversation.append((text, reply))
        return reply


if __name__ == "__main__":
    agent = LayeredMemoryAgent()
    print(list(agent._get_memory_tools()))
    print(agent.chat("Remember drink=tea"))
    for i in range(6):
        agent.chat(f"note {i}")
    print(agent.search_archive("note"))
