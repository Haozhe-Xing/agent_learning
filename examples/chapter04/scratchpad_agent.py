import json
from datetime import datetime
from typing import Any
class Scratchpad:
    """Working memory / scratch paper"""

    def __init__(self):
        self._notes: dict[str, Any] = {}
        self._log: list[dict] = []

    def write(self, key: str, value: Any, description: str = ""):
        """Write a note"""
        self._notes[key] = {
            "value": value,
            "description": description,
            "updated_at": datetime.now().isoformat()
        }
        self._log.append({
            "action": "write",
            "key": key,
            "description": description,
            "time": datetime.now().isoformat()
        })

    def read(self, key: str) -> Any:
        """Read a note"""
        entry = self._notes.get(key)
        return entry["value"] if entry else None

    def list_keys(self) -> list[str]:
        """List all keys"""
        return list(self._notes.keys())

    def to_prompt_text(self) -> str:
        """Format Scratchpad contents as prompt text"""
        if not self._notes:
            return "Working Memory: (empty)"

        lines = ["[Working Memory - Known Information]"]
        for key, entry in self._notes.items():
            desc = f" ({entry['description']})" if entry['description'] else ""
            lines.append(f"- {key}{desc}: {json.dumps(entry['value'], ensure_ascii=False)}")

        return "\n".join(lines)

    def clear(self):
        """Clear (call after task completion)"""
        self._notes.clear()


class ScratchpadAgent:
    """Multi-step reasoning Agent using a Scratchpad"""

    def __init__(self):
        self.scratchpad = Scratchpad()

    def _execute_tool(self, tool_name: str, tool_args: dict) -> str:
        """Execute a Scratchpad tool"""
        if tool_name == "save_to_scratchpad":
            self.scratchpad.write(
                tool_args["key"],
                tool_args["value"],
                tool_args.get("description", "")
            )
            return f"Saved: {tool_args['key']} = {tool_args['value']}"

        elif tool_name == "read_from_scratchpad":
            value = self.scratchpad.read(tool_args["key"])
            if value is not None:
                return f"{tool_args['key']} = {json.dumps(value, ensure_ascii=False)}"
            else:
                return f"Key not found: {tool_args['key']}, available keys: {self.scratchpad.list_keys()}"

        elif tool_name == "list_scratchpad_keys":
            keys = self.scratchpad.list_keys()
            return f"Keys in working memory: {keys}"

        return "Unknown tool"

# Test: financial data analysis (using mock data)
test_data = {
    "Q1 Revenue": {"Product A": 120, "Product B": 85, "Product C": 200, "Product D": 60},
    "Q1 Cost": {"Product A": 45, "Product B": 80, "Product C": 60, "Product D": 55},
    "Last Quarter Revenue": {"Product A": 100, "Product B": 70, "Product C": 190, "Product D": 50},
}

if __name__ == "__main__":
    agent = ScratchpadAgent()
    for name, sales in test_data["Q1 Revenue"].items():
        cost = test_data["Q1 Cost"][name]
        previous = test_data["Last Quarter Revenue"][name]
        values = {"margin": (sales - cost) / sales, "growth": sales / previous - 1}
        print(agent._execute_tool("save_to_scratchpad", {"key": name, "value": values}))
    pad = agent.scratchpad
    print("Fastest:", max(pad.list_keys(), key=lambda k: pad.read(k)["growth"]))
    print("Low margin:", [k for k in pad.list_keys() if pad.read(k)["margin"] < .2])
    print(pad.to_prompt_text())
