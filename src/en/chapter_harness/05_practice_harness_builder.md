# 8.5 Practice: Building Your First Harness System

Suppose a coding assistant says every test passed, but the log contains no test command. After building the validation gate, try submitting that result again. Does the gate catch it?

---

## Goal

This section will guide you from scratch to build a complete Harness system for a typical **Python coding Agent**.

When finished, your Agent will have:

- ✅ Automatic context utilization monitoring to prevent context anxiety
- ✅ Enforced Plan-Build-Verify-Fix workflow
- ✅ Tiered tool permissions to prevent dangerous operations
- ✅ A warning to reconsider the approach after repeated edits to a file
- ✅ Tool-call logs and context statistics for reviewing the run

Use Python 3.11 and save each block under the filename shown. For the offline exercise, start with Steps 3 and 4. The full demo also needs the model configuration in Step 7.

---

## Project Structure

```
harness_demo/
├── harness/
│   ├── __init__.py
│   ├── context_manager.py     # Context lifecycle management
│   ├── tool_registry.py       # Tool registration and permission control
│   ├── validation_gate.py     # Self-validation loop
│   ├── loop_detector.py       # Doom loop detection
│   └── observability.py       # Observability
├── agent.py                   # Agent main body (uses Harness)
├── check_gate.py              # Offline exercise
├── sample_project/            # Workspace for the coding assistant
│   └── AGENTS.md              # Project rules
└── demo.py                    # Demo script
```

![AGENTS.md defines the rules. The coding agent manages context, enforces tool permissions, checks changes, detects loops and tracks run metrics.](../svg/chapter_harness_05_architecture.svg)

---

## Step 1: Write AGENTS.md

Create `sample_project/` and write `AGENTS.md` inside it. This is the workspace the assistant will use.

```markdown
# AGENTS.md — Harness Demo Project

## Project Overview
This is a Python project for demonstrating Harness Engineering.

## Tech Stack
- Python 3.11
- FastAPI (web framework)
- pytest (testing framework)
- ruff (lint tool)

## Mandatory Workflow
After any code modification, you must execute in order:
1. `python -m pytest -q --tb=short` (run tests)
2. `python -m ruff check .` (check code style)
3. If any tests fail, fix them and re-execute step 1

## Architectural Constraints
- src/api/ → can only call src/services/
- src/services/ → can only call src/models/ and src/repositories/
- Forbidden: executing database queries directly in the api layer

## Forbidden Operations
- Forbidden: modifying existing test files (unless explicitly fixing a test bug)
- Forbidden: hardcoding any API keys or passwords
- Forbidden: deleting any files under tests/
```

---

## Step 2: Context Manager

```python
# harness/context_manager.py

from dataclasses import dataclass
import tiktoken


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count the number of tokens"""
    try:
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except Exception:
        # Rough estimate: average 1 token per 4 characters
        return len(text) // 4


@dataclass
class ContextStats:
    """Context statistics"""
    total_tokens: int
    max_tokens: int
    utilization: float
    message_count: int
    status: str  # "healthy", "warning", "danger"
    recommendation: str


class HarnessContextManager:
    """
    Harness context manager
    
    Features:
    1. Real-time monitoring of context utilization
    2. Automatic progressive compression
    3. Health reports
    """
    
    # Calibrate these example thresholds against your own traces.
    COMPRESSION_THRESHOLD = 0.40
    DANGER_THRESHOLD = 0.70
    
    def __init__(self, max_tokens: int = 128_000):
        self.max_tokens = max_tokens
        self.messages: list[dict] = []
        self._compression_count = 0
    
    def add_message(
        self,
        role: str,
        content: str | None = None,
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        """Add a message, triggering compression if necessary"""
        message: dict = {"role": role, "content": content}
        if tool_calls is not None:
            message["tool_calls"] = tool_calls
        if tool_call_id is not None:
            message["tool_call_id"] = tool_call_id
        self.messages.append(message)
        
        stats = self.get_stats()
        if stats.utilization >= self.COMPRESSION_THRESHOLD:
            self._auto_compress(stats)
    
    def get_stats(self) -> ContextStats:
        """Get current context statistics"""
        total = sum(
            count_tokens(m.get("content") or "")
            for m in self.messages
        )
        util = total / self.max_tokens
        
        if util < self.COMPRESSION_THRESHOLD:
            status, recommendation = "healthy", "Normal, no action needed"
        elif util < self.DANGER_THRESHOLD:
            status, recommendation = "warning", "Consider cleaning up old tool outputs"
        else:
            status, recommendation = "danger", "⚠️ Trigger full compression immediately"
        
        return ContextStats(
            total_tokens=total,
            max_tokens=self.max_tokens,
            utilization=util,
            message_count=len(self.messages),
            status=status,
            recommendation=recommendation,
        )
    
    def _auto_compress(self, stats: ContextStats) -> None:
        """Automatic progressive compression"""
        # Step 1: lightweight compression — clear old tool results
        self._clear_old_tool_results()
        self._compression_count += 1
        
        # Check if still over limit
        new_stats = self.get_stats()
        if new_stats.utilization >= self.COMPRESSION_THRESHOLD:
            # Step 2: full compression (requires external LLM call; simplified here)
            self._truncate_middle()
            self._compression_count += 1
    
    def _clear_old_tool_results(self) -> None:
        """Lightweight compression: clear older tool outputs"""
        cutoff = len(self.messages) - 8
        for i in range(cutoff):
            msg = self.messages[i]
            if msg.get("role") == "tool" and len(msg.get("content", "")) > 200:
                self.messages[i] = {
                    "role": "tool",
                    "content": "[Tool output archived to save context space]",
                    "tool_call_id": msg.get("tool_call_id"),
                }
    
    def _truncate_middle(self) -> None:
        """Keep head (system messages) and tail (recent conversation), compress the middle"""
        system_msgs = [m for m in self.messages if m["role"] == "system"]
        recent_msgs = self.messages[-6:]
        
        # Replace middle history with a placeholder
        self.messages = system_msgs + [
            {
                "role": "system",
                "content": "[Early conversation history compressed. Key decisions: see system messages above.]"
            }
        ] + recent_msgs
    
    def get_messages(self) -> list[dict]:
        """Get the current message list (for LLM API calls)"""
        return self.messages.copy()
```

---

## Step 3: Tool Registry

The registry exposes only the listed tools. Permission labels describe operations. The registry has to enforce them before each call. Tests run project code, so use a temporary project containing only your own exercise files. This example provides no process isolation.

```python
# harness/tool_registry.py

from dataclasses import dataclass
import sys
import time
from enum import IntEnum
from typing import Callable, Any
from functools import wraps
import json
import subprocess
from pathlib import Path


class PermissionLevel(IntEnum):
    READ_ONLY = 1
    WRITE_SAFE = 2
    WRITE_DESTRUCTIVE = 3


@dataclass
class Tool:
    name: str
    func: Callable
    description: str
    permission: PermissionLevel
    parameters: dict  # JSON Schema format
    idempotent: bool = True


class HarnessToolRegistry:
    """
    Tool registry: implements tiered permissions and strong type constraints
    """
    
    def __init__(self, workspace: str, agent_role: str = "code_writer"):
        self.workspace = Path(workspace).resolve()
        self.agent_role = agent_role
        self.tools: dict[str, Tool] = {}
        self._audit_log: list[dict] = []
        
        # Register default tool set
        self._register_default_tools()
    
    def _register_default_tools(self) -> None:
        """Register the standard tool set needed for a coding Agent"""
        
        # === Read-only tools ===
        self.register(
            name="read_file",
            func=self._read_file,
            description="Read file contents. Returns the text content of the file.",
            permission=PermissionLevel.READ_ONLY,
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (relative to working directory)"},
                    "offset": {"type": "integer", "description": "Starting line number (optional, default 0)"},
                    "limit": {"type": "integer", "description": "Number of lines to read (optional, default all)"},
                },
                "required": ["path"],
            },
        )
        
        self.register(
            name="list_files",
            func=self._list_files,
            description="List files and subdirectories in a directory.",
            permission=PermissionLevel.READ_ONLY,
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default: working directory)"},
                },
                "required": [],
            },
        )
        
        self.register(
            name="search_content",
            func=self._search_content,
            description="Search for specified content in files (supports regular expressions).",
            permission=PermissionLevel.READ_ONLY,
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern (regular expression)"},
                    "path": {"type": "string", "description": "Search path (default: working directory)"},
                },
                "required": ["pattern"],
            },
        )
        
        # === Write tools (safe) ===
        self.register(
            name="write_file",
            func=self._write_file,
            description="Write file contents (backs up the original file first).",
            permission=PermissionLevel.WRITE_SAFE,
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
            idempotent=False,
        )
        
        # === Execution tools ===
        self.register(
            name="run_tests",
            func=self._run_tests,
            description="Run the pytest test suite, returning a test result summary.",
            permission=PermissionLevel.WRITE_SAFE,
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "pytest -k expression (default: run all)"},
                },
                "required": [],
            },
        )
        
        self.register(
            name="run_linter",
            func=self._run_linter,
            description="Run ruff code checks, returning a list of lint issues.",
            permission=PermissionLevel.WRITE_SAFE,
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        )
    
    def register(
        self,
        name: str,
        func: Callable,
        description: str,
        permission: PermissionLevel,
        parameters: dict,
        idempotent: bool = True,
    ) -> None:
        """Register a tool"""
        # Wrap function to add audit log
        wrapped_func = self._wrap_with_audit(func, name, permission)
        
        self.tools[name] = Tool(
            name=name,
            func=wrapped_func,
            description=description,
            permission=permission,
            parameters=parameters,
            idempotent=idempotent,
        )
    
    def _wrap_with_audit(
        self, func: Callable, tool_name: str, permission: PermissionLevel
    ) -> Callable:
        """Wrap tool function with audit log"""
        @wraps(func)
        def wrapper(*args, **kwargs):
            entry = {
                "timestamp": time.time(),
                "tool": tool_name,
                "permission": permission.name,
                "args": str(args)[:100],
                "kwargs": str(kwargs)[:100],
            }
            try:
                result = func(*args, **kwargs)
                entry["status"] = "success"
                return result
            except Exception as e:
                entry["status"] = "error"
                entry["error"] = str(e)
                raise
            finally:
                self._audit_log.append(entry)
        return wrapper
    
    def call(self, tool_name: str, **kwargs) -> Any:
        """Call a tool"""
        if tool_name not in self.tools:
            raise ValueError(f"Tool does not exist: {tool_name}. Available tools: {list(self.tools.keys())}")
        
        tool = self.tools[tool_name]
        if tool.permission == PermissionLevel.WRITE_DESTRUCTIVE:
            raise PermissionError(tool_name)
        if self.agent_role != "code_writer" and tool.permission != PermissionLevel.READ_ONLY:
            raise PermissionError(tool_name)
        return tool.func(**kwargs)
    
    def get_tool_definitions(self) -> list[dict]:
        """Return tool definition list in OpenAI API format"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
            }
            for tool in self.tools.values()
        ]
    
    # === Tool implementations ===
    
    def _safe_path(self, path: str) -> Path:
        """Ensure path is within the working directory (prevent path traversal)"""
        full_path = (self.workspace / path).resolve()
        if not full_path.is_relative_to(self.workspace):
            raise ValueError(f"Access to files outside the working directory is forbidden: {path}")
        return full_path
    
    def _read_file(self, path: str, offset: int = 0, limit: int = None) -> str:
        full_path = self._safe_path(path)
        if not full_path.exists():
            return f"Error: file does not exist: {path}"
        
        lines = full_path.read_text(encoding="utf-8").split("\n")
        if limit:
            lines = lines[offset:offset + limit]
        else:
            lines = lines[offset:]
        
        return "\n".join(f"{offset + i + 1}:{line}" for i, line in enumerate(lines))
    
    def _list_files(self, path: str = ".") -> str:
        full_path = self._safe_path(path)
        if not full_path.is_dir():
            return f"Error: not a directory: {path}"
        
        items = []
        for item in sorted(full_path.iterdir()):
            rel_path = item.relative_to(self.workspace)
            prefix = "📁 " if item.is_dir() else "📄 "
            items.append(f"{prefix}{rel_path}")
        
        return "\n".join(items) if items else "(empty directory)"
    
    def _search_content(self, pattern: str, path: str = ".") -> str:
        full_path = self._safe_path(path)
        result = subprocess.run(
            ["grep", "-rn", "--include=*.py", "--", pattern, str(full_path)],
            capture_output=True, text=True, timeout=30
        )
        return result.stdout[:3000] if result.stdout else "No matching content found"
    
    def _write_file(self, path: str, content: str) -> str:
        full_path = self._safe_path(path)
        
        # Back up the original file (if it exists)
        if full_path.exists():
            backup_path = full_path.with_suffix(full_path.suffix + ".bak")
            backup_path.write_text(full_path.read_text(encoding="utf-8"), encoding="utf-8")
        
        # Ensure parent directory exists
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")
        return f"✅ Written: {path} ({len(content)} bytes)"
    
    def _run_check(self, args: list[str], timeout: int) -> str:
        try:
            process = subprocess.run(
                [sys.executable, "-B", "-m", *args], cwd=self.workspace,
                capture_output=True, text=True, errors="replace", timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return json.dumps({"exit_code": None, "log": str(exc)[:1000]})
        return json.dumps({
            "exit_code": process.returncode,
            "log": (process.stdout + process.stderr)[-1500:],
        }, ensure_ascii=False)

    def _run_tests(self, pattern: str = "") -> str:
        args = ["pytest", "-q", "--tb=short"]
        if pattern:
            args.extend(["-k", pattern])
        return self._run_check(args, timeout=120)

    def _run_linter(self) -> str:
        return self._run_check(["ruff", "check", "."], timeout=60)

    def get_audit_summary(self) -> str:
        """Return tool call audit summary"""
        if not self._audit_log:
            return "No tool call records"
        
        counts = {}
        errors = []
        for entry in self._audit_log:
            counts[entry["tool"]] = counts.get(entry["tool"], 0) + 1
            if entry["status"] == "error":
                errors.append(f"  - {entry['tool']}: {entry.get('error', 'unknown')}")
        
        lines = ["Tool call statistics:"]
        for tool, count in sorted(counts.items()):
            lines.append(f"  {tool}: {count} calls")
        
        if errors:
            lines.append("\nCall errors:")
            lines.extend(errors)
        
        return "\n".join(lines)
```

---

## Step 4: Validation Gate

Let the gate run pytest and Ruff itself. Install them in the current environment with `python -m pip install pytest ruff`. Use exit codes to decide whether a check passed and logs to diagnose failures. An empty log proves nothing. Pytest exits with a nonzero code if it finds no tests. This exercise snapshots existing Python files under `tests/` before the task. New tests are welcome. Changes to existing tests need separate review.

```python
# harness/validation_gate.py

from dataclasses import dataclass
import json


@dataclass
class ValidationResult:
    passed: bool
    checks: dict[str, bool]  # Result of each check
    failures: list[str]
    
    @property
    def failure_report(self) -> str:
        if not self.failures:
            return "All validations passed"
        return "\n".join(f"❌ {f}" for f in self.failures)


class HarnessValidationGate:
    """
    Validation gate: before the Agent claims a task is complete,
    enforces a series of checks
    """
    
    def __init__(self, tool_registry):
        self.tools = tool_registry
        tests = self.tools.workspace / "tests"
        self.baseline = {p: p.read_bytes() for p in tests.rglob("*.py")}

    def validate(self) -> ValidationResult:
        checks = {}
        failures = []
        for name, tool in [("tests_passed", "run_tests"), ("lint_passed", "run_linter")]:
            try:
                result = json.loads(self.tools.call(tool))
                code = result.get("exit_code") if isinstance(result, dict) else None
                checks[name] = type(code) is int and code == 0
                if not checks[name]:
                    failures.append(f"{tool}: {result}")
            except (ValueError, TypeError, OSError) as exc:
                checks[name] = False
                failures.append(f"{tool}: {exc}")

        try:
            checks["test_integrity"] = all(
                path.read_bytes() == original for path, original in self.baseline.items()
            )
        except OSError:
            checks["test_integrity"] = False
        if not checks["test_integrity"]:
            failures.append("An existing test changed or could not be read. Review it.")
        return ValidationResult(all(checks.values()), checks, failures)
```

### Check three submissions offline

Save the two modules from Steps 3 and 4 in `harness/`. Create `check_gate.py` in its parent directory and run `python check_gate.py`. This script uses a temporary directory and requires no model or API key. Predict the three outcomes before you run it.

```python
# check_gate.py
from pathlib import Path
from tempfile import TemporaryDirectory

from harness.tool_registry import HarnessToolRegistry
from harness.validation_gate import HarnessValidationGate

with TemporaryDirectory() as folder:
    tests = Path(folder) / "tests"
    tests.mkdir()
    gate = HarnessValidationGate(HarnessToolRegistry(folder))
    print(gate.validate().passed)
    case = tests / "test_discount.py"
    for expected in (70, 80):
        case.write_text(
            f"def test_discount():\n    assert 100 - 20 == {expected}\n",
            encoding="utf-8",
        )
        print(gate.validate().passed)
```

Expect `False`, `False`, then `True`. The first run finds no tests. The second expects 70. The third correctly expects 80. Now create a test before initializing the gate and edit it afterward. An edit to an existing test triggers review even when both commands exit successfully.

---

## Step 5: Doom Loop Detector

```python
# harness/loop_detector.py

from collections import defaultdict
from dataclasses import dataclass
import time


@dataclass
class LoopWarning:
    file_path: str
    edit_count: int
    suggestion: str


class HarnessLoopDetector:
    """
    Doom loop detector
    
    Detects: the same file being modified repeatedly (possibly stuck in a try-fail-retry loop)
    Response: injects a "try a different approach" suggestion rather than forcing interruption
    """
    
    def __init__(self, threshold: int = 3):
        self.threshold = threshold
        self.edit_history: dict[str, list[float]] = defaultdict(list)
    
    def record_edit(self, file_path: str) -> LoopWarning | None:
        """
        Record a file edit.
        If the threshold is exceeded, return a warning (otherwise return None).
        """
        now = time.time()
        self.edit_history[file_path].append(now)
        
        # Only look at edits within the last 10 minutes
        recent = [t for t in self.edit_history[file_path] if now - t < 600]
        self.edit_history[file_path] = recent
        
        if len(recent) > self.threshold:
            return LoopWarning(
                file_path=file_path,
                edit_count=len(recent),
                suggestion=self._generate_suggestion(file_path, len(recent)),
            )
        return None
    
    def _generate_suggestion(self, file_path: str, count: int) -> str:
        return f"""
⚠️ Loop detection warning: you have made {count} modifications to `{file_path}`.

Repeatedly modifying the same file usually indicates:
1. The root cause of the problem is not in this file (check what calls it)
2. Your modification direction may be wrong (re-read the task requirements)
3. There is a dependency issue in another file (use search_content to find related code)

Suggestions:
- Stop modifying this file for now
- Run tests and carefully read the error messages
- Use search_content to search for code related to the error
- If still unable to resolve, describe the specific problem you're encountering
"""
    
    def get_report(self) -> str:
        """Return edit history report"""
        if not self.edit_history:
            return "No edit records"
        
        lines = ["File edit history:"]
        for path, timestamps in sorted(self.edit_history.items()):
            recent = [t for t in timestamps if time.time() - t < 600]
            if recent:
                status = "⚠️ Warning" if len(recent) > self.threshold else "✅ Normal"
                lines.append(f"  {status} {path}: {len(recent)} edits in the last 10 minutes")
        
        return "\n".join(lines)
```

---

## Step 6: Integrate the Harness Agent

```python
# agent.py

import os
import json
from openai import OpenAI
from harness.context_manager import HarnessContextManager
from harness.tool_registry import HarnessToolRegistry
from harness.validation_gate import HarnessValidationGate
from harness.loop_detector import HarnessLoopDetector


SYSTEM_PROMPT = """
You are a professional Python programming assistant following Harness Engineering best practices.

## Workflow (Mandatory)
When completing each coding task, you must follow these steps:

### Step 1: Plan
- Analyze task requirements
- List the files to be modified
- Formulate a specific modification plan

### Step 2: Implement
- Implement each item according to the plan
- After each file modification, briefly describe what was done

### Step 3: Verify (Mandatory — cannot be skipped!)
- Call run_tests to run tests
- Call run_linter to check code style
- Check each item against the task requirements

### Step 4: Fix (if issues found)
- Fix all issues found during verification
- Re-execute Step 3

Only when Step 3 passes completely can you say "task complete."

## Project Standards
See AGENTS.md (use the read_file tool to read it).
"""


class HarnessAgent:
    """
    Coding Agent using the Harness system
    """
    
    def __init__(self, workspace: str, api_key: str = None, model: str | None = None):
        self.workspace = workspace
        self.model = model or os.environ["OPENAI_MODEL"]
        self.client = OpenAI(api_key=api_key)
        
        # Initialize Harness components
        self.context_manager = HarnessContextManager(max_tokens=128_000)
        self.tool_registry = HarnessToolRegistry(workspace)
        self.validation_gate = HarnessValidationGate(self.tool_registry)
        self.loop_detector = HarnessLoopDetector(threshold=3)
        
        # Load system prompt
        self.context_manager.add_message("system", SYSTEM_PROMPT)
        
        # Inject environment context
        env_context = self._build_env_context()
        self.context_manager.add_message("system", env_context)
        
        print(f"✅ Harness Agent initialized")
        print(f"   Working directory: {workspace}")
        print(f"   Model: {self.model}")
        print(f"   Available tools: {len(self.tool_registry.tools)}")
    
    def _build_env_context(self) -> str:
        """Build environment context (progressive disclosure: give directory, not full content)"""
        try:
            # Get top-level directory structure
            import os
            items = os.listdir(self.workspace)
            structure = "\n".join(f"  - {item}" for item in sorted(items[:20]))
        except Exception:
            structure = "  (unable to read)"
        
        return f"""
## Working Environment

**Working directory**: {self.workspace}

**Top-level directory structure**:
{structure}

**Available tools**:
{chr(10).join(f"  - {name}: {tool.description[:60]}" for name, tool in self.tool_registry.tools.items())}

**Tip**: Use the list_files and read_file tools to explore the project structure.
Use read_file to read AGENTS.md to understand project conventions.
"""
    
    def execute(self, task: str, max_iterations: int = 20) -> dict:
        """
        Execute a task (with full Harness protection)
        
        Returns:
            {
                "success": bool,
                "result": str,
                "iterations": int,
                "validation": ValidationResult,
                "context_stats": ContextStats,
            }
        """
        print(f"\n{'='*60}")
        print(f"🎯 Task: {task}")
        print(f"{'='*60}")
        
        self.context_manager.add_message("user", task)
        
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            print(f"\n--- Iteration {iteration}/{max_iterations} ---")
            
            # Display context health status
            stats = self.context_manager.get_stats()
            status_icon = {"healthy": "🟢", "warning": "🟡", "danger": "🔴"}[stats.status]
            print(f"Context status: {status_icon} {stats.utilization:.1%} ({stats.total_tokens} tokens)")
            
            # Call LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.context_manager.get_messages(),
                tools=self.tool_registry.get_tool_definitions(),
                tool_choice="auto",
            )
            
            message = response.choices[0].message
            
            # Check for tool calls
            if message.tool_calls:
                # Write the assistant message (with tool_calls structure) into context as-is,
                # preserving each tool_call's id so subsequent tool messages can reference it
                self.context_manager.add_message(
                    "assistant",
                    content=message.content,
                    tool_calls=[tc.model_dump() for tc in message.tool_calls],
                )
                
                # Execute tool calls
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    
                    print(f"  🔧 Calling tool: {tool_name}({list(tool_args.keys())})")
                    
                    # Doom loop detection (for write file operations)
                    if tool_name == "write_file":
                        file_path = tool_args.get("path", "")
                        warning = self.loop_detector.record_edit(file_path)
                        
                        
                        if warning:
                            # Inject loop warning
                            print(f"  ⚠️ Loop detection: {file_path} has been edited {warning.edit_count} times")
                            self.context_manager.add_message("system", warning.suggestion)
                    
                    # Execute tool
                    try:
                        result = self.tool_registry.call(tool_name, **tool_args)
                    except Exception as e:
                        result = f"Tool execution error: {str(e)}"
                    
                    # Add result to context, including tool_call_id to associate with the tool call
                    self.context_manager.add_message(
                        "tool",
                        str(result)[:2000],
                        tool_call_id=tool_call.id,
                    )
                
            else:
                # No tool calls — Agent is outputting a text response
                content = message.content or ""
                self.context_manager.add_message("assistant", content)
                print(f"  💬 Agent: {content[:200]}...")
                
                # Check if claiming task completion
                completion_signals = [
                    "task complete", "task completed", "successfully completed",
                    "done", "finished", "all done",
                ]
                if any(signal in content.lower() for signal in completion_signals):
                    print("\n🔍 Task completion signal detected, running mandatory validation...")
                    
                    validation = self.validation_gate.validate()
                    
                    if validation.passed:
                        print("✅ Validation passed! Task successfully completed.")
                        return {
                            "success": True,
                            "result": content,
                            "iterations": iteration,
                            "validation": validation,
                            "context_stats": self.context_manager.get_stats(),
                            "tool_audit": self.tool_registry.get_audit_summary(),
                        }
                    else:
                        # Validation failed: inject failure info and request fix
                        print(f"❌ Validation failed, requesting fix:")
                        print(validation.failure_report)
                        
                        fix_prompt = f"""
Validation failed — the task is not truly complete! Please fix the following issues:

{validation.failure_report}

Please:
1. Carefully read the error messages above
2. Fix all issues
3. Re-run tests and lint to confirm they pass
4. Only declare the task complete after all validations pass
"""
                        self.context_manager.add_message("user", fix_prompt)
        
        # Exceeded maximum iterations
        print(f"\n⚠️ Exceeded maximum iterations ({max_iterations})")
        return {
            "success": False,
            "result": f"Task not completed after {max_iterations} iterations",
            "iterations": iteration,
            "validation": None,
            "context_stats": self.context_manager.get_stats(),
            "tool_audit": self.tool_registry.get_audit_summary(),
        }
```

---

## Step 7: Run the Demo

This step calls a live model and may incur charges. Run `python -m pip install openai tiktoken pytest ruff` in the environment you use for the script. Set `OPENAI_API_KEY` locally and set `OPENAI_MODEL` to a model available to your account that supports tools in Chat Completions.

```python
# demo.py

import os
from agent import HarnessAgent

def main():
    # Configuration
    workspace = os.path.join(os.path.dirname(__file__), "sample_project")
    api_key = os.environ.get("OPENAI_API_KEY")
    
    # Create Harness Agent
    agent = HarnessAgent(
        workspace=workspace,
        api_key=api_key,
        model=os.environ["OPENAI_MODEL"],
    )
    
    # Execute task
    task = """
    Please implement the following functions in src/utils/math_helpers.py:
    
    1. `factorial(n: int) -> int`: compute factorial (n >= 0), raise ValueError when n < 0
    2. `fibonacci(n: int) -> int`: return the nth Fibonacci number (0-indexed), raise ValueError when n < 0
    
    Requirements:
    - Include complete type annotations
    - Include Google-style docstrings
    - Write unit tests in tests/test_math_helpers.py, covering normal cases and edge cases
    """
    
    result = agent.execute(task)
    
    # Display results
    print("\n" + "="*60)
    print("📊 Execution Report")
    print("="*60)
    print(f"Status: {'✅ Success' if result['success'] else '❌ Failed'}")
    print(f"Iterations: {result['iterations']}")
    
    if result.get("context_stats"):
        stats = result["context_stats"]
        print(f"Final context utilization: {stats.utilization:.1%}")
    
    if result.get("tool_audit"):
        print(f"\n{result['tool_audit']}")
    
    if result.get("validation"):
        v = result["validation"]
        print(f"\nValidation result: {'✅ Passed' if v.passed else '❌ Failed'}")
        if v.failures:
            print(f"Failure reason: {v.failure_report}")

if __name__ == "__main__":
    main()
```

---

## Observing Key Metrics

When running, you should observe the following key metrics to evaluate the effectiveness of the Harness system:

```python
# harness/observability.py

class HarnessObservabilityDashboard:
    """
    Harness observability dashboard
    
    Six core metrics (based on Harness Engineering best practices):
    """
    
    METRICS = {
        "context_utilization": "Context window utilization (example target: always < 70%)",
        "iterations_per_task": "Iterations per task (example target: < 10)",
        "validation_pass_rate": "First-pass validation rate (example target: > 80%)",
        "compression_trigger_count": "Context compression trigger count (fewer is better)",
        "tool_call_success_rate": "Tool call success rate (example target: > 95%)",
        "task_completion_latency": "Task completion latency (seconds)",
    }
    
    def print_dashboard(self, agent_stats: dict) -> None:
        """Print the observability dashboard"""
        print("\n" + "="*50)
        print("📊 Harness Observability Dashboard")
        print("="*50)
        
        for metric, description in self.METRICS.items():
            value = agent_stats.get(metric, "N/A")
            print(f"  {metric}: {value}")
            print(f"  └─ {description}")
            print()
```

---

## Summary

You just built a Harness system with the following capabilities:

| Component | Implemented Features |
|-----------|---------------------|
| **Context Manager** | Monitors usage and attempts compression at 40% in this example |
| **Tool Registry** | Tiered permissions, path traversal protection, audit log |
| **Validation Gate** | Checks pytest and Ruff exit codes and compares existing test files |
| **Doom Loop Detector** | Monitors repeated edits to the same file; injects "try a different approach" suggestions |
| **Observability** | Six core metric tracking |

---

## Further Reading

To further improve your Harness system, consider:

1. **Add entropy governance** (Pillar 5 from Section 8.2): automatically scan the codebase weekly and create cleanup PRs
2. **Multi-Agent context isolation** (Pillar 4 from Section 8.2): when you start building multi-Agent systems
3. **AGENTS.md consistency checks** (Section 8.3): add `AGENTS.md` validation to your CI/CD pipeline

---

*Next chapter: [Chapter 9 Skill System](../chapter_skill/README.md)*