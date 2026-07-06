"""Generic, model-agnostic tool protocol (OpenAI tool-calling, which OpenRouter implements for every
provider). A Tool wraps a python callable with a name, description, and JSON-schema args.

`fs_tools(sandbox)` returns the generic file/exec tools bound to one worker's Sandbox. Provisioned
tools (web_search, fetch_url, fetch_dataset, run_bio_tool — §5 zone 2) are added later, where needed.
"""
from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    schema: dict          # JSON schema for the tool's parameters
    run: Callable         # run(**args) -> str

    def spec(self):
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.schema}}


def fs_tools(sandbox):
    """Generic file + exec tools, confined to `sandbox`'s workspace."""
    return [
        Tool("read_file", "Read a text file from the workspace.",
             {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
             sandbox.read_file),
        Tool("list_dir", "List files in a workspace directory (default '.').",
             {"type": "object", "properties": {"path": {"type": "string"}}},
             sandbox.list_dir),
        Tool("write_file", "Write text/code to a workspace file.",
             {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
              "required": ["path", "content"]},
             sandbox.write_file),
        Tool("run_python", "Run a python file in the workspace (sandboxed subprocess + timeout). Returns stdout/stderr.",
             {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
             sandbox.run_python),
        Tool("run_shell", "Run a shell command in the workspace (subprocess + timeout; network/destructive blocked).",
             {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
             sandbox.run_shell),
    ]
