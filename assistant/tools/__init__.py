"""Local tools available to authorized users.

Importing the modules below is what registers them; drop a new module in this
package, import it here, and it becomes available everywhere.
"""
from .registry import (  # noqa: F401
    ToolContext,
    ToolSpec,
    all_tools,
    execute_tool,
    tool,
    tool_schemas,
)
from . import files, shell, system  # noqa: F401  (registers the tools)

__all__ = [
    "ToolContext",
    "ToolSpec",
    "all_tools",
    "execute_tool",
    "tool",
    "tool_schemas",
]
