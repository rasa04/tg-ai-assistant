"""Tool registry.

Adding a tool means writing one async function in this package and decorating
it with `@tool(...)`. It is then automatically offered to every provider,
listed in the system prompt, and callable by the agent loop - nothing else
needs editing.

    @tool(
        name="get_weather",
        hint="узнать погоду",
        description="Return the current weather for a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    async def get_weather(args: dict, ctx: ToolContext) -> dict:
        return {"temperature": ...}

A tool returns a JSON-serialisable dict. Returning
`{"confirmation_required": True, "command": ...}` suspends the turn and asks
the user to approve before the tool runs again with `ctx.confirmed = True`.
"""
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

EMPTY_SCHEMA = {"type": "object", "properties": {}}


@dataclass
class ToolContext:
    """Who asked for the tool run, and whether they already approved it.

    Deliberately no bot handle: this package imports nothing from telegram,
    and a slot for one is how the first tool acquires a transport dependency.

    `chat_id` is where the answer will be published, which is a separate
    question from who asked: in a group the two differ and everyone reads the
    result. `tainted` is set by a tool that brought back text somebody else
    wrote - from there on the turn needs a human in front of every tool call,
    because that text is now model input.

    Both default to the safe answer, so a caller that forgets them loses
    access rather than gains it.
    """
    user_id: Optional[int] = None
    confirmed: bool = False
    chat_id: Optional[int] = None
    tainted: bool = False


ToolHandler = Callable[[dict, ToolContext], Awaitable[dict]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: ToolHandler
    parameters: dict = field(default_factory=lambda: dict(EMPTY_SCHEMA))
    hint: str = ""

    def schema(self) -> dict:
        """OpenAI-style function schema; providers adapt it to their own format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_REGISTRY: Dict[str, ToolSpec] = {}


def tool(
    *,
    name: str,
    description: str,
    parameters: Optional[dict] = None,
    hint: str = "",
) -> Callable[[ToolHandler], ToolHandler]:
    def decorator(handler: ToolHandler) -> ToolHandler:
        if name in _REGISTRY:
            raise ValueError(f'Tool {name!r} is already registered')
        _REGISTRY[name] = ToolSpec(
            name=name,
            description=description,
            handler=handler,
            parameters=parameters or dict(EMPTY_SCHEMA),
            hint=hint,
        )
        return handler

    return decorator


def all_tools() -> List[ToolSpec]:
    return list(_REGISTRY.values())


def tool_schemas() -> List[dict]:
    return [spec.schema() for spec in _REGISTRY.values()]


async def execute_tool(name: str, args: dict, ctx: ToolContext) -> dict:
    """Runs a registered tool, turning any failure into a result the model can read."""
    spec = _REGISTRY.get(name)
    if spec is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return await spec.handler(args or {}, ctx)
    except Exception as exc:
        logger.warning('Tool %s failed: %s: %s', name, type(exc).__name__, exc)
        return {"error": f"{type(exc).__name__}: {exc}"}
