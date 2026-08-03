"""File system tools, restricted to the allowed roots."""
import asyncio
import os
from pathlib import Path

from .guards import is_path_allowed, is_write_allowed
from .registry import ToolContext, tool

MAX_READ_BYTES = 10_000
MAX_LISTED_ITEMS = 100


@tool(
    name="read_file",
    hint="прочитать файл",
    description=(
        "Read the contents of a file, from the beginning by default. "
        "Pass a negative offset to read the tail of a log instead."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path to read"},
            "offset": {
                "type": "integer",
                "description": (
                    "Start position in bytes; negative counts from the end "
                    "(-2000 reads the last 2000 bytes)"
                ),
            },
        },
        "required": ["path"],
    },
)
async def read_file(args: dict, ctx: ToolContext) -> dict:
    path = args.get("path") or ""
    if not is_path_allowed(path):
        return {"error": f"Путь не разрешён: {path}"}

    try:
        offset = int(args.get("offset") or 0)
    except (TypeError, ValueError):
        offset = 0

    # Seek rather than read-then-slice: the allowed roots hold multi-GB dumps
    # and disk images, the model picks the path, and reading one whole into a
    # str to return 10 kB of it is how the process gets OOM-killed - taking
    # every other dialogue down with it.
    def _read() -> dict:
        target = Path(path).expanduser()
        size = target.stat().st_size
        start = offset if offset >= 0 else max(0, size + offset)
        with target.open('rb') as handle:
            handle.seek(start)
            chunk = handle.read(MAX_READ_BYTES)
        return {
            # A negative offset can land mid-codepoint; one U+FFFD at the front
            # beats holding the file in memory to count characters.
            "content": chunk.decode('utf-8', 'replace'),
            "offset": start,
            "truncated": start + len(chunk) < size,
        }

    return await asyncio.to_thread(_read)


@tool(
    name="write_file",
    hint="записать файл",
    description="Write content to a file",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path to write"},
            "content": {"type": "string", "description": "Content to write"},
        },
        "required": ["path", "content"],
    },
)
async def write_file(args: dict, ctx: ToolContext) -> dict:
    path = args.get("path") or ""
    content = args.get("content") or ""
    if not is_path_allowed(path):
        return {"error": f"Путь не разрешён: {path}"}
    if not is_write_allowed(path):
        return {"error": "Запрещено изменять собственные файлы бота"}

    target = Path(path).expanduser()
    # Overwriting destroys work exactly like `rm` does, and `rm` asks. Creating
    # a new file does not, so only the overwrite goes through confirmation.
    if not ctx.confirmed and target.exists():
        return {
            "confirmation_required": True,
            "command": f"перезаписать {target} ({target.stat().st_size} байт)",
        }

    def _write() -> dict:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8')
        return {"success": True, "bytes": len(content.encode('utf-8'))}

    return await asyncio.to_thread(_write)


@tool(
    name="list_dir",
    hint="список файлов в директории",
    description="List directory contents",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Directory path"}},
    },
)
async def list_dir(args: dict, ctx: ToolContext) -> dict:
    path = args.get("path") or "."
    if not is_path_allowed(path):
        return {"error": f"Путь не разрешён: {path}"}

    def _list() -> dict:
        items = sorted(os.listdir(Path(path).expanduser()))
        return {
            "path": path,
            "items": items[:MAX_LISTED_ITEMS],
            "truncated": len(items) > MAX_LISTED_ITEMS,
        }

    return await asyncio.to_thread(_list)
