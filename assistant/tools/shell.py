"""Shell execution tool."""
import asyncio
import logging
import os
import signal

from ..config import settings
from .guards import is_command_allowed, is_owner, touches_claude
from .registry import ToolContext, tool

logger = logging.getLogger(__name__)

MAX_STDOUT = 5_000
MAX_STDERR = 2_000


async def communicate(proc, timeout: float):
    """Output of a process started with start_new_session, or None on timeout.

    The kill goes to the process group: the point of start_new_session is that
    a timed-out command cannot leave children running.
    """
    try:
        return await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        await proc.wait()
        return None


async def run_command(command: str, timeout: int) -> dict:
    """Runs a command in its own session so a timeout can kill the whole tree."""
    proc = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    output = await communicate(proc, timeout)
    if output is None:
        return {"error": f"Команда прервана по таймауту ({timeout}с)"}
    stdout, stderr = output

    return {
        "stdout": stdout.decode('utf-8', 'replace')[-MAX_STDOUT:],
        "stderr": stderr.decode('utf-8', 'replace')[-MAX_STDERR:],
        "returncode": proc.returncode,
    }


@tool(
    name="run_shell",
    hint="выполнить команду в оболочке",
    description=(
        "Execute a shell command on the host and return stdout/stderr. "
        "Read-only diagnostics run immediately; anything else asks the user "
        "for confirmation first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute"},
            "timeout": {"type": "integer", "description": "Timeout in seconds (max 120)"},
        },
        "required": ["command"],
    },
)
async def run_shell(args: dict, ctx: ToolContext) -> dict:
    command = (args.get("command") or "").strip()
    if not command:
        return {"error": "Пустая команда"}

    try:
        timeout = int(args.get("timeout") or settings.shell_timeout_default)
    except (TypeError, ValueError):
        timeout = settings.shell_timeout_default
    # The model chooses this value, so it cannot be trusted to be sane.
    timeout = max(1, min(timeout, settings.shell_timeout_max))

    # Before everything else, and never behind `if ctx.confirmed`: without this
    # the owner-only session tools are decorative, because `claude -p ...
    # --allowedTools SendMessage` and `cat ~/.claude/sessions/*.json` do the
    # same job from here - the first through a confirmation the requester
    # approves themselves, the second with no confirmation at all.
    if touches_claude(command) and not is_owner(ctx):
        logger.info('Claude-scoped shell command refused for user %s', ctx.user_id)
        return {"error": "Claude Code доступен только владельцу бота, в личном чате"}

    if not ctx.confirmed and not is_command_allowed(command):
        return {"confirmation_required": True, "command": command, "timeout": timeout}

    return await run_command(command, timeout)
