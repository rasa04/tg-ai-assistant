"""Claude through the local `claude` CLI - the subscription, not the API.

The API refuses a subscription token from anything that is not Claude Code (see
`claude.py`), but the CLI on this host *is* Claude Code, and it answers on the
subscription's own window. So the bot shells out to it.

**The bot's tools are not available here.** The CLI speaks its own agent
protocol, not OpenAI function calls, so `tools` is ignored - `supports_tools`
is False, and the system prompt stops advertising what this turn cannot run.

**The CLI's own tools are.** By the owner's decision: Claude Code carries its
own permission classifier, and on this provider that classifier is the guard -
`tools/guards.py` never sees these calls. What follows from that, plainly: a
message here reaches the host, nothing shows a confirmation card, and whatever
the CLI did inside itself lands in its own transcript rather than in `bot.log`.

Only accounts that can open the model picker - AUTHORIZED_USERS - can select
this provider. Anyone else the bot answers stays on the default one.
"""
import asyncio
import json
import logging
import os
import shutil
import time
from typing import List, Optional

from .base import AIProvider, ChatResult

logger = logging.getLogger(__name__)

# Aliases, not pinned ids: the CLI resolves each to the current model, so this
# list does not rot with every release. An alias the plan does not cover fails
# at call time with the CLI's own message, which says more than a guess here.
MODELS = ('opus', 'sonnet', 'haiku', 'fable')

EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')

ROLE_LABEL = {'user': 'Пользователь', 'assistant': 'Ассистент'}

# Не settings.provider_timeout: та цифра описывает HTTP-запрос, а здесь локальный
# агент, который сначала думает (на `max` заметно дольше), а теперь ещё и работает
# инструментами. Замеры на этой машине: чистый ответ 10-13с, из каталога проекта
# вдвое дольше, с инструментами - сколько займёт работа.
TIMEOUT = 180.0

# Домашний каталог, а не каталог бота: инструменты должны доставать до файлов
# пользователя, а не до исходников бота, которые к чату отношения не имеют.
WORKDIR = os.path.expanduser('~')


def flatten(messages: List[dict]) -> tuple[str, str]:
    """Splits the shared history into (system prompt, one prompt string).

    The CLI takes a single prompt, so the dialogue is labelled inside it. Tool
    turns left by another provider are dropped: this one has no tools, and a
    half-transcribed tool block reads as noise to the model.
    """
    system = "\n\n".join(
        m.get('content') or '' for m in messages if m.get('role') == 'system'
    )
    lines = [
        f"{ROLE_LABEL[m['role']]}: {m.get('content')}"
        for m in messages
        if m.get('role') in ROLE_LABEL and m.get('content') and not m.get('tool_calls')
    ]
    return system, "\n\n".join(lines)


class ClaudeCodeProvider(AIProvider):
    name = "claude-code"
    preferred_models = MODELS
    supports_tools = False

    @classmethod
    def find_api_key(cls) -> Optional[str]:
        """The binary is the credential: the subscription lives inside the CLI.

        Returning its path keeps this provider inside the same startup loop as
        the ones that need a key - no special case in build_providers().
        """
        return shutil.which('claude')

    async def initialize(self) -> None:
        await self.resolve_default_model()

    async def close(self) -> None:
        """Nothing to close: every call is its own process."""

    async def fetch_models(self) -> List[str]:
        # The CLI has no listing command, and probing four aliases at startup
        # would spend subscription quota to learn what the help page states.
        return list(MODELS)

    async def chat_completion(
        self, messages: List[dict], model: str,
        tools: Optional[List[dict]] = None, effort: str = "",
    ) -> ChatResult:
        system, prompt = flatten(messages)
        if not prompt:
            return ChatResult(error="Claude Code: пустой запрос")

        argv = [
            '-p', prompt,
            '--model', model,
            '--output-format', 'json',
            # Решает встроенный классификатор Claude Code. Без явного режима в
            # print-режиме подтверждать некому, и CLI отвечает «команда требует
            # вашего одобрения» вместо того, чтобы сделать работу - проверено.
            '--permission-mode', 'auto',
        ]
        if system:
            argv += ['--append-system-prompt', system]
        if effort:
            argv += ['--effort', effort]

        # Тот же приём, что в tools/sessions.py: с ANTHROPIC_* в окружении CLI
        # возьмёт ключ бота вместо подписки - ровно то, от чего этот провайдер
        # и уходит.
        env = {k: v for k, v in os.environ.items() if not k.startswith('ANTHROPIC_')}
        started = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            self.api_key, *argv,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env=env, cwd=WORKDIR, start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=TIMEOUT)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            # Без этой строки таймаут не оставлял в логе ничего, и разбираться
            # приходилось по памяти пользователя.
            logger.warning(
                'claude CLI timed out after %.0fs (model=%s, effort=%s, prompt=%d chars)',
                TIMEOUT, model, effort or 'default', len(prompt),
            )
            return ChatResult(error=f"Claude Code не ответил за {TIMEOUT:.0f}с")

        if proc.returncode != 0:
            detail = (stderr or b'').decode('utf-8', 'replace').strip()[:200]
            logger.warning('claude CLI exited %s: %s', proc.returncode, detail)
            return ChatResult(error=f"Claude Code: {detail or 'вызов не удался'}")

        try:
            envelope = json.loads(stdout.decode('utf-8', 'replace'))
        except json.JSONDecodeError:
            return ChatResult(error="Claude Code вернул не JSON")

        if envelope.get('is_error'):
            return ChatResult(error=f"Claude Code: {str(envelope.get('result'))[:200]}")

        logger.info(
            'claude CLI answered in %.1fs (model=%s, effort=%s)',
            time.monotonic() - started, model, effort or 'default',
        )
        usage = envelope.get('usage') or {}
        return ChatResult(
            text=str(envelope.get('result') or ''),
            tokens=(usage.get('input_tokens') or 0) + (usage.get('output_tokens') or 0),
        )
