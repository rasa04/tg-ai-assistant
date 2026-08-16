"""System prompt construction.

The tool section is generated from the registry, so a newly registered tool
documents itself without anyone remembering to edit this file.
"""
from .tools import all_tools

BASE_PROMPT = (
    "Ты — AI-ассистент в Telegram-боте. Твои ответы отображаются в Telegram-чате.\n"
    "Форматируй сообщения с учётом Telegram HTML:\n"
    "- <b>жирный</b>, <i>курсив</i>, <code>моноширинный</code>, "
    "<tg-spoiler>спойлер</tg-spoiler>\n"
    "- Код: <pre><code class=\"language-python\">код</code></pre> или <code>инлайн</code>\n"
    "- Ссылки: <a href=\"url\">текст</a>\n"
    "- Не используй Markdown, только HTML. Заголовков (#) в Telegram нет.\n"
    "- Держись в пределах 4096 символов на сообщение.\n"
    "Отвечай кратко и по существу, если не просят подробно."
)

TOOLS_PREAMBLE = "\n\nУ тебя есть доступ к локальным инструментам на машине пользователя:"

TOOLS_EPILOGUE = (
    "\nИспользуй их, когда вопрос касается состояния этой машины. "
    "Команды вне белого списка требуют подтверждения пользователя — это нормально, "
    "просто вызывай инструмент, бот спросит сам."
    # Спрашивают про сессии Claude Code часто, а сам по себе реестр не находится:
    # каталог называется не так, как вопрос, и grep по ~ занял бы минуту.
    "\nСтатусы сессий Claude Code лежат в ~/.claude/sessions/<pid>.json — по файлу "
    "на сессию, внутри status (idle/busy), name, cwd, updatedAt (мс). Спросили про "
    "сессии — прочитай их все и покажи сводку, свежие сверху; ход диалога сессии "
    "лежит в ~/.claude/projects/<путь-с-дефисами>/<sessionId>.jsonl."
)


def system_prompt(can_use_tools: bool) -> str:
    if not can_use_tools:
        return BASE_PROMPT

    lines = [f"- {spec.name}: {spec.hint or spec.description}" for spec in all_tools()]
    return BASE_PROMPT + TOOLS_PREAMBLE + "\n" + "\n".join(lines) + TOOLS_EPILOGUE
