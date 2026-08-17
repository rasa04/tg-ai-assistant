"""The Telegram-facing layer: message flow, commands, menus, confirmation."""
import asyncio
import contextlib
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from telegram.error import BadRequest

from assistant import state
from assistant.access import chat_cache, rate_limit_buckets
from assistant.handlers import commands, confirm, errors, messages, models, turn
from assistant.providers.base import ChatResult
from assistant.tools import tool
from assistant.tools.registry import _REGISTRY
from fakes import (
    FakeBot, FakeContext, FakeMessage, FakeProvider, FakeQuery, FakeUpdate,
    authorized, run,
)

NOW = lambda: datetime.now(timezone.utc)  # noqa: E731

# The token deliver() puts on the buttons and into the parked calls, so a tap
# on a superseded card cannot approve whatever replaced it.
TOKEN = "t1"


def tool_call(command: str = "rm -rf /tmp/x", call_id: str = "a") -> dict:
    return {"id": call_id, "type": "function", "function": {
        "name": "run_shell", "arguments": '{"command": "%s"}' % command}}


class FlowTestCase(unittest.TestCase):
    """Rate limit and chat cache are module-level singletons; without this the
    order of tests decides whether they pass."""

    def setUp(self):
        rate_limit_buckets.clear()
        chat_cache.clear()


class TestMessageFlow(FlowTestCase):
    def send(self, message, context=None, user_id=1, chat_id=1):
        context = context or FakeContext()
        update = FakeUpdate(message, user_id=user_id, chat_id=chat_id)
        with authorized(user_id):
            run(messages.handle_message(update, context))
        return context

    def test_answer_reaches_the_user_and_history(self):
        message = FakeMessage("привет", date=NOW())
        context = self.send(message)
        self.assertEqual(message.replies, ["ответ"])
        roles = [m["role"] for m in state.get_history(context, 1)]
        self.assertEqual(roles, ["system", "user", "assistant"])

    def test_stale_backlog_is_ignored_after_a_restart(self):
        old = NOW() - timedelta(seconds=10_000)
        message = FakeMessage("старое", date=old)
        self.send(message)
        self.assertEqual(message.replies, [])

    def test_message_without_text_or_user_is_dropped(self):
        context = FakeContext()
        run(messages.handle_message(FakeUpdate(None), context))
        run(messages.handle_message(FakeUpdate(FakeMessage(), user_id=None), context))

    def test_empty_text_produces_no_turn(self):
        message = FakeMessage("   ", date=NOW())
        self.send(message)
        self.assertEqual(message.replies, [])

    def test_stranger_in_a_foreign_chat_is_ignored(self):
        message = FakeMessage("эй", date=NOW())
        context = FakeContext(bot=FakeBot(member_status='left'))
        update = FakeUpdate(message, user_id=99, chat_id=-100)
        with authorized(1):
            run(messages.handle_message(update, context))
        self.assertEqual(message.replies, [])

    def test_rate_limit_answers_once_then_refuses(self):
        context = FakeContext()
        with authorized(1):
            for _ in range(settings_limit() + 1):
                message = FakeMessage("ещё", date=NOW())
                run(messages.handle_message(FakeUpdate(message), context))
        self.assertIn("Слишком много запросов", message.replies[0])

    def test_a_new_message_cancels_a_parked_confirmation(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call()], TOKEN)
        self.send(FakeMessage("не про это", date=NOW()), context)
        self.assertIsNone(state.peek_pending(context, 1))

    def test_confirmation_word_resumes_instead_of_starting_a_turn(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call("printf ok")], TOKEN)
        message = FakeMessage("нет", date=NOW())
        self.send(message, context)
        self.assertIn("отменено", message.replies[0].lower())

    def test_group_message_needs_a_mention(self):
        message = FakeMessage("всем привет", date=NOW(), chat_id=-100)
        context = FakeContext()
        update = FakeUpdate(message, user_id=1, chat_id=-100)
        with authorized(1):
            run(messages.handle_message(update, context))
        self.assertEqual(message.replies, [])

    def test_mention_in_a_group_is_answered(self):
        text = "@rickbot что там"
        entity = SimpleNamespace(type="mention", offset=0, length=8)
        message = FakeMessage(text, date=NOW(), entities=[entity], chat_id=-100)
        context = FakeContext()
        update = FakeUpdate(message, user_id=1, chat_id=-100)
        with authorized(1):
            run(messages.handle_message(update, context))
        self.assertEqual(message.replies, ["ответ"])

    def test_reply_to_the_bot_counts_as_addressed(self):
        reply_to = SimpleNamespace(from_user=SimpleNamespace(id=42))
        message = FakeMessage("а подробнее?", date=NOW(),
                              reply_to_message=reply_to, chat_id=-100)
        context = FakeContext()
        with authorized(1):
            run(messages.handle_message(FakeUpdate(message, chat_id=-100), context))
        self.assertEqual(message.replies, ["ответ"])

    def test_a_bare_yes_in_a_group_confirms_nothing(self):
        # Confirming is the most privileged thing the bot does, and it was the
        # one path that skipped the addressing rule: "да" typed at a colleague,
        # no mention, no reply, used to run the parked command.
        context = FakeContext()
        state.set_pending(context, 1, [tool_call("printf ok")], TOKEN)
        message = FakeMessage("да", date=NOW(), chat_id=-100)
        with authorized(1):
            run(messages.handle_message(
                FakeUpdate(message, user_id=1, chat_id=-100), context))
        self.assertEqual(message.replies, [])
        self.assertIsNotNone(state.peek_pending(context, 1))

    def test_a_yes_replying_to_the_bot_in_a_group_still_confirms(self):
        # The ⚠️ card is the bot's own message, so answering it is addressed.
        context = FakeContext()
        state.set_pending(context, 1, [tool_call("printf ok")], TOKEN)
        reply_to = SimpleNamespace(from_user=SimpleNamespace(id=42))
        message = FakeMessage("да", date=NOW(), chat_id=-100,
                              reply_to_message=reply_to)
        with authorized(1):
            run(messages.handle_message(
                FakeUpdate(message, user_id=1, chat_id=-100), context))
        self.assertEqual(message.replies, ["ответ"])

    def test_the_system_prompt_is_rebuilt_every_turn(self):
        # It is a function of the tool registry and of who is authorized, while
        # the history holding it is pickled to disk. Seeded once, a newly
        # registered tool never reached a dialogue that had already started -
        # even though run_turn sends its schema from the very next turn.
        context = FakeContext()
        self.send(FakeMessage("привет", date=NOW()), context)
        before = state.get_history(context, 1)[0]["content"]

        @tool(name="probe_tool", hint="проверка", description="probe")
        async def _probe(args, ctx):
            return {}

        try:
            self.send(FakeMessage("ещё раз", date=NOW()), context)
            after = state.get_history(context, 1)[0]["content"]
        finally:
            _REGISTRY.pop("probe_tool", None)

        self.assertNotIn("probe_tool", before)
        self.assertIn("probe_tool", after)

    def test_text_mention_of_the_bot_counts_too(self):
        entity = SimpleNamespace(type="text_mention", offset=0, length=4,
                                 user=SimpleNamespace(id=42))
        message = FakeMessage("бот, ау", date=NOW(), entities=[entity], chat_id=-100)
        context = FakeContext()
        with authorized(1):
            run(messages.handle_message(FakeUpdate(message, chat_id=-100), context))
        self.assertEqual(message.replies, ["ответ"])


def settings_limit() -> int:
    from assistant.config import settings
    return settings.max_requests_per_window


class TestTurnDelivery(unittest.TestCase):
    def test_confirmation_parks_calls_and_shows_the_command(self):
        context = FakeContext()
        message = FakeMessage()
        result = SimpleNamespace(text="", confirm="rm -rf /tmp/x",
                                 pending=[tool_call()], tokens=7)
        run(turn.deliver(message, context, 1, result))

        self.assertIn("rm -rf /tmp/x", message.replies[0])
        self.assertEqual(state.peek_pending(context, 1)['calls'], result.pending)
        self.assertEqual(state.total_tokens(context), 7)

    def test_plain_answer_is_sent_as_text(self):
        context, message = FakeContext(), FakeMessage()
        result = SimpleNamespace(text="готово", confirm=None, pending=[], tokens=0)
        run(turn.deliver(message, context, 1, result))
        self.assertEqual(message.replies, ["готово"])

    def test_a_confirmation_nobody_could_see_is_never_armed(self):
        # Telegram rejects a reply over 4096 chars. Parking before sending left
        # a live confirmation with nothing on screen describing it, and a later
        # "да" ran it blind.
        class Failing(FakeMessage):
            async def reply_text(self, text, **kwargs):
                raise BadRequest("Message is too long")

        context, message = FakeContext(), Failing()
        result = SimpleNamespace(text="", confirm="rm -rf /tmp/x",
                                 pending=[tool_call()], tokens=0)
        with self.assertRaises(BadRequest):
            run(turn.deliver(message, context, 1, result))
        self.assertIsNone(state.peek_pending(context, 1))


class TestConfirmCallback(unittest.TestCase):
    def test_button_without_anything_pending(self):
        query = FakeQuery(f"tool_confirm:yes:{TOKEN}")
        run(confirm.confirm_callback(FakeUpdate(callback_query=query), FakeContext()))
        self.assertEqual(query.answers, ["Нечего подтверждать"])

    def test_expired_request_is_refused(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call()], TOKEN)
        context.chat_data['pending'][1]['ts'] = 0.0  # long ago
        query = FakeQuery(f"tool_confirm:yes:{TOKEN}")
        run(confirm.confirm_callback(FakeUpdate(callback_query=query), context))
        self.assertEqual(query.answers, ["Запрос устарел"])
        self.assertIsNone(state.peek_pending(context, 1))

    def test_denial_reports_and_resumes(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call()], TOKEN)
        query = FakeQuery(f"tool_confirm:no:{TOKEN}")
        with authorized(1):
            run(confirm.confirm_callback(FakeUpdate(callback_query=query), context))
        self.assertTrue(query.markup_removed)
        self.assertIn("отменено", query.message.replies[0].lower())

    def test_approval_runs_the_command(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call("printf ok")], TOKEN)
        query = FakeQuery(f"tool_confirm:yes:{TOKEN}")
        with authorized(1):
            run(confirm.confirm_callback(FakeUpdate(callback_query=query), context))
        self.assertEqual(query.answers, ["Выполняю…"])
        self.assertEqual(query.message.replies, ["ответ"])

    def test_expired_text_confirmation_is_not_consumed(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call()], TOKEN)
        context.chat_data['pending'][1]['ts'] = 0.0
        update = FakeUpdate(FakeMessage("да"))
        self.assertFalse(run(confirm.handle_text_confirmation(update, context, 1)))

    def test_a_typed_yes_runs_the_command(self):
        # The suite had button-approve, button-deny and text-deny; without this
        # cell `approved = word in CONFIRM_WORDS` could be pinned to False and
        # every verbal approval would silently become a denial, all green.
        context = FakeContext()
        state.set_pending(context, 1, [tool_call("printf ok")], TOKEN)
        message = FakeMessage("да")
        with authorized(1):
            consumed = run(confirm.handle_text_confirmation(
                FakeUpdate(message), context, 1))
        self.assertTrue(consumed)
        self.assertEqual(message.replies, ["ответ"])

    def test_a_button_from_a_superseded_prompt_approves_nothing(self):
        # The old card keeps its keyboard on screen - only the one actually
        # answered is stripped - so without the token it would approve whatever
        # is parked now, not the command printed on it.
        context = FakeContext()
        state.set_pending(context, 1, [tool_call("rm -rf /tmp/new")], "t2")
        query = FakeQuery(f"tool_confirm:yes:{TOKEN}")
        with authorized(1):
            run(confirm.confirm_callback(FakeUpdate(callback_query=query), context))
        self.assertIn("неактуал", query.answers[0])
        self.assertEqual(query.message.replies, [])
        # and the live confirmation is still there, untouched
        self.assertEqual(state.peek_pending(context, 1)['token'], "t2")

    def test_a_double_tap_is_answered_twice_without_crashing(self):
        # Both taps arrive as concurrent updates and both used to pass the
        # check, leaving the loser to subscript a pending the winner had
        # already consumed - a TypeError shown as "Внутренняя ошибка".
        async def scenario():
            context = FakeContext()
            state.set_pending(context, 1, [tool_call("printf ok")], TOKEN)
            queries = [FakeQuery(f"tool_confirm:yes:{TOKEN}") for _ in range(2)]
            await asyncio.gather(*(
                confirm.confirm_callback(FakeUpdate(callback_query=q), context)
                for q in queries
            ))
            return queries

        with authorized(1):
            first, second = run(scenario())
        self.assertEqual(first.answers, ["Выполняю…"])
        self.assertEqual(second.answers, ["Нечего подтверждать"])


class TestCommands(unittest.TestCase):
    def test_start_lists_providers_and_the_personal_model(self):
        context, message = FakeContext(), FakeMessage()
        run(commands.start(FakeUpdate(message), context))
        self.assertIn("fake", message.replies[0])

    def test_reset_forgets_the_dialogue(self):
        context = FakeContext()
        state.get_history(context, 1).append({"role": "user", "content": "hi"})
        message = FakeMessage()
        run(commands.reset(FakeUpdate(message), context))
        self.assertEqual(state.get_history(context, 1), [])

    def test_stats_are_admin_only(self):
        context, message = FakeContext(), FakeMessage()
        with authorized(2):
            run(commands.stats(FakeUpdate(message, user_id=1), context))
        self.assertEqual(message.replies, [])

    def test_stats_report_tokens(self):
        context, message = FakeContext(), FakeMessage()
        state.add_tokens(context, 1234)
        with authorized(1):
            run(commands.stats(FakeUpdate(message), context))
        self.assertIn("1,234", message.replies[0])

    def test_reload_clears_caches(self):
        provider = FakeProvider()
        context = FakeContext(providers={'fake': provider})
        message = FakeMessage()
        with authorized(1):
            run(commands.reload(FakeUpdate(message), context))
        self.assertTrue(provider.invalidated)

    def test_reload_is_admin_only(self):
        provider = FakeProvider()
        context = FakeContext(providers={'fake': provider})
        with authorized(2):
            run(commands.reload(FakeUpdate(FakeMessage()), context))
        self.assertFalse(provider.invalidated)

    def test_log_command_survives_a_service_message(self):
        run(commands.log_command(FakeUpdate(None, user_id=None, chat_id=None),
                                 FakeContext()))


class TestModelMenu(unittest.TestCase):
    def test_menu_is_admin_only(self):
        context, message = FakeContext(), FakeMessage()
        with authorized(2):
            run(models.show_model_menu(FakeUpdate(message), context))
        self.assertEqual(message.replies, [])

    def test_menu_shows_the_current_pick(self):
        context, message = FakeContext(), FakeMessage()
        with authorized(1):
            run(models.show_model_menu(FakeUpdate(message), context))
        self.assertIn("fake", message.replies[0])

    def test_callback_is_admin_only(self):
        query = FakeQuery("set_provider:fake")
        with authorized(2):
            run(models.model_callback(FakeUpdate(callback_query=query), FakeContext()))
        self.assertEqual(query.answers, ["❌ Нет прав"])

    def test_unknown_provider_is_reported(self):
        query = FakeQuery("set_provider:nope")
        with authorized(1):
            run(models.model_callback(FakeUpdate(callback_query=query), FakeContext()))
        self.assertEqual(query.answers, ["❌ Провайдер не найден"])

    def test_choosing_a_provider_stores_it_for_this_user_only(self):
        context = FakeContext()
        query = FakeQuery("set_provider:fake")
        with authorized(1):
            run(models.model_callback(FakeUpdate(callback_query=query), context))
        self.assertEqual(context.user_data['provider'], 'fake')

    def test_choosing_a_model_by_index(self):
        context = FakeContext()
        state.remember_choice(context, 'fake', 'm', ['m', 'm2'])
        query = FakeQuery("set_model:1")
        with authorized(1):
            run(models.model_callback(FakeUpdate(callback_query=query), context))
        self.assertEqual(context.user_data['model'], 'm2')

    def test_stale_model_index_asks_to_reopen(self):
        context = FakeContext()
        state.remember_choice(context, options=[])
        query = FakeQuery("set_model:7")
        with authorized(1):
            run(models.model_callback(FakeUpdate(callback_query=query), context))
        self.assertIn("устарел", query.answers[0])

    def test_back_returns_to_the_provider_list(self):
        query = FakeQuery("back_to_providers")
        with authorized(1):
            run(models.model_callback(FakeUpdate(callback_query=query), FakeContext()))
        self.assertIn("Выберите провайдера", query.edited[0])


class TestErrorHandler(unittest.TestCase):
    def make_context(self, error):
        context = FakeContext()
        context.error = error
        return context

    def test_conflict_is_logged_without_a_traceback(self):
        from telegram.error import Conflict
        run(errors.error_handler(None, self.make_context(Conflict('two bots'))))

    def test_network_error_is_downgraded_to_a_warning(self):
        from telegram.error import NetworkError
        run(errors.error_handler(None, self.make_context(NetworkError('flaky'))))

    def test_unknown_error_without_an_update_object(self):
        run(errors.error_handler(object(), self.make_context(RuntimeError('boom'))))


class TestProviderErrorInFlow(FlowTestCase):
    def test_a_broken_provider_reaches_the_chat_verbatim(self):
        broken = FakeProvider(ChatResult(error='Claude: кончились кредиты'))
        spare = FakeProvider(ChatResult(text='с запасного'), default_model='m2')
        context = FakeContext(providers={'broken': broken, 'spare': spare})
        message = FakeMessage("вопрос", date=NOW())
        with authorized(1):
            run(messages.handle_message(FakeUpdate(message), context))
        self.assertEqual(message.replies, ['⚠️ Claude: кончились кредиты'])


class TestTurnLock(FlowTestCase):
    """The lock's whole job: one dialogue answers one turn at a time."""

    def test_a_second_message_interrupts_the_first(self):
        """Уточняют обычно потому, что бот пошёл не туда - ждать полторы минуты
        чужой ответ незачем."""
        class SlowProvider(FakeProvider):
            async def chat_completion(self, messages, model, tools=None, effort=""):
                await asyncio.sleep(0.05)
                return ChatResult(text='ответ')

        context = FakeContext(providers={'fake': SlowProvider()})
        first = FakeMessage("первый", date=NOW())
        second = FakeMessage("второй", date=NOW())

        async def both():
            with authorized(1):
                started = asyncio.create_task(
                    messages.handle_message(FakeUpdate(first), context)
                )
                await asyncio.sleep(0.01)  # дать первому дойти до провайдера
                await messages.handle_message(FakeUpdate(second), context)
                with contextlib.suppress(asyncio.CancelledError):
                    await started

        asyncio.run(both())

        self.assertEqual(first.replies, [], "прерванный ход всё-таки ответил")
        self.assertIn('⏹ Прервал предыдущий запрос.', second.replies)
        self.assertIn('ответ', second.replies)

    def test_the_interrupted_turn_leaves_no_half_exchange_behind(self):
        """Оборванный ход уносит с собой свой вопрос.

        Иначе в истории остаётся user без ответа, а если ход успел позвать
        инструмент - ещё и tool_call без результата, на котором провайдеры
        отвергают следующий запрос целиком.
        """
        class SlowProvider(FakeProvider):
            async def chat_completion(self, messages, model, tools=None, effort=""):
                await asyncio.sleep(0.05)
                return self.results[0]

        context = FakeContext(providers={'fake': SlowProvider()})

        async def both():
            with authorized(1):
                started = asyncio.create_task(messages.handle_message(
                    FakeUpdate(FakeMessage("первый", date=NOW())), context
                ))
                await asyncio.sleep(0.01)
                await messages.handle_message(
                    FakeUpdate(FakeMessage("второй", date=NOW())), context
                )
                with contextlib.suppress(asyncio.CancelledError):
                    await started

        asyncio.run(both())

        history = context.chat_data['histories'][1]
        self.assertEqual([m["role"] for m in history], ["system", "user", "assistant"])
        self.assertEqual(history[1]["content"], "второй", "прерванный вопрос остался")

    def test_each_dialogue_gets_its_own_lock(self):
        context = FakeContext()
        first = state.turn_lock(context, 1, 1)
        self.assertIs(state.turn_lock(context, 1, 1), first)
        self.assertIsNot(state.turn_lock(context, 2, 1), first)
        self.assertIsNot(state.turn_lock(context, 1, 2), first)

    def test_a_dangerous_call_never_survives_the_next_message(self):
        """Старый ход не успевает припарковать `rm -rf`: следующее сообщение
        его обрывает. Раньше карточка доживала до «да», сказанного уже про
        другой ответ."""
        class SlowProvider(FakeProvider):
            def __init__(self):
                super().__init__()
                self.turns = 0

            async def chat_completion(self, messages, model, tools=None, effort=""):
                self.turns += 1
                await asyncio.sleep(0.05)
                # Only the first turn asks to run something dangerous.
                if self.turns == 1:
                    return ChatResult(tool_calls=[tool_call("rm -rf /tmp/x")])
                return ChatResult(text='ответ')

        context = FakeContext(providers={'fake': SlowProvider()})
        first = FakeMessage("почисти логи", date=NOW())
        second = FakeMessage("нет, покажи диск", date=NOW())

        async def both():
            with authorized(1):
                started = asyncio.create_task(
                    messages.handle_message(FakeUpdate(first), context)
                )
                await asyncio.sleep(0.01)
                await messages.handle_message(FakeUpdate(second), context)
                with contextlib.suppress(asyncio.CancelledError):
                    await started

        asyncio.run(both())

        self.assertEqual(first.replies, [], "карточка с rm -rf всё-таки уехала")
        self.assertIn("ответ", second.replies)
        self.assertIsNone(state.peek_pending(context, 1))
