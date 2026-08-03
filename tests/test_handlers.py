"""The Telegram-facing layer: message flow, commands, menus, confirmation."""
import asyncio
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from assistant import state
from assistant.access import chat_cache, rate_limit_buckets
from assistant.handlers import commands, confirm, errors, messages, models, turn
from assistant.providers.base import ChatResult
from fakes import (
    FakeBot, FakeContext, FakeMessage, FakeProvider, FakeQuery, FakeUpdate,
    authorized, run,
)

NOW = lambda: datetime.now(timezone.utc)  # noqa: E731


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
        state.set_pending(context, 1, [tool_call()])
        self.send(FakeMessage("не про это", date=NOW()), context)
        self.assertIsNone(state.peek_pending(context, 1))

    def test_confirmation_word_resumes_instead_of_starting_a_turn(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call("printf ok")])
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


class TestConfirmCallback(unittest.TestCase):
    def test_button_without_anything_pending(self):
        query = FakeQuery("tool_confirm:yes")
        run(confirm.confirm_callback(FakeUpdate(callback_query=query), FakeContext()))
        self.assertEqual(query.answers, ["Нечего подтверждать"])

    def test_expired_request_is_refused(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call()])
        context.chat_data['pending'][1]['ts'] = 0.0  # long ago
        query = FakeQuery("tool_confirm:yes")
        run(confirm.confirm_callback(FakeUpdate(callback_query=query), context))
        self.assertEqual(query.answers, ["Запрос устарел"])
        self.assertIsNone(state.peek_pending(context, 1))

    def test_denial_reports_and_resumes(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call()])
        query = FakeQuery("tool_confirm:no")
        with authorized(1):
            run(confirm.confirm_callback(FakeUpdate(callback_query=query), context))
        self.assertTrue(query.markup_removed)
        self.assertIn("отменено", query.message.replies[0].lower())

    def test_approval_runs_the_command(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call("printf ok")])
        query = FakeQuery("tool_confirm:yes")
        with authorized(1):
            run(confirm.confirm_callback(FakeUpdate(callback_query=query), context))
        self.assertEqual(query.answers, ["Выполняю…"])
        self.assertEqual(query.message.replies, ["ответ"])

    def test_expired_text_confirmation_is_not_consumed(self):
        context = FakeContext()
        state.set_pending(context, 1, [tool_call()])
        context.chat_data['pending'][1]['ts'] = 0.0
        update = FakeUpdate(FakeMessage("да"))
        self.assertFalse(run(confirm.handle_text_confirmation(update, context, 1)))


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


if __name__ == '__main__':
    unittest.main()


class TestTurnLock(FlowTestCase):
    """The lock's whole job: one dialogue answers one turn at a time."""

    def test_a_second_message_waits_instead_of_interleaving(self):
        overlapped = []

        class SlowProvider(FakeProvider):
            def __init__(self):
                super().__init__(ChatResult(text='ответ'))
                self.inside = 0

            async def chat_completion(self, messages, model, tools=None):
                self.inside += 1
                overlapped.append(self.inside)
                # Long enough for the second turn to barge in if it can.
                await asyncio.sleep(0.05)
                self.inside -= 1
                # Whoever answers second must see the first exchange already
                # recorded - that is what "no interleaving" means for history.
                self.seen_roles = [m["role"] for m in messages]
                return self.results[0]

        provider = SlowProvider()
        context = FakeContext(providers={'fake': provider})
        msgs = [FakeMessage("первый", date=NOW()), FakeMessage("второй", date=NOW())]

        async def both():
            with authorized(1):
                await asyncio.gather(*(
                    messages.handle_message(FakeUpdate(m), context) for m in msgs
                ))

        asyncio.run(both())

        self.assertEqual(max(overlapped), 1, "two turns ran at once")
        history = context.chat_data['histories'][1]
        # system + (user, assistant) twice, in order, nothing spliced.
        self.assertEqual([m["role"] for m in history],
                         ["system", "user", "assistant", "user", "assistant"])

    def test_each_dialogue_gets_its_own_lock(self):
        context = FakeContext()
        first = state.turn_lock(context, 1, 1)
        self.assertIs(state.turn_lock(context, 1, 1), first)
        self.assertIsNot(state.turn_lock(context, 2, 1), first)
        self.assertIsNot(state.turn_lock(context, 1, 2), first)
