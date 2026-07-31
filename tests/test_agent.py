import asyncio
import unittest
from types import SimpleNamespace

from assistant import state
from assistant.agent import complete, execute_calls, resume_turn, run_turn
from assistant.config import settings
from assistant.handlers.commands import cancel
from assistant.providers.base import ChatResult
from assistant.tools import ToolContext


def call(name: str = "run_shell", arguments: str = '{"command": "pwd"}',
         call_id: str = "a") -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


class FakeProvider:
    """Answers with a scripted queue, remembering how it was asked."""

    def __init__(self, name: str, *results: ChatResult, default_model: str = "m"):
        self.name = name
        self.results = list(results)
        self.default_model = default_model
        self.calls: list[tuple] = []

    async def chat_completion(self, messages, model, tools=None):
        self.calls.append((model, tools))
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


class TestFallback(unittest.TestCase):
    def test_healthy_provider_is_used_as_is(self):
        primary = FakeProvider("a", ChatResult(text="ok"))
        spare = FakeProvider("b", ChatResult(text="unused"))
        result, name, model = asyncio.run(
            complete({"a": primary, "b": spare}, "a", "m1", [], None)
        )
        self.assertEqual((result.text, name, model), ("ok", "a", "m1"))
        self.assertEqual(spare.calls, [])

    def test_error_falls_back_to_the_other_provider(self):
        primary = FakeProvider("a", ChatResult(error="RESOURCE_EXHAUSTED"))
        spare = FakeProvider("b", ChatResult(text="ok"), default_model="m2")
        result, name, model = asyncio.run(
            complete({"a": primary, "b": spare}, "a", "m1", [], None)
        )
        # The caller must keep talking to whoever answered, on its own model.
        self.assertEqual((result.text, name, model), ("ok", "b", "m2"))

    def test_all_broken_returns_the_original_error(self):
        primary = FakeProvider("a", ChatResult(error="first"))
        spare = FakeProvider("b", ChatResult(error="second"))
        result, name, _ = asyncio.run(
            complete({"a": primary, "b": spare}, "a", "m1", [], None)
        )
        self.assertEqual((result.error, name), ("first", "a"))

    def test_single_provider_has_nowhere_to_go(self):
        only = FakeProvider("a", ChatResult(error="down"))
        result, _, _ = asyncio.run(complete({"a": only}, "a", "m1", [], None))
        self.assertEqual(result.error, "down")


class TestRunTurn(unittest.TestCase):
    """The loop itself, with no Telegram anywhere in sight."""

    def setUp(self):
        # run_turn hands out tools only to authorized users.
        self.admin = next(iter(settings.authorized_users), None) or 1
        self._saved = settings.authorized_users
        object.__setattr__(settings, 'authorized_users', frozenset({self.admin}))

    def tearDown(self):
        object.__setattr__(settings, 'authorized_users', self._saved)

    def turn(self, provider, history=None):
        return asyncio.run(run_turn(
            history if history is not None else [], {"a": provider}, "a", "m", self.admin
        ))

    def test_plain_answer_comes_back_as_text(self):
        result = self.turn(FakeProvider("a", ChatResult(text="привет", tokens=12)))
        self.assertEqual((result.text, result.tokens, result.provider), ("привет", 12, "a"))
        self.assertIsNone(result.confirm)

    def test_provider_error_becomes_a_message_not_an_exception(self):
        result = self.turn(FakeProvider("a", ChatResult(error="квота")))
        self.assertIn("квота", result.text)

    def test_tool_needing_confirmation_suspends_the_turn(self):
        provider = FakeProvider("a", ChatResult(tool_calls=[
            call(arguments='{"command": "rm -rf /tmp/x"}')
        ]))
        history: list[dict] = []
        result = self.turn(provider, history)

        self.assertEqual(result.confirm, "rm -rf /tmp/x")
        self.assertEqual(len(result.pending), 1)
        # The assistant turn is recorded, its result is not - that is what
        # resuming has to complete before the next request is valid.
        self.assertEqual([m["role"] for m in history], ["assistant"])

    def test_round_limit_stops_an_endless_tool_loop(self):
        # A provider that answers every round with the same read-only call.
        provider = FakeProvider("a", ChatResult(tool_calls=[
            call(arguments='{"command": "pwd"}')
        ]))
        result = self.turn(provider)
        self.assertIn("лимит", result.text)
        self.assertEqual(len(provider.calls), settings.max_tool_rounds)


class TestResumeTurn(unittest.TestCase):
    def setUp(self):
        self.admin = next(iter(settings.authorized_users), None) or 1
        self._saved = settings.authorized_users
        object.__setattr__(settings, 'authorized_users', frozenset({self.admin}))

    def tearDown(self):
        object.__setattr__(settings, 'authorized_users', self._saved)

    def resume(self, calls, approved, history, provider=None):
        provider = provider or FakeProvider("a", ChatResult(text="готово"))
        return asyncio.run(resume_turn(
            history, calls, approved, {"a": provider}, "a", "m", self.admin
        ))

    def test_approval_runs_the_command_and_finishes_the_turn(self):
        history: list[dict] = [{"role": "assistant", "content": "",
                                "tool_calls": [call(arguments='{"command": "printf ok"}')]}]
        result = self.resume([call(arguments='{"command": "printf ok"}')], True, history)

        self.assertEqual(result.text, "готово")
        self.assertIn('"stdout": "ok"', history[1]["content"])

    def test_refusal_still_answers_every_parked_call(self):
        # An unanswered tool_call makes the next provider request invalid.
        calls = [call(call_id="a"), call(call_id="b")]
        history: list[dict] = [{"role": "assistant", "content": "", "tool_calls": calls}]
        self.resume(calls, False, history)

        answered = [m["tool_call_id"] for m in history if m["role"] == "tool"]
        self.assertEqual(answered, ["a", "b"])
        self.assertIn("отклонил", history[1]["content"])

    def test_second_dangerous_call_suspends_the_turn_again(self):
        calls = [
            call(call_id="a", arguments='{"command": "pwd"}'),
            call(call_id="b", arguments='{"command": "rm -rf /tmp/y"}'),
        ]
        history: list[dict] = [{"role": "assistant", "content": "", "tool_calls": calls}]
        result = self.resume(calls, True, history)

        self.assertEqual(result.confirm, "rm -rf /tmp/y")
        self.assertEqual([c["id"] for c in result.pending], ["b"])


class FakeContext:
    def __init__(self, user_data=None, bot_data=None):
        self.user_data = user_data or {}
        self.chat_data = {}
        self.bot_data = bot_data or {
            'default_provider': 'cerebras', 'default_model': 'gpt-oss-120b',
            'providers': {'cerebras': object(), 'google': object()},
        }


class TestCurrentChoice(unittest.TestCase):
    def test_untouched_user_gets_the_startup_default(self):
        self.assertEqual(
            state.current_choice(FakeContext()), ('cerebras', 'gpt-oss-120b')
        )

    def test_own_pick_wins(self):
        context = FakeContext({'provider': 'google', 'model': 'gemini-flash-latest'})
        self.assertEqual(
            state.current_choice(context), ('google', 'gemini-flash-latest')
        )

    def test_one_user_does_not_move_another(self):
        shared = FakeContext().bot_data
        picky = FakeContext({'provider': 'google', 'model': 'gemini-3.5-flash'}, shared)
        plain = FakeContext({}, shared)
        state.current_choice(picky)
        self.assertEqual(state.current_choice(plain), ('cerebras', 'gpt-oss-120b'))

    def test_pick_of_a_provider_that_did_not_start_falls_back(self):
        # Persisted from a day when the key worked; today it is not running.
        context = FakeContext({'provider': 'anthropic', 'model': 'whatever'})
        self.assertEqual(state.current_choice(context), ('cerebras', 'gpt-oss-120b'))


class TestHistoryPruning(unittest.TestCase):
    def test_idle_dialogues_are_dropped(self):
        context = FakeContext()
        state.get_history(context, 1).append({"role": "user", "content": "hi"})
        state.get_history(context, 2).append({"role": "user", "content": "hi"})
        context.chat_data['seen'][1] -= settings.history_ttl + 1

        state.prune_histories(context)
        self.assertEqual(list(context.chat_data['histories']), [2])

    def test_active_dialogue_survives(self):
        context = FakeContext()
        state.get_history(context, 1)
        state.prune_histories(context)
        self.assertIn(1, context.chat_data['histories'])


class FakeUpdate:
    def __init__(self, user_id: int = 1):
        self.effective_user = SimpleNamespace(id=user_id)
        self.message = self
        self.replies: list[str] = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)


class TestCancel(unittest.TestCase):
    def test_running_turn_is_interrupted(self):
        async def scenario():
            context = FakeContext()
            turn = asyncio.create_task(asyncio.sleep(30))
            state.park_task(context, 1, turn)
            update = FakeUpdate()
            await cancel(update, context)
            await asyncio.sleep(0)
            return turn, update

        turn, update = asyncio.run(scenario())
        self.assertTrue(turn.cancelled())
        self.assertEqual(update.replies, ['Прервано.'])

    def test_nothing_running_says_so(self):
        update = FakeUpdate()
        asyncio.run(cancel(update, FakeContext()))
        self.assertEqual(update.replies, ['Нечего прерывать.'])

    def test_a_parked_confirmation_is_dropped_too(self):
        context = FakeContext()
        state.set_pending(context, 1, [call()])
        asyncio.run(cancel(FakeUpdate(), context))
        self.assertIsNone(state.peek_pending(context, 1))


class TestToolAuthorization(unittest.TestCase):
    def test_unauthorized_calls_are_refused_without_running(self):
        history: list[dict] = []
        remaining = asyncio.run(
            execute_calls([call()], history, ToolContext(user_id=None))
        )
        self.assertIsNone(remaining)
        self.assertIn("авторизованным", history[0]["content"])

    def test_every_refused_call_still_gets_a_result(self):
        # A tool_call without a matching result is rejected by the provider APIs.
        history: list[dict] = []
        calls = [call(), call(call_id="b")]
        asyncio.run(execute_calls(calls, history, ToolContext(user_id=None)))
        self.assertEqual([m["tool_call_id"] for m in history], ["a", "b"])


if __name__ == '__main__':
    unittest.main()
