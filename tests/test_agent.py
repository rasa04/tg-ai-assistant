import asyncio
import unittest

from assistant.agent import complete, current_choice, execute_calls
from assistant.providers.base import ChatResult
from assistant.tools import ToolContext


def call(name: str = "run_shell", arguments: str = '{"command": "pwd"}') -> dict:
    return {"id": "a", "type": "function",
            "function": {"name": name, "arguments": arguments}}


class FakeProvider:
    """Answers with whatever it was handed, remembering how it was asked."""

    def __init__(self, name: str, result: ChatResult, default_model: str = "m"):
        self.name = name
        self.result = result
        self.default_model = default_model
        self.calls: list[tuple] = []

    async def chat_completion(self, messages, model, tools=None):
        self.calls.append((model, tools))
        return self.result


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


class FakeContext:
    def __init__(self, user_data=None, bot_data=None):
        self.user_data = user_data or {}
        self.bot_data = bot_data or {
            'default_provider': 'cerebras', 'default_model': 'gpt-oss-120b',
        }


class TestCurrentChoice(unittest.TestCase):
    def test_untouched_user_gets_the_startup_default(self):
        self.assertEqual(current_choice(FakeContext()), ('cerebras', 'gpt-oss-120b'))

    def test_own_pick_wins(self):
        context = FakeContext({'provider': 'google', 'model': 'gemini-flash-latest'})
        self.assertEqual(current_choice(context), ('google', 'gemini-flash-latest'))

    def test_one_user_does_not_move_another(self):
        shared = {'default_provider': 'cerebras', 'default_model': 'gpt-oss-120b'}
        picky = FakeContext({'provider': 'google', 'model': 'gemini-3.5-flash'}, shared)
        plain = FakeContext({}, shared)
        current_choice(picky)
        self.assertEqual(current_choice(plain), ('cerebras', 'gpt-oss-120b'))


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
        calls = [call(), {**call(), "id": "b"}]
        asyncio.run(execute_calls(calls, history, ToolContext(user_id=None)))
        self.assertEqual([m["tool_call_id"] for m in history], ["a", "b"])


if __name__ == '__main__':
    unittest.main()
