"""The Anthropic provider: history translation both ways, auth, rate limits."""
import asyncio
import base64
import json
import os
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import anthropic

from assistant.config import settings
from assistant.providers.claude import MAX_TOKENS, OAUTH_BETA, AnthropicProvider
from assistant.tools import tool_schemas
from fakes import run


def block(type_, **fields):
    return SimpleNamespace(type=type_, **fields)


def answer(content, tokens=(10, 5), stop_reason="end_turn"):
    return SimpleNamespace(
        content=content,
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]),
        stop_reason=stop_reason,
    )


class StubMessages:
    def __init__(self, response=None, error=None):
        self.response, self.error = response, error
        self.seen = None

    async def create(self, **kwargs):
        self.seen = kwargs
        if self.error:
            raise self.error
        return self.response


def with_stub(response=None, error=None) -> AnthropicProvider:
    provider = AnthropicProvider("key")
    provider.client = SimpleNamespace(messages=StubMessages(response, error))
    return provider


def rate_limited(retry_after="1800") -> anthropic.RateLimitError:
    # Headers built the way httpx builds them: a missing retry-after is an
    # absent key. Passing {"retry-after": None} instead made the bare 429 look
    # like a TypeError, which is the only reason the subscription branch used
    # to appear covered - httpx rejects a None header value outright.
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    response = SimpleNamespace(status_code=429, headers=headers, request=None)
    return anthropic.RateLimitError(
        "rate limited", response=response, body=None
    )


class TestRetryAfter(unittest.TestCase):
    def test_a_date_shaped_retry_after_is_treated_as_no_window(self):
        # RFC 9110 allows the HTTP-date form. int() chokes on it, and the
        # fallback has to leave the window unset rather than crash the turn.
        provider = AnthropicProvider("key")
        provider.note_rate_limit(rate_limited("Wed, 21 Oct 2015 07:28:00 GMT"))
        self.assertEqual(provider.limit_resets_at, 0.0)
        self.assertEqual(provider.limit_hint(), "")


def bad_request(message: str) -> anthropic.BadRequestError:
    return anthropic.BadRequestError(
        message,
        response=SimpleNamespace(status_code=400, headers={}, request=None),
        body=None,
    )


class TestToolConversion(unittest.TestCase):
    def test_registered_tools_become_flat_schemas(self):
        tools = AnthropicProvider.convert_tools(tool_schemas())
        shell = next(t for t in tools if t["name"] == "run_shell")
        self.assertIn("command", shell["input_schema"]["properties"])
        self.assertNotIn("function", shell)

    def test_a_tool_without_parameters_still_gets_a_schema(self):
        tools = AnthropicProvider.convert_tools([
            {"type": "function", "function": {"name": "t", "description": "d"}}
        ])
        self.assertEqual(tools[0]["input_schema"], {"type": "object", "properties": {}})


class TestHistoryConversion(unittest.TestCase):
    def test_system_is_not_a_message(self):
        messages = AnthropicProvider.to_messages([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "привет"},
        ])
        self.assertEqual(messages, [{"role": "user", "content": "привет"}])

    def test_own_turn_is_replayed_verbatim(self):
        # Thinking blocks must come back unchanged on the same model.
        raw = [block("thinking", thinking=""), block("text", text="ок")]
        messages = AnthropicProvider.to_messages([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ок", "_raw": raw, "_provider": "anthropic"},
        ])
        self.assertIs(messages[1]["content"], raw)

    def test_a_foreign_turn_degrades_to_text(self):
        # `_raw` is present and must still be ignored: it belongs to another
        # provider, and replaying it verbatim is a 400 on the first turn after
        # /model. Without it here the guard could be deleted unnoticed.
        messages = AnthropicProvider.to_messages([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "_provider": "cerebras",
             "_raw": [block("text", text="чужое")],
             "tool_calls": [{"id": "a", "type": "function",
                             "function": {"name": "run_shell", "arguments": "{}"}}]},
        ])
        self.assertIn("run_shell", messages[1]["content"])

    def test_tool_results_travel_as_user_blocks(self):
        messages = AnthropicProvider.to_messages([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "_provider": "anthropic",
             "_raw": [block("tool_use", id="toolu_1")],
             "tool_calls": [{"id": "toolu_1", "type": "function",
                             "function": {"name": "run_shell", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "toolu_1", "name": "run_shell",
             "content": '{"stdout": "ok"}'},
        ])
        result = messages[2]["content"][0]
        self.assertEqual(messages[2]["role"], "user")
        self.assertEqual(result["type"], "tool_result")
        self.assertEqual(result["tool_use_id"], "toolu_1")

    def test_a_foreign_tool_result_becomes_text_not_an_orphan_block(self):
        # The call it answers came from google and degraded to text, so there
        # is no tool_use block to attach to - and a lone tool_result is a 400
        # that repeats on every turn until /reset.
        messages = AnthropicProvider.to_messages([
            {"role": "user", "content": "покажи диск"},
            {"role": "assistant", "content": "", "_provider": "google",
             "tool_calls": [{"id": "call_0", "type": "function",
                             "function": {"name": "run_shell", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_0", "name": "run_shell",
             "content": '{"stdout": "/dev/disk1"}'},
        ])
        self.assertTrue(all(isinstance(m["content"], str) for m in messages))
        self.assertIn("/dev/disk1", messages[2]["content"])

    def test_empty_turns_are_dropped(self):
        messages = AnthropicProvider.to_messages([
            {"role": "user", "content": "   "},
            {"role": "assistant", "content": "", "_provider": "cerebras"},
        ])
        self.assertEqual(messages, [])


class TestChatCompletion(unittest.TestCase):
    def test_text_blocks_are_joined_and_tokens_summed(self):
        provider = with_stub(answer([block("text", text="при"), block("text", text="вет")]))
        result = run(provider.chat_completion([], "claude-opus-5"))
        self.assertEqual((result.text, result.tokens, result.error), ("привет", 15, None))

    def test_tool_use_blocks_become_openai_tool_calls(self):
        provider = with_stub(answer([
            block("tool_use", id="toolu_1", name="run_shell", input={"command": "ls"}),
        ]))
        result = run(provider.chat_completion([], "claude-opus-5"))
        call = result.tool_calls[0]
        self.assertEqual(call["id"], "toolu_1")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"command": "ls"})

    def test_the_raw_turn_is_kept_for_replay(self):
        content = [block("thinking", thinking=""), block("text", text="ок")]
        provider = with_stub(answer(content))
        self.assertIs(run(provider.chat_completion([], "claude-opus-5")).raw, content)

    def test_the_raw_turn_is_actually_sent_back(self):
        # Through chat_completion, not to_messages: stripping internal keys on
        # the way in used to degrade own turns to plain text, and a test that
        # called to_messages directly never saw it.
        raw = [block("thinking", thinking="..."), block("text", text="ок")]
        provider = with_stub(answer([block("text", text="и ещё")]))
        run(provider.chat_completion(
            [{"role": "user", "content": "привет"},
             {"role": "assistant", "content": "ок", "_provider": "anthropic", "_raw": raw}],
            "claude-opus-5",
        ))
        self.assertEqual(provider.client.messages.seen["messages"][1]["content"], raw)

    def test_system_prompt_and_max_tokens_are_sent(self):
        provider = with_stub(answer([block("text", text="ок")]))
        run(provider.chat_completion(
            [{"role": "system", "content": "будь краток"}], "claude-opus-5"
        ))
        sent = provider.client.messages.seen
        self.assertEqual(sent["system"], "будь краток")
        self.assertEqual(sent["max_tokens"], MAX_TOKENS)

    def test_internal_keys_never_leave(self):
        provider = with_stub(answer([block("text", text="ок")]))
        run(provider.chat_completion(
            [{"role": "user", "content": "hi", "_raw": object(), "_provider": "google"}],
            "claude-opus-5",
        ))
        self.assertEqual(provider.client.messages.seen["messages"],
                         [{"role": "user", "content": "hi"}])

    def test_tools_are_offered_only_when_present(self):
        provider = with_stub(answer([block("text", text="ок")]))
        run(provider.chat_completion([], "claude-opus-5", tools=tool_schemas()))
        self.assertIn("tools", provider.client.messages.seen)
        run(provider.chat_completion([], "claude-opus-5"))
        self.assertNotIn("tools", provider.client.messages.seen)

    def test_a_refusal_is_reported_not_returned_empty(self):
        provider = with_stub(answer([], stop_reason="refusal"))
        self.assertIn("отклонила", run(provider.chat_completion([], "claude-opus-5")).error)

    def test_timeout_becomes_a_readable_error(self):
        provider = with_stub(error=asyncio.TimeoutError())
        self.assertIn("Таймаут", run(provider.chat_completion([], "claude-opus-5")).error)

    def test_other_failures_are_translated(self):
        provider = with_stub(error=RuntimeError("503 overloaded"))
        self.assertIn("перегружена", run(provider.chat_completion([], "claude-opus-5")).error)

    def test_an_empty_balance_says_where_to_top_up(self):
        provider = with_stub(error=bad_request(
            "Your credit balance is too low to access the Anthropic API."
        ))
        result = run(provider.chat_completion([], "claude-opus-5"))
        self.assertIn("кредиты", result.error)
        self.assertIn("Plans & Billing", result.error)

    def test_other_400s_still_get_the_generic_translation(self):
        provider = with_stub(error=bad_request("max_tokens: 1000000 > 64000"))
        self.assertIn("Claude", run(provider.chat_completion([], "claude-opus-5")).error)


class TestRateLimitWindow(unittest.TestCase):
    def test_a_429_reports_when_the_window_reopens(self):
        provider = with_stub(error=rate_limited("1800"))
        result = run(provider.chat_completion([], "claude-opus-5"))
        self.assertIn("лимит запросов исчерпан", result.error.lower())
        self.assertIn("30 мин", result.error)
        self.assertGreater(provider.limit_resets_at, time.time())

    def test_a_429_without_retry_after_still_answers(self):
        provider = with_stub(error=rate_limited(None))
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-key"}):
            result = run(provider.chat_completion([], "claude-opus-5"))
        self.assertIn("лимит", result.error.lower())
        self.assertEqual(provider.limit_resets_at, 0.0)

    def test_a_bare_429_on_a_subscription_token_names_the_real_cause(self):
        # /v1/models takes that token, /v1/messages answers 429 with no
        # retry-after - the quota text would send the user chasing a limit
        # that never reopens.
        provider = with_stub(error=rate_limited(None))
        env = {"ANTHROPIC_AUTH_TOKEN": "sk-ant-oat01-token"}
        with mock.patch.dict(os.environ, env, clear=True):
            result = run(provider.chat_completion([], "claude-opus-5"))
        self.assertIn("ANTHROPIC_API_KEY", result.error)
        self.assertNotIn("лимит", result.error.lower())

    def test_a_stale_window_stops_being_reported(self):
        provider = AnthropicProvider("key")
        provider.limit_resets_at = time.time() - 10
        self.assertEqual(provider.limit_hint(), "")


class TestAuthentication(unittest.TestCase):
    def setUp(self):
        for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            self.addCleanup(os.environ.pop, name, None)
            os.environ.pop(name, None)

    def test_an_api_key_is_preferred_and_sent_as_a_key(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-key"
        self.assertEqual(AnthropicProvider.find_api_key(), "sk-ant-key")
        self.assertFalse(AnthropicProvider.uses_bearer_token())

    def test_a_subscription_token_is_used_as_a_bearer(self):
        os.environ["ANTHROPIC_AUTH_TOKEN"] = "sk-ant-oat01-token"
        self.assertEqual(AnthropicProvider.find_api_key(), "sk-ant-oat01-token")
        self.assertTrue(AnthropicProvider.uses_bearer_token())

    def test_the_bearer_path_sends_the_oauth_beta_header(self):
        os.environ["ANTHROPIC_AUTH_TOKEN"] = "sk-ant-oat01-token"
        provider = AnthropicProvider("sk-ant-oat01-token")
        with mock.patch.object(AnthropicProvider, 'fetch_models', return_value=[]), \
                mock.patch('anthropic.AsyncAnthropic') as client:
            run(provider.initialize())
        kwargs = client.call_args.kwargs
        self.assertEqual(kwargs["auth_token"], "sk-ant-oat01-token")
        self.assertEqual(kwargs["default_headers"], {"anthropic-beta": OAUTH_BETA})

    def test_the_api_key_path_sends_no_beta_header(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-key"
        provider = AnthropicProvider("sk-ant-key")
        with mock.patch.object(AnthropicProvider, 'fetch_models', return_value=[]), \
                mock.patch('anthropic.AsyncAnthropic') as client:
            run(provider.initialize())
        self.assertEqual(client.call_args.kwargs["api_key"], "sk-ant-key")
        self.assertNotIn("default_headers", client.call_args.kwargs)

    def test_a_rejected_token_explains_which_variable_to_use(self):
        error = anthropic.AuthenticationError(
            "bad key",
            response=SimpleNamespace(status_code=401, headers={}, request=None),
            body=None,
        )
        provider = with_stub(error=error)
        result = run(provider.chat_completion([], "claude-opus-5"))
        self.assertIn("ANTHROPIC_AUTH_TOKEN", result.error)


class TestModelListing(unittest.TestCase):
    def test_models_come_from_the_api_sorted(self):
        provider = AnthropicProvider("key")

        async def listing(**kwargs):
            return SimpleNamespace(data=[
                SimpleNamespace(id="claude-sonnet-5"),
                SimpleNamespace(id="claude-opus-5"),
            ])

        provider.client = SimpleNamespace(models=SimpleNamespace(list=listing))
        self.assertEqual(run(provider.fetch_models()), ["claude-opus-5", "claude-sonnet-5"])

    def test_the_default_prefers_opus(self):
        provider = AnthropicProvider("key")
        self.assertEqual(
            provider.pick_default_model(["claude-haiku-4-5", "claude-opus-5"]),
            "claude-opus-5",
        )

    def test_close_releases_the_client(self):
        provider = AnthropicProvider("key")
        closed = []
        provider.client = SimpleNamespace(close=lambda: _noop(closed))
        run(provider.close())
        self.assertEqual(closed, ["closed"])
        self.assertIsNone(provider.client)
        run(provider.close())  # idempotent


async def _noop(closed):
    closed.append("closed")


class TestImageInput(unittest.TestCase):
    def test_pixels_are_sent_as_a_base64_image_block(self):
        provider = with_stub(answer([block("text", text="ок")]))
        run(provider.chat_completion([{
            "role": "user", "content": "[фото] чужое описание",
            "_image": {"data": b"jpeg", "mime": "image/jpeg", "caption": "что тут?"},
        }], "claude-opus-5"))
        content = provider.client.messages.seen["messages"][0]["content"]
        self.assertEqual(content[0]["source"],
                         {"type": "base64", "media_type": "image/jpeg",
                          "data": base64.standard_b64encode(b"jpeg").decode()})
        # The caption travels, the other model's description does not - it would
        # compete with the pixels for the answer.
        self.assertEqual(content[1], {"type": "text", "text": "что тут?"})
        self.assertEqual(len(content), 2)

    def test_a_photo_without_a_caption_is_just_the_image(self):
        provider = with_stub(answer([block("text", text="ок")]))
        run(provider.chat_completion([{
            "role": "user", "content": "[фото] описание",
            "_image": {"data": b"jpeg", "mime": "image/jpeg", "caption": ""},
        }], "claude-opus-5"))
        content = provider.client.messages.seen["messages"][0]["content"]
        self.assertEqual([b["type"] for b in content], ["image"])


class TestEffort(unittest.TestCase):
    def with_effort(self, value: str):
        saved = settings.claude_effort
        object.__setattr__(settings, 'claude_effort', value)
        self.addCleanup(object.__setattr__, settings, 'claude_effort', saved)

    def test_unset_sends_no_output_config(self):
        # The same menu offers models that answer 400 to `effort`; an unset
        # knob has to leave every one of them working.
        self.with_effort('')
        provider = with_stub(answer([block("text", text="ок")]))
        run(provider.chat_completion([], "claude-haiku-4-5"))
        self.assertNotIn("output_config", provider.client.messages.seen)

    def test_a_set_effort_is_sent(self):
        self.with_effort('low')
        provider = with_stub(answer([block("text", text="ок")]))
        run(provider.chat_completion([], "claude-opus-5"))
        self.assertEqual(provider.client.messages.seen["output_config"], {"effort": "low"})
