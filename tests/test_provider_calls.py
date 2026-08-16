"""Provider request/response handling, with the SDK client replaced by a stub.

The point is the translation both ways - our history in, ChatResult out - and
what happens when the API misbehaves. No network is touched.
"""
import asyncio
import unittest
from types import SimpleNamespace
from unittest import mock

from assistant.providers import PROVIDERS, CerebrasProvider, GoogleAIProvider, build_providers
from assistant.providers.base import AIProvider, friendly_error
from fakes import run


def message(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def cerebras_response(msg, tokens=11):
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                           usage=SimpleNamespace(total_tokens=tokens))


class StubCerebrasClient:
    def __init__(self, response=None, error=None, models=()):
        self.response, self.error = response, error
        self.models = SimpleNamespace(list=self._list)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._model_ids = models
        self.closed = False

    async def _create(self, **kwargs):
        self.seen = kwargs
        if self.error:
            raise self.error
        return self.response

    async def _list(self):
        return SimpleNamespace(data=[SimpleNamespace(id=m) for m in self._model_ids])

    async def close(self):
        self.closed = True


class TestCerebras(unittest.TestCase):
    def provider(self, client):
        provider = CerebrasProvider('key')
        provider.client = client
        return provider

    def test_plain_answer_is_normalised(self):
        client = StubCerebrasClient(cerebras_response(message(content='привет')))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertEqual((result.text, result.tokens, result.error), ('привет', 11, None))

    def test_tool_calls_are_normalised(self):
        call = SimpleNamespace(id='c1', function=SimpleNamespace(
            name='run_shell', arguments='{"command": "ls"}'))
        client = StubCerebrasClient(cerebras_response(message(tool_calls=[call])))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertEqual(result.tool_calls[0]['function']['name'], 'run_shell')
        self.assertEqual(result.text, '')

    def test_tools_are_offered_only_when_present(self):
        client = StubCerebrasClient(cerebras_response(message(content='ok')))
        provider = self.provider(client)
        run(provider.chat_completion([], 'm', tools=[{'function': {'name': 't'}}]))
        self.assertEqual(client.seen['tool_choice'], 'auto')
        run(provider.chat_completion([], 'm'))
        self.assertNotIn('tools', client.seen)

    def test_internal_keys_never_leave(self):
        client = StubCerebrasClient(cerebras_response(message(content='ok')))
        run(self.provider(client).chat_completion(
            [{'role': 'assistant', 'content': 'x', '_raw': object(), '_provider': 'google'}],
            'm',
        ))
        self.assertEqual(client.seen['messages'], [{'role': 'assistant', 'content': 'x'}])

    def test_timeout_becomes_a_readable_error(self):
        client = StubCerebrasClient(error=asyncio.TimeoutError())
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertIn('Таймаут', result.error)

    def test_quota_error_is_translated(self):
        client = StubCerebrasClient(error=RuntimeError('429 RESOURCE_EXHAUSTED'))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertIn('квота', result.error)

    def test_models_are_sorted(self):
        provider = self.provider(StubCerebrasClient(models=('b', 'a')))
        self.assertEqual(run(provider.fetch_models()), ['a', 'b'])

    def test_close_releases_the_client(self):
        client = StubCerebrasClient()
        provider = self.provider(client)
        run(provider.close())
        self.assertTrue(client.closed)
        self.assertIsNone(provider.client)
        run(provider.close())  # idempotent

    def test_initialize_builds_a_client_and_resolves_the_model(self):
        provider = CerebrasProvider('key')
        with mock.patch.object(CerebrasProvider, 'fetch_models',
                               return_value=['zai-glm-4.7', 'gpt-oss-120b']):
            run(provider.initialize())
        self.assertEqual(provider.default_model, 'gpt-oss-120b')
        run(provider.close())


class StubGoogleClient:
    def __init__(self, response=None, error=None, models=()):
        self.response, self.error = response, error
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate))
        self.models = SimpleNamespace(list=lambda: iter(models))

    async def _generate(self, **kwargs):
        self.seen = kwargs
        if self.error:
            raise self.error
        return self.response


def google_response(parts=(), tokens=5, block_reason=None):
    candidate = SimpleNamespace(content=SimpleNamespace(parts=list(parts)))
    return SimpleNamespace(
        candidates=[candidate],
        usage_metadata=SimpleNamespace(total_token_count=tokens),
        prompt_feedback=SimpleNamespace(block_reason=block_reason),
    )


def part(text=None, function_call=None):
    return SimpleNamespace(text=text, function_call=function_call)


class TestGoogle(unittest.TestCase):
    def provider(self, client):
        provider = GoogleAIProvider('key')
        provider.client = client
        return provider

    def test_text_parts_are_joined(self):
        client = StubGoogleClient(google_response([part('при'), part('вет')]))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertEqual((result.text, result.tokens), ('привет', 5))

    def test_function_call_becomes_a_tool_call(self):
        fc = SimpleNamespace(id=None, name='run_shell', args={'command': 'ls'})
        client = StubGoogleClient(google_response([part(function_call=fc)]))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertEqual(result.tool_calls[0]['function']['name'], 'run_shell')
        self.assertIn('ls', result.tool_calls[0]['function']['arguments'])
        self.assertEqual(result.tool_calls[0]['id'], 'call_0')

    def test_blocked_answer_is_reported(self):
        client = StubGoogleClient(google_response([], block_reason='SAFETY'))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertIn('заблокирован', result.error)

    def test_empty_answer_without_a_reason_is_not_an_error(self):
        client = StubGoogleClient(google_response([]))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertEqual((result.text, result.error), ('', None))

    def test_no_candidates_at_all(self):
        client = StubGoogleClient(SimpleNamespace(
            candidates=[], usage_metadata=None, prompt_feedback=None))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertEqual(result.text, '')

    def test_system_prompt_travels_as_an_instruction(self):
        client = StubGoogleClient(google_response([part('ok')]))
        run(self.provider(client).chat_completion(
            [{'role': 'system', 'content': 'будь краток'}], 'm'))
        self.assertEqual(client.seen['config'].system_instruction, 'будь краток')

    def test_timeout_becomes_a_readable_error(self):
        client = StubGoogleClient(error=asyncio.TimeoutError())
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertIn('Таймаут', result.error)

    def test_overload_is_translated(self):
        client = StubGoogleClient(error=RuntimeError('503 UNAVAILABLE high demand'))
        result = run(self.provider(client).chat_completion([], 'm'))
        self.assertIn('перегружена', result.error)

    def test_model_listing_keeps_only_chat_models(self):
        listed = [
            SimpleNamespace(name='models/gemini-flash-latest',
                            supported_actions=['generateContent']),
            SimpleNamespace(name='models/imagen-4', supported_actions=['generateContent']),
            SimpleNamespace(name='models/gemini-tts', supported_actions=['generateContent']),
            SimpleNamespace(name='models/gemini-embed', supported_actions=['embedContent']),
            SimpleNamespace(name='models/palm-2', supported_actions=['generateContent']),
        ]
        provider = self.provider(StubGoogleClient(models=listed))
        self.assertEqual(run(provider.fetch_models()), ['gemini-flash-latest'])

    def test_initialize_and_close(self):
        provider = GoogleAIProvider('key')
        with mock.patch.object(GoogleAIProvider, 'fetch_models',
                               return_value=['gemini-flash-latest']):
            run(provider.initialize())
        self.assertEqual(provider.default_model, 'gemini-flash-latest')
        run(provider.close())
        self.assertIsNone(provider.client)


class TestModelCache(unittest.TestCase):
    def provider(self, models, fail=False):
        class Stub(AIProvider):
            name = 'stub'
            preferred_models = ('best',)

            def __init__(self):
                super().__init__('key')
                self.fetches = 0

            async def initialize(self): ...
            async def close(self): ...
            async def chat_completion(self, messages, model, tools=None, effort=""): ...

            async def fetch_models(self):
                self.fetches += 1
                if fail:
                    raise RuntimeError('API down')
                return list(models)

        return Stub()

    def test_second_call_is_served_from_cache(self):
        provider = self.provider(['a'])
        run(provider.list_models())
        run(provider.list_models())
        self.assertEqual(provider.fetches, 1)

    def test_invalidate_forces_a_refetch(self):
        provider = self.provider(['a'])
        run(provider.list_models())
        provider.invalidate_models()
        run(provider.list_models())
        self.assertEqual(provider.fetches, 2)

    def test_a_failing_listing_is_not_fatal(self):
        provider = self.provider([], fail=True)
        self.assertEqual(run(provider.list_models()), [])

    def test_default_model_survives_an_empty_listing(self):
        provider = self.provider([])
        run(provider.resolve_default_model())
        self.assertEqual(provider.default_model, 'best')


class StubProvider(AIProvider):
    """A provider that starts instantly and talks to nothing."""
    name = 'stub'

    async def initialize(self): ...
    async def close(self): ...
    async def fetch_models(self): return []
    async def chat_completion(self, messages, model, tools=None, effort=""): ...


class TestBuildProviders(unittest.TestCase):
    def make_class(self, name, key='k', broken=False):
        async def refuse(self):
            raise RuntimeError('bad key')

        return type(name, (StubProvider,), {
            'name': name,
            'find_api_key': classmethod(lambda cls: key),
            **({'initialize': refuse} if broken else {}),
        })

    def test_only_providers_with_a_key_start(self):
        with_key = self.make_class('yes')
        without = self.make_class('no', key=None)
        with mock.patch('assistant.providers.PROVIDERS', (with_key, without)):
            ready = run(build_providers())
        self.assertEqual(list(ready), ['yes'])

    def test_a_broken_provider_does_not_take_the_bot_down(self):
        broken = self.make_class('broken', broken=True)
        healthy = self.make_class('healthy')
        with mock.patch('assistant.providers.PROVIDERS', (broken, healthy)):
            ready = run(build_providers())
        self.assertEqual(list(ready), ['healthy'])

    def test_no_provider_at_all_is_fatal(self):
        with mock.patch('assistant.providers.PROVIDERS', ()):
            with self.assertRaises(RuntimeError):
                run(build_providers())

    def test_the_real_registry_is_what_ships(self):
        self.assertEqual(
            {cls.name for cls in PROVIDERS},
            {'anthropic', 'claude-code', 'cerebras', 'google'},
        )


class TestFriendlyError(unittest.TestCase):
    def test_quota(self):
        self.assertIn('квота', friendly_error('X', RuntimeError('429 quota exceeded')))

    def test_overload(self):
        self.assertIn('перегружена', friendly_error('X', RuntimeError('503 overloaded')))

    def test_bad_key(self):
        self.assertIn('отклонён', friendly_error('X', RuntimeError('PERMISSION_DENIED')))

    def test_network(self):
        self.assertIn('сеть', friendly_error('X', RuntimeError('ConnectError')))

    def test_anything_else_keeps_the_text_but_bounded(self):
        text = friendly_error('X', RuntimeError('щ' * 500))
        self.assertTrue(text.startswith('Ошибка X:'))
        self.assertLess(len(text), 260)


if __name__ == '__main__':
    unittest.main()
