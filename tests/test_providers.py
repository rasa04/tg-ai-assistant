import asyncio
import os
import unittest
from types import SimpleNamespace

from assistant.providers import PROVIDERS, CerebrasProvider, GoogleAIProvider
from assistant.providers.base import AIProvider
from assistant.tools import tool_schemas


def call(name: str = "get_system_info") -> dict:
    return {"id": "a", "type": "function",
            "function": {"name": name, "arguments": "{}"}}


class Dummy(AIProvider):
    name = "dummy"
    env_keys = ("DUMMY_KEY_XYZ",)

    async def initialize(self): ...
    async def close(self): ...
    async def fetch_models(self): return []
    async def chat_completion(self, messages, model, tools=None): ...


class TestRegistry(unittest.TestCase):
    def test_shipped_providers_are_listed(self):
        self.assertEqual(
            {cls.name for cls in PROVIDERS}, {"anthropic", "cerebras", "google"}
        )

    def test_key_is_read_from_the_environment(self):
        os.environ['DUMMY_KEY_XYZ'] = 'from-env'
        self.addCleanup(os.environ.pop, 'DUMMY_KEY_XYZ', None)
        self.assertEqual(Dummy.find_api_key(), 'from-env')

    def test_missing_key_returns_none(self):
        self.assertIsNone(Dummy.find_api_key())


class TestDefaultModelSelection(unittest.TestCase):
    def test_prefers_first_available(self):
        provider = CerebrasProvider("key")
        self.assertEqual(
            provider.pick_default_model(["zai-glm-4.7", "gpt-oss-120b"]), "gpt-oss-120b"
        )

    def test_falls_back_to_whatever_exists(self):
        provider = CerebrasProvider("key")
        self.assertEqual(provider.pick_default_model(["some-new-model"]), "some-new-model")

    def test_empty_list_keeps_a_preference(self):
        provider = GoogleAIProvider("key")
        self.assertEqual(provider.pick_default_model([]), "gemini-3.5-flash")


class FakeModels:
    """Answers only for `works`; every other model behaves like a 503."""

    def __init__(self, works: str | None, text: str = "расшифровка"):
        self.works, self.text, self.seen = works, text, []

    async def generate_content(self, model, contents, config=None):
        self.seen.append(model)
        if model != self.works:
            raise RuntimeError("503 UNAVAILABLE")
        return SimpleNamespace(text=self.text)


def with_fake_models(works: str | None) -> GoogleAIProvider:
    provider = GoogleAIProvider("key")
    provider.client = SimpleNamespace(aio=SimpleNamespace(models=FakeModels(works)))
    return provider


class TestMediaFallback(unittest.TestCase):
    def test_first_working_model_answers(self):
        provider = with_fake_models(GoogleAIProvider.MEDIA_MODELS[-1])
        self.assertEqual(
            asyncio.run(provider.describe_media(b"x", "audio/ogg", "p")), "расшифровка"
        )
        self.assertEqual(
            provider.client.aio.models.seen, list(GoogleAIProvider.MEDIA_MODELS)
        )

    def test_healthy_first_model_stops_the_search(self):
        provider = with_fake_models(GoogleAIProvider.MEDIA_MODELS[0])
        asyncio.run(provider.describe_media(b"x", "image/jpeg", "p"))
        self.assertEqual(len(provider.client.aio.models.seen), 1)

    def test_all_failing_raises_for_the_handler_to_report(self):
        provider = with_fake_models(None)
        with self.assertRaises(RuntimeError):
            asyncio.run(provider.describe_media(b"x", "audio/ogg", "p"))


class TestGeminiToolConversion(unittest.TestCase):
    def test_registered_tools_convert(self):
        tools = GoogleAIProvider.convert_tools(tool_schemas())
        names = [d.name for d in tools[0].function_declarations]
        self.assertIn("run_shell", names)
        self.assertIn("get_system_info", names)

    def test_empty_parameters_become_none(self):
        tools = GoogleAIProvider.convert_tools(tool_schemas())
        decl = next(
            d for d in tools[0].function_declarations if d.name == "get_system_info"
        )
        self.assertIsNone(decl.parameters)

    def test_default_keys_are_stripped(self):
        tools = GoogleAIProvider.convert_tools([{
            "type": "function",
            "function": {
                "name": "t", "description": "d",
                "parameters": {"type": "object", "properties": {
                    "x": {"type": "integer", "default": 30}}},
            },
        }])
        self.assertIsNone(tools[0].function_declarations[0].parameters.properties["x"].default)


class TestGeminiContentConversion(unittest.TestCase):
    def test_system_messages_are_excluded(self):
        contents = GoogleAIProvider.to_contents([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ])
        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[0].role, "user")

    def test_own_turn_is_replayed_verbatim(self):
        # Gemini 3 signs function_call parts; a rebuilt part is rejected.
        raw = object()
        contents = GoogleAIProvider.to_contents([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [call()],
             "_raw": raw, "_provider": "google"},
            {"role": "tool", "tool_call_id": "a", "name": "get_system_info", "content": "{}"},
        ])
        self.assertIs(contents[1], raw)
        self.assertIsNotNone(contents[2].parts[0].function_response)

    def test_foreign_provider_turn_degrades_to_text(self):
        contents = GoogleAIProvider.to_contents([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [call()],
             "_provider": "cerebras"},
            {"role": "tool", "tool_call_id": "a", "name": "get_system_info", "content": "{}"},
        ])
        self.assertTrue(all(c.parts[0].function_response is None for c in contents))
        self.assertIn("get_system_info", contents[1].parts[0].text)

    def test_empty_assistant_text_is_skipped(self):
        contents = GoogleAIProvider.to_contents([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "_provider": "cerebras"},
        ])
        self.assertEqual(len(contents), 1)

    def test_malformed_tool_json_still_converts(self):
        contents = GoogleAIProvider.to_contents([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [call()],
             "_raw": object(), "_provider": "google"},
            {"role": "tool", "tool_call_id": "a", "name": "x", "content": "not json"},
        ])
        self.assertIsNotNone(contents[2].parts[0].function_response)


if __name__ == '__main__':
    unittest.main()


class TestGeminiImageInput(unittest.TestCase):
    def test_pixels_replace_the_stored_description(self):
        contents = GoogleAIProvider.to_contents([{
            "role": "user", "content": "[фото] чужое описание",
            "_image": {"data": b"jpeg", "mime": "image/jpeg", "caption": "что тут?"},
        }])
        parts = contents[0].parts
        self.assertEqual(parts[0].inline_data.data, b"jpeg")
        self.assertEqual(parts[0].inline_data.mime_type, "image/jpeg")
        self.assertEqual(parts[1].text, "что тут?")
        self.assertEqual(len(parts), 2)

    def test_a_photo_without_a_caption_is_just_the_image(self):
        contents = GoogleAIProvider.to_contents([{
            "role": "user", "content": "[фото] описание",
            "_image": {"data": b"jpeg", "mime": "image/jpeg", "caption": ""},
        }])
        self.assertEqual(len(contents[0].parts), 1)
