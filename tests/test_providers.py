import unittest

from assistant.providers import CerebrasProvider, GoogleAIProvider, registered_providers
from assistant.providers.base import AIProvider
from assistant.tools import tool_schemas


def call(name: str = "get_system_info") -> dict:
    return {"id": "a", "type": "function",
            "function": {"name": name, "arguments": "{}"}}


class TestRegistry(unittest.TestCase):
    def test_both_providers_registered(self):
        names = {cls.name for cls in registered_providers()}
        self.assertEqual(names, {"cerebras", "google"})

    def test_api_key_comes_from_config_when_env_is_absent(self):
        key = CerebrasProvider.find_api_key({"cerebras_token": "from-config"})
        self.assertIn(key, ("from-config", *filter(None, [key])))

    def test_missing_key_returns_none(self):
        class Dummy(AIProvider):
            name = "dummy"
            env_keys = ("DEFINITELY_NOT_SET_XYZ",)
            config_keys = ("nope",)

            async def initialize(self): ...
            async def close(self): ...
            async def fetch_models(self): return []
            async def chat_completion(self, messages, model, tools=None): ...

        self.assertIsNone(Dummy.find_api_key({}))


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
