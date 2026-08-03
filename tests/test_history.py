import unittest

from assistant.config import settings
from assistant.history import (
    assistant_message,
    drop_incomplete_tool_blocks,
    prepare_history,
    public_messages,
    tool_result_message,
)


def call(call_id: str, name: str = "run_shell") -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": "{}"}}


class TestPrepareHistory(unittest.TestCase):
    def test_keeps_system_prompt(self):
        history = [{"role": "system", "content": "sys"}]
        history += [{"role": "user", "content": str(i)} for i in range(100)]
        prepare_history(history)
        self.assertEqual(history[0]["role"], "system")
        self.assertLessEqual(len(history), settings.max_history_messages)

    def test_bulky_messages_are_trimmed_before_the_count_limit(self):
        # Four `cat`-sized results fit the message window but not the context.
        fat = settings.max_history_chars // 3
        history = [{"role": "system", "content": "sys"}]
        history += [{"role": "user", "content": "x" * fat} for _ in range(4)]
        prepare_history(history)
        self.assertEqual(history[0]["role"], "system")
        self.assertLess(len(history), 5)

    def test_a_single_huge_message_is_never_dropped(self):
        # Nothing left to trim: sending it and letting the API complain beats
        # silently answering an empty history.
        history = [{"role": "user", "content": "x" * settings.max_history_chars * 2}]
        prepare_history(history)
        self.assertEqual(len(history), 1)

    def test_mutates_in_place(self):
        history = [{"role": "user", "content": str(i)} for i in range(100)]
        original = history
        prepare_history(history)
        self.assertIs(history, original)
        self.assertLessEqual(len(history), settings.max_history_messages)

    def test_short_history_is_still_cleaned(self):
        # A denied confirmation can orphan a tool message; Cerebras 400s on those.
        history = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "tool_call_id": "a", "name": "run_shell", "content": "{}"},
            {"role": "user", "content": "hi"},
        ]
        prepare_history(history)
        self.assertEqual([m["role"] for m in history], ["system", "user"])

    def test_empty_history_is_untouched(self):
        history = []
        prepare_history(history)
        self.assertEqual(history, [])


class TestDropIncompleteToolBlocks(unittest.TestCase):
    def test_orphan_tool_message_is_dropped(self):
        cleaned = drop_incomplete_tool_blocks([
            {"role": "tool", "tool_call_id": "a", "name": "x", "content": "{}"},
            {"role": "user", "content": "hi"},
        ])
        self.assertEqual([m["role"] for m in cleaned], ["user"])

    def test_incomplete_block_is_dropped(self):
        cleaned = drop_incomplete_tool_blocks([
            {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
            {"role": "tool", "tool_call_id": "a", "name": "run_shell", "content": "{}"},
        ])
        self.assertEqual(cleaned, [])

    def test_complete_block_survives(self):
        block = [
            {"role": "assistant", "content": "", "tool_calls": [call("a")]},
            {"role": "tool", "tool_call_id": "a", "name": "run_shell", "content": "{}"},
        ]
        self.assertEqual(drop_incomplete_tool_blocks(list(block)), block)

    def test_multi_call_block_survives_when_all_answered(self):
        block = [
            {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
            {"role": "tool", "tool_call_id": "a", "name": "run_shell", "content": "{}"},
            {"role": "tool", "tool_call_id": "b", "name": "run_shell", "content": "{}"},
        ]
        self.assertEqual(drop_incomplete_tool_blocks(list(block)), block)


class TestMessageHelpers(unittest.TestCase):
    def test_public_messages_strips_internal_keys(self):
        cleaned = public_messages([
            {"role": "assistant", "content": "hi", "_raw": object(), "_provider": "google"}
        ])
        self.assertEqual(cleaned, [{"role": "assistant", "content": "hi"}])

    def test_assistant_message_records_provenance(self):
        message = assistant_message("hi", "google", raw="RAW")
        self.assertEqual(message["_provider"], "google")
        self.assertEqual(message["_raw"], "RAW")
        self.assertNotIn("tool_calls", message)

    def test_tool_result_message_is_json(self):
        message = tool_result_message(call("a"), {"ok": True})
        self.assertEqual(message["role"], "tool")
        self.assertEqual(message["tool_call_id"], "a")
        self.assertIn('"ok"', message["content"])


if __name__ == '__main__':
    unittest.main()


class TestStaleImages(unittest.TestCase):
    def test_only_the_newest_photo_keeps_its_pixels(self):
        history = [
            {"role": "user", "content": "[фото] первое", "_image": {"data": b"a"}},
            {"role": "assistant", "content": "вижу"},
            {"role": "user", "content": "[фото] второе", "_image": {"data": b"b"}},
        ]
        prepare_history(history)
        self.assertNotIn("_image", history[0])
        self.assertEqual(history[2]["_image"], {"data": b"b"})

    def test_pixels_survive_a_tool_round(self):
        # prepare_history runs again on every tool round; the photo the user
        # just sent must still be there when the model comes back for it.
        history = [
            {"role": "user", "content": "[фото]", "_image": {"data": b"a"}},
            {"role": "assistant", "content": "", "tool_calls": [call("t1")],
             "_provider": "anthropic"},
            {"role": "tool", "tool_call_id": "t1", "name": "run_shell", "content": "{}"},
        ]
        prepare_history(history)
        self.assertEqual(history[0]["_image"], {"data": b"a"})
