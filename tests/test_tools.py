import asyncio
import unittest
from pathlib import Path

from assistant.prompts import system_prompt
from assistant.tools import ToolContext, all_tools, execute_tool, tool, tool_schemas
from assistant.tools.registry import _REGISTRY


class TestRegistry(unittest.TestCase):
    def test_builtin_tools_are_registered(self):
        names = {spec.name for spec in all_tools()}
        self.assertEqual(
            names,
            {"run_shell", "get_system_info", "read_file", "write_file", "list_dir"},
        )

    def test_schemas_are_openai_shaped(self):
        schema = next(s for s in tool_schemas() if s["function"]["name"] == "run_shell")
        self.assertEqual(schema["type"], "function")
        self.assertIn("command", schema["function"]["parameters"]["properties"])

    def test_duplicate_registration_is_refused(self):
        with self.assertRaises(ValueError):
            tool(name="run_shell", description="dup")(lambda args, ctx: None)

    def test_unknown_tool_returns_error(self):
        result = asyncio.run(execute_tool("nope", {}, ToolContext()))
        self.assertIn("Unknown tool", result["error"])

    def test_handler_exception_becomes_result(self):
        async def boom(args, ctx):
            raise RuntimeError("kaboom")

        tool(name="_boom", description="test")(boom)
        try:
            result = asyncio.run(execute_tool("_boom", {}, ToolContext()))
            self.assertIn("kaboom", result["error"])
        finally:
            _REGISTRY.pop("_boom", None)


class TestShellTool(unittest.TestCase):
    def test_whitelisted_command_runs(self):
        result = asyncio.run(execute_tool("run_shell", {"command": "echo_not_allowed"},
                                          ToolContext()))
        self.assertTrue(result.get("confirmation_required"))

    def test_readonly_command_executes(self):
        result = asyncio.run(execute_tool("run_shell", {"command": "pwd"}, ToolContext()))
        self.assertEqual(result.get("returncode"), 0)

    def test_empty_command_is_rejected(self):
        result = asyncio.run(execute_tool("run_shell", {"command": "  "}, ToolContext()))
        self.assertIn("error", result)

    def test_timeout_is_clamped_and_enforced(self):
        result = asyncio.run(execute_tool(
            "run_shell", {"command": "sleep 5", "timeout": 1},
            ToolContext(confirmed=True),
        ))
        self.assertIn("таймаут", result.get("error", "").lower())

    def test_confirmed_command_bypasses_whitelist(self):
        result = asyncio.run(execute_tool(
            "run_shell", {"command": "printf ok"}, ToolContext(confirmed=True)
        ))
        self.assertEqual(result.get("stdout"), "ok")


class TestFileTools(unittest.TestCase):
    PATH = "/tmp/assistant_tool_test.txt"

    def setUp(self):
        Path(self.PATH).unlink(missing_ok=True)

    tearDown = setUp

    def test_write_then_read_roundtrip(self):
        written = asyncio.run(execute_tool(
            "write_file", {"path": self.PATH, "content": "привет"}, ToolContext()
        ))
        self.assertTrue(written.get("success"))
        read = asyncio.run(execute_tool("read_file", {"path": self.PATH}, ToolContext()))
        self.assertEqual(read.get("content"), "привет")

    def test_read_starts_at_the_beginning(self):
        Path(self.PATH).write_text("НАЧАЛОсерединаКОНЕЦ", encoding='utf-8')
        result = asyncio.run(execute_tool("read_file", {"path": self.PATH}, ToolContext()))
        self.assertTrue(result["content"].startswith("НАЧАЛО"))
        self.assertEqual(result["offset"], 0)

    def test_negative_offset_reads_the_tail(self):
        Path(self.PATH).write_text("НАЧАЛОсерединаКОНЕЦ", encoding='utf-8')
        result = asyncio.run(execute_tool(
            "read_file", {"path": self.PATH, "offset": -6}, ToolContext()
        ))
        self.assertEqual(result["content"], "аКОНЕЦ")
        self.assertFalse(result["truncated"])

    def test_offset_past_the_end_is_empty_not_an_error(self):
        Path(self.PATH).write_text("коротко", encoding='utf-8')
        result = asyncio.run(execute_tool(
            "read_file", {"path": self.PATH, "offset": 999}, ToolContext()
        ))
        self.assertEqual(result["content"], "")

    def test_overwrite_asks_first(self):
        asyncio.run(execute_tool(
            "write_file", {"path": self.PATH, "content": "старое"}, ToolContext()
        ))
        blocked = asyncio.run(execute_tool(
            "write_file", {"path": self.PATH, "content": "новое"}, ToolContext()
        ))
        self.assertTrue(blocked.get("confirmation_required"))
        self.assertEqual(Path(self.PATH).read_text(encoding='utf-8'), "старое")

        approved = asyncio.run(execute_tool(
            "write_file", {"path": self.PATH, "content": "новое"},
            ToolContext(confirmed=True),
        ))
        self.assertTrue(approved.get("success"))
        self.assertEqual(Path(self.PATH).read_text(encoding='utf-8'), "новое")

    def test_write_to_secret_path_is_refused(self):
        result = asyncio.run(execute_tool(
            "write_file", {"path": "/tmp/.env", "content": "x"}, ToolContext()
        ))
        self.assertIn("error", result)

    def test_read_outside_allowed_roots_is_refused(self):
        result = asyncio.run(execute_tool(
            "read_file", {"path": "/etc/passwd"}, ToolContext()
        ))
        self.assertIn("error", result)

    def test_list_dir_works(self):
        result = asyncio.run(execute_tool("list_dir", {"path": "/tmp"}, ToolContext()))
        self.assertIn("items", result)


class TestSystemPrompt(unittest.TestCase):
    def test_tool_section_is_generated_from_registry(self):
        prompt = system_prompt(can_use_tools=True)
        for spec in all_tools():
            self.assertIn(spec.name, prompt)

    def test_without_tools_the_section_is_absent(self):
        prompt = system_prompt(can_use_tools=False)
        self.assertNotIn("run_shell", prompt)


if __name__ == '__main__':
    unittest.main()
