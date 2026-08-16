import asyncio
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

from assistant.config import settings
from assistant.prompts import system_prompt
from assistant.tools import ToolContext, all_tools, execute_tool, shell, tool, tool_schemas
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

    def test_timeout_is_enforced(self):
        result = asyncio.run(execute_tool(
            "run_shell", {"command": "sleep 5", "timeout": 1},
            ToolContext(confirmed=True),
        ))
        self.assertIn("таймаут", result.get("error", "").lower())

    def test_a_model_chosen_timeout_is_clamped(self):
        # The model picks this number and cannot be trusted with it: unclamped,
        # one call holds the dialogue's turn lock for over a day. The
        # confirmation payload carries the value that would actually be used.
        result = asyncio.run(execute_tool(
            "run_shell", {"command": "rm -rf /x", "timeout": 99999}, ToolContext()
        ))
        self.assertTrue(result["confirmation_required"])
        self.assertEqual(result["timeout"], settings.shell_timeout_max)

    def test_confirmed_command_bypasses_whitelist(self):
        result = asyncio.run(execute_tool(
            "run_shell", {"command": "printf ok"}, ToolContext(confirmed=True)
        ))
        self.assertEqual(result.get("stdout"), "ok")


class TestTheShellDoesNotRunClaude(unittest.TestCase):
    """Запускать Claude Code из бота нельзя никому: это доступ к сервису
    автоматическими средствами. run_shell умеет выговорить и запуск CLI, и
    чтение ~/.claude, поэтому отказ живёт здесь - и не как подтверждение, карточку
    показывают тому же, кто её и нажмёт."""

    OWNER = 7280158232
    SECOND_ACCOUNT = 511703056
    RELAY = ("claude -p 'скажи X' --model claude-haiku-4-5-20251001 "
             "--allowedTools SendMessage --output-format json")

    def setUp(self):
        saved = settings.owner_id
        object.__setattr__(settings, 'owner_id', self.OWNER)
        self.addCleanup(object.__setattr__, settings, 'owner_id', saved)
        # Ничто здесь не должно дойти до настоящей оболочки: без гарда
        # подтверждённые вызовы ниже ушли бы в живую сессию по-настоящему.
        self.ran = mock.AsyncMock(return_value={"stdout": "SHOULD NOT RUN"})
        patcher = mock.patch.object(shell, 'run_command', self.ran)
        patcher.start()
        self.addCleanup(patcher.stop)

    def shell(self, command, user_id, confirmed=False) -> dict:
        return asyncio.run(execute_tool("run_shell", {"command": command}, ToolContext(
            user_id=user_id, chat_id=user_id, confirmed=confirmed,
        )))

    def refused(self, command, user_id, **kwargs) -> None:
        result = self.shell(command, user_id, **kwargs)
        self.assertIn("Claude Code", result.get("error", ""), command)
        self.assertFalse(self.ran.called, command)

    def test_the_owner_is_refused_too(self):
        # Раньше владельцу это было можно - в этом и была автоматизация.
        for confirmed in (False, True):
            self.refused("claude --version", self.OWNER, confirmed=confirmed)
            self.refused(self.RELAY, self.OWNER, confirmed=confirmed)

    def test_nobody_can_relay_through_the_shell(self):
        # Подтверждение тут не барьер: ⚠️-карточка приходит в чат самого
        # просящего, и он сам жмёт ✅.
        for confirmed in (False, True):
            self.refused(self.RELAY, self.SECOND_ACCOUNT, confirmed=confirmed)

    def test_the_session_state_and_transcripts_stay_unread(self):
        # cat/ls/grep - в белом списке read-only, то есть раньше эти команды
        # выполнялись вообще без подтверждения.
        for user_id in (self.OWNER, self.SECOND_ACCOUNT):
            for command in ("ls ~/.claude/sessions",
                            "cat ~/.claude/sessions/1234.json",
                            "tail -n 5000 ~/.claude/projects/-Users-o/abc.jsonl",
                            "grep -r msg_id ~/.claude/projects",
                            # Потокенная проверка сюда не заглянет.
                            "sh -c 'claude agents --json'"):
                self.refused(command, user_id)

    def test_ordinary_commands_are_untouched(self):
        self.shell("printf ok", self.SECOND_ACCOUNT, confirmed=True)
        self.assertTrue(self.ran.called)


class TestFileTools(unittest.TestCase):
    PATH = "/tmp/assistant_tool_test.txt"
    HUGE = "/tmp/assistant_tool_huge.bin"

    def setUp(self):
        Path(self.PATH).unlink(missing_ok=True)
        Path(self.HUGE).unlink(missing_ok=True)

    tearDown = setUp

    def test_a_huge_file_costs_the_cap_not_its_size(self):
        # The allowed roots hold multi-GB dumps and disk images and the model
        # picks the path, so reading one whole to return 10 kB of it is how the
        # process gets OOM-killed - taking every other dialogue with it.
        # Sparse, so it costs no disk; only the reading strategy shows up here.
        with open(self.HUGE, 'wb') as handle:
            handle.truncate(64 * 1024 * 1024)

        tracemalloc.start()
        result = asyncio.run(execute_tool(
            "read_file", {"path": self.HUGE}, ToolContext()
        ))
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertTrue(result["truncated"])
        self.assertLess(peak, 5 * 1024 * 1024, "the whole file was materialised")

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
        # Bytes, not characters: the file is seeked into rather than read whole
        # and sliced, so a multi-GB dump costs 10 kB of memory, not its size.
        Path(self.PATH).write_text("НАЧАЛОсерединаКОНЕЦ", encoding='utf-8')
        result = asyncio.run(execute_tool(
            "read_file", {"path": self.PATH, "offset": -12}, ToolContext()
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
