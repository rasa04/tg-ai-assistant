"""Claude through the local CLI: what argv it builds, and what it refuses to be.

The CLI is never executed - `create_subprocess_exec` is the one seam, and every
test replaces it, so the command line the subscription would have received is
inspected instead of run.
"""
import json
import unittest
from unittest import mock

from assistant.providers.claude_cli import ClaudeCodeProvider, WORKDIR, flatten
from fakes import run

HISTORY = [
    {"role": "system", "content": "Ты ассистент"},
    {"role": "user", "content": "привет"},
    {"role": "assistant", "content": "здравствуй"},
    {"role": "user", "content": "как дела"},
]


class FakeProcess:
    def __init__(self, stdout: bytes, code: int = 0):
        self._stdout, self.returncode = stdout, code

    async def communicate(self):
        return self._stdout, b''

    def kill(self):
        pass

    async def wait(self):
        pass


def envelope(result: str = "ответ", **extra) -> bytes:
    return json.dumps({"type": "result", "is_error": False, "result": result, **extra}).encode()


class CliTestCase(unittest.TestCase):
    def setUp(self):
        self.provider = ClaudeCodeProvider('/usr/local/bin/claude')
        self.argv: list[str] = []
        self.env: dict = {}
        self.cwd = None

    def cli(self, stdout: bytes = None, code: int = 0):
        async def fake(program, *argv, **kwargs):
            self.argv = [program, *argv]
            self.env = kwargs.get('env') or {}
            self.cwd = kwargs.get('cwd')
            return FakeProcess(envelope() if stdout is None else stdout, code)

        patcher = mock.patch('asyncio.create_subprocess_exec', fake)
        patcher.start()
        self.addCleanup(patcher.stop)

    def ask(self, messages=None, **kwargs):
        self.cli(kwargs.pop('stdout', None), kwargs.pop('code', 0))
        return run(self.provider.chat_completion(messages or HISTORY, 'opus', **kwargs))

    def flag(self, name: str) -> str:
        return self.argv[self.argv.index(name) + 1]


class TestTheCliIsItself(CliTestCase):
    """Tools stay on, guarded by Claude Code's own classifier - the owner's
    call. What the tests hold is that the wiring for it does not rot."""

    def test_the_classifier_decides_rather_than_a_prompt_nobody_answers(self):
        # Без режима print-вызов возвращает «команда требует вашего одобрения»
        # и не делает работу: подтверждать в неинтерактивном запуске некому.
        self.ask()
        self.assertEqual(self.flag('--permission-mode'), 'auto')

    def test_tools_are_not_taken_away(self):
        self.ask()
        self.assertNotIn('--disallowedTools', self.argv)

    def test_the_bot_api_key_is_kept_out_of_the_child(self):
        # С ANTHROPIC_* дочерний CLI возьмёт ключ вместо подписки - ровно то,
        # от чего этот провайдер и уходит.
        with mock.patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'sk-x', 'PATH': '/bin'}):
            self.ask()
        self.assertNotIn('ANTHROPIC_API_KEY', self.env)
        self.assertIn('PATH', self.env)


class TestArgv(CliTestCase):
    def test_the_cli_works_from_home_not_from_the_bot_directory(self):
        # Инструментам нужны файлы пользователя, а не исходники бота; каталог
        # проекта вдобавок удваивал время каждого вызова.
        self.ask()
        self.assertEqual(self.cwd, WORKDIR)
        self.assertNotIn('assistant', self.cwd)

    def test_the_model_and_effort_reach_the_cli(self):
        self.ask(effort='xhigh')
        self.assertEqual(self.flag('--model'), 'opus')
        self.assertEqual(self.flag('--effort'), 'xhigh')

    def test_no_effort_means_no_flag(self):
        self.ask()
        self.assertNotIn('--effort', self.argv)

    def test_the_system_prompt_travels_separately(self):
        self.ask()
        self.assertEqual(self.flag('--append-system-prompt'), 'Ты ассистент')

    def test_the_dialogue_is_labelled_in_one_prompt(self):
        self.ask()
        prompt = self.flag('-p')
        self.assertIn('Пользователь: как дела', prompt)
        self.assertIn('Ассистент: здравствуй', prompt)
        self.assertNotIn('Ты ассистент', prompt, "системный промпт ушёл дважды")


class TestFlatten(unittest.TestCase):
    def test_tool_turns_from_another_provider_are_dropped(self):
        # У этого провайдера инструментов нет, а половина tool-блока читается
        # моделью как шум.
        system, prompt = flatten([
            {"role": "user", "content": "запусти"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "{}", "tool_call_id": "1"},
            {"role": "user", "content": "и?"},
        ])
        self.assertNotIn('tool', prompt)
        self.assertEqual(prompt.count('Пользователь:'), 2)


class TestFailures(CliTestCase):
    def test_a_nonzero_exit_becomes_a_message(self):
        result = self.ask(code=1, stdout=b'')
        self.assertTrue(result.error)

    def test_an_error_envelope_becomes_a_message(self):
        result = self.ask(stdout=json.dumps(
            {"is_error": True, "result": "Credit balance is too low"}).encode())
        self.assertIn('Credit', result.error)

    def test_garbage_output_becomes_a_message(self):
        result = self.ask(stdout=b'not json at all')
        self.assertIn('JSON', result.error)

    def test_an_empty_history_is_refused_before_spawning(self):
        result = self.ask(messages=[{"role": "system", "content": "s"}])
        self.assertTrue(result.error)
        self.assertEqual(self.argv, [], "процесс запускался ради пустого запроса")


class TestAvailability(unittest.TestCase):
    def test_the_binary_is_the_credential(self):
        with mock.patch('shutil.which', return_value='/opt/bin/claude'):
            self.assertEqual(ClaudeCodeProvider.find_api_key(), '/opt/bin/claude')

    def test_no_cli_means_the_provider_is_skipped(self):
        with mock.patch('shutil.which', return_value=None):
            self.assertIsNone(ClaudeCodeProvider.find_api_key())


if __name__ == '__main__':
    unittest.main()
