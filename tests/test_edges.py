"""The branches the happy path never reaches: failures, fallbacks, odd input."""
import asyncio
import logging
import os
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from telegram.error import BadRequest

from assistant import formatting, logging_setup, state
from assistant.access import chat_is_allowed
from assistant.agent import execute_calls
from assistant.config import _env, parse_user_ids
from assistant.handlers import commands, errors, messages
from assistant.providers.base import ChatResult
from assistant.tools import ToolContext, execute_tool
from assistant.tools.guards import is_path_allowed, is_write_allowed, resolve
from assistant.tools.system import collect_system_info
from fakes import FakeBot, FakeContext, FakeMessage, FakeProvider, FakeUpdate, authorized, run

NOW = lambda: datetime.now(timezone.utc)  # noqa: E731

SCRATCH = Path('/tmp/assistant_edge_tests')


class TestSystemInfo(unittest.TestCase):
    def test_battery_is_reported_when_present(self):
        battery = SimpleNamespace(percent=88.4, power_plugged=False, secsleft=3600)
        with mock.patch('psutil.sensors_battery', return_value=battery):
            info = collect_system_info()
        self.assertEqual(info['battery'], {'percent': 88, 'plugged_in': False,
                                           'secs_left': 3600})

    def test_unknown_time_left_is_not_a_number(self):
        battery = SimpleNamespace(percent=50, power_plugged=True, secsleft=-2)
        with mock.patch('psutil.sensors_battery', return_value=battery):
            info = collect_system_info()
        self.assertIsNone(info['battery']['secs_left'])

    def test_a_machine_without_a_battery(self):
        with mock.patch('psutil.sensors_battery', return_value=None):
            info = collect_system_info()
        self.assertNotIn('battery', info)
        self.assertIn('os', info)

    def test_the_tool_returns_the_same_thing(self):
        result = run(execute_tool('get_system_info', {}, ToolContext(user_id=1)))
        with authorized(1):
            result = run(execute_tool('get_system_info', {}, ToolContext(user_id=1)))
        self.assertIn('cpu_count', result)


class TestLoggingSetup(unittest.TestCase):
    def setUp(self):
        self.saved = logging.getLogger().handlers[:]

    def tearDown(self):
        logging.getLogger().handlers = self.saved

    def test_setup_installs_console_and_rotating_file(self):
        SCRATCH.mkdir(exist_ok=True)
        logging_setup.setup_logging(log_path=SCRATCH / 'test.log')
        handlers = logging.getLogger().handlers
        self.assertEqual(len(handlers), 2)
        self.assertEqual(logging.getLogger('httpx').level, logging.WARNING)

        logging.getLogger('x').info('проверка записи')
        self.assertTrue((SCRATCH / 'test.log').exists())

    def test_secrets_from_the_environment_are_found(self):
        os.environ['EDGE_TEST_API_KEY'] = 'super-secret-value'
        self.addCleanup(os.environ.pop, 'EDGE_TEST_API_KEY', None)
        secrets = logging_setup.RedactFilter._secrets_from_env()
        self.assertIn('super-secret-value', secrets)

    def test_short_values_are_not_treated_as_secrets(self):
        os.environ['EDGE_TEST_SHORT_KEY'] = 'abc'
        self.addCleanup(os.environ.pop, 'EDGE_TEST_SHORT_KEY', None)
        self.assertNotIn('abc', logging_setup.RedactFilter._secrets_from_env())

    def test_a_record_without_secrets_passes_untouched(self):
        record = logging.LogRecord('t', logging.INFO, __file__, 1, 'чисто', (), None)
        logging_setup.RedactFilter(['hunter2']).filter(record)
        self.assertEqual(record.getMessage(), 'чисто')


class TestErrorReply(unittest.TestCase):
    def test_the_user_is_told_something_broke(self):
        message = FakeMessage()
        update = SimpleNamespace(effective_message=message)
        context = FakeContext()
        context.error = RuntimeError('boom')
        with mock.patch.object(errors, 'Update', SimpleNamespace):
            run(errors.error_handler(update, context))
        self.assertIn('Внутренняя ошибка', message.replies[0])

    def test_a_failing_reply_is_swallowed(self):
        class Mute(FakeMessage):
            async def reply_text(self, text, **kwargs):
                raise RuntimeError('chat is gone')

        update = SimpleNamespace(effective_message=Mute())
        context = FakeContext()
        context.error = RuntimeError('boom')
        with mock.patch.object(errors, 'Update', SimpleNamespace):
            run(errors.error_handler(update, context))


class TestFormattingFallbacks(unittest.TestCase):
    def test_rejected_html_is_retried_as_plain_text(self):
        class Picky(FakeMessage):
            async def reply_text(self, text, **kwargs):
                if kwargs.get('parse_mode'):
                    raise BadRequest('cannot parse entities')
                self.replies.append(text)
                return self

        message = Picky()
        run(formatting.send_text(message, '**жирный** текст'))
        self.assertEqual(message.replies, ['жирный текст'])

    def test_an_empty_answer_still_says_something(self):
        message = FakeMessage()
        run(formatting.send_text(message, '   '))
        self.assertIn('пустой ответ', message.replies[0])

    def test_stripped_empty_chunk_is_not_resent(self):
        class Picky(FakeMessage):
            async def reply_text(self, text, **kwargs):
                if kwargs.get('parse_mode'):
                    raise BadRequest('nope')
                self.replies.append(text)
                return self

        message = Picky()
        run(formatting.send_text(message, '<b></b>'))
        self.assertEqual(message.replies, [])

    def test_typing_indicator_starts_and_stops(self):
        bot = FakeBot()

        async def scenario():
            async with formatting.TypingAction(bot, 7):
                await asyncio.sleep(0)

        run(scenario())
        self.assertEqual(bot.actions[0][0], 7)

    def test_typing_survives_a_failing_bot(self):
        class Broken(FakeBot):
            async def send_chat_action(self, chat_id, action):
                raise RuntimeError('network')

        async def scenario():
            async with formatting.TypingAction(Broken(), 7):
                await asyncio.sleep(0.01)

        run(scenario())

    def test_forbidden_tags_and_attributes_are_dropped(self):
        html = formatting.format_for_telegram(
            '<script>alert(1)</script><a href="javascript:evil()">клик</a>'
            '<span class="other">x</span><tg-emoji emoji-id="abc">y</tg-emoji>'
        )
        self.assertNotIn('script', html)
        self.assertNotIn('javascript', html)
        self.assertNotIn('<span', html)
        self.assertNotIn('<tg-emoji', html)

    def test_allowed_rich_markup_survives(self):
        html = formatting.format_for_telegram(
            '<a href="https://example.com">ссылка</a>'
            '<span class="tg-spoiler">секрет</span>'
            '<tg-emoji emoji-id="5368324170671202286">🔥</tg-emoji>'
            '<br><p>абзац</p>'
        )
        self.assertIn('href="https://example.com"', html)
        self.assertIn('class="tg-spoiler"', html)
        self.assertIn('emoji-id="5368324170671202286"', html)

    def test_stray_closing_tag_is_ignored(self):
        self.assertEqual(formatting.format_for_telegram('текст</b>'), 'текст')

    def test_self_closing_tag_becomes_a_newline(self):
        self.assertIn('\n', formatting.format_for_telegram('строка<br/>строка'))


class TestGuardEdges(unittest.TestCase):
    def test_an_unresolvable_path_is_refused(self):
        with mock.patch('assistant.tools.guards.Path.resolve',
                        side_effect=RuntimeError('bad path')):
            self.assertIsNone(resolve('/tmp/x'))
            self.assertFalse(is_path_allowed('/tmp/x'))

    def test_write_check_refuses_what_read_check_refused(self):
        self.assertFalse(is_write_allowed('/etc/hosts'))

    def test_null_byte_in_a_path(self):
        self.assertFalse(is_path_allowed('/tmp/\x00evil'))


class TestToolEdges(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)

    def test_shell_timeout_kills_the_process_group(self):
        with authorized(1):
            result = run(execute_tool(
                'run_shell', {'command': 'sleep 5', 'timeout': 1},
                ToolContext(user_id=1, confirmed=True),
            ))
        self.assertIn('таймаут', result['error'].lower())

    def test_a_nonsense_timeout_falls_back_to_the_default(self):
        with authorized(1):
            result = run(execute_tool(
                'run_shell', {'command': 'printf ok', 'timeout': 'скоро'},
                ToolContext(user_id=1, confirmed=True),
            ))
        self.assertEqual(result['stdout'], 'ok')

    def test_a_nonsense_offset_reads_from_the_start(self):
        path = SCRATCH / 'offset.txt'
        path.write_text('содержимое', encoding='utf-8')
        with authorized(1):
            result = run(execute_tool(
                'read_file', {'path': str(path), 'offset': 'начало'},
                ToolContext(user_id=1),
            ))
        self.assertEqual(result['offset'], 0)

    def test_listing_a_long_directory_is_truncated(self):
        crowd = SCRATCH / 'crowd'
        crowd.mkdir(exist_ok=True)
        for i in range(120):
            (crowd / f'{i:03}.txt').touch()
        with authorized(1):
            result = run(execute_tool('list_dir', {'path': str(crowd)},
                                      ToolContext(user_id=1)))
        self.assertTrue(result['truncated'])
        self.assertEqual(len(result['items']), 100)

    def test_reading_a_long_file_is_truncated(self):
        path = SCRATCH / 'long.txt'
        path.write_text('я' * 20_000, encoding='utf-8')
        with authorized(1):
            result = run(execute_tool('read_file', {'path': str(path)},
                                      ToolContext(user_id=1)))
        self.assertTrue(result['truncated'])

    def test_malformed_tool_arguments_are_reported_to_the_model(self):
        history: list[dict] = []
        bad = {"id": "a", "type": "function",
               "function": {"name": "run_shell", "arguments": "{не json}"}}
        with authorized(1):
            run(execute_calls([bad], history, ToolContext(user_id=1)))
        self.assertIn('invalid JSON', history[0]['content'])

    def test_an_unknown_tool_is_reported_to_the_model(self):
        history: list[dict] = []
        call = {"id": "a", "type": "function",
                "function": {"name": "nope", "arguments": "{}"}}
        with authorized(1):
            run(execute_calls([call], history, ToolContext(user_id=1)))
        self.assertIn('Unknown tool', history[0]['content'])


class TestLastUncoveredBranches(unittest.TestCase):
    """The failure paths that never show up on a good day."""

    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)

    def test_an_unresolvable_allowed_root_is_skipped(self):
        class Broken:
            def resolve(self):
                raise RuntimeError('mount is gone')

        from assistant.tools import guards
        with mock.patch.object(guards, 'ALLOWED_BASE_PATHS', [Broken(), Path('/tmp')]):
            self.assertTrue(is_path_allowed('/tmp/ok.txt'))

    def test_writing_over_the_bots_own_code_is_refused(self):
        from assistant.config import PACKAGE_DIR
        with authorized(1):
            result = run(execute_tool(
                'write_file', {'path': str(PACKAGE_DIR / 'app.py'), 'content': 'x'},
                ToolContext(user_id=1, confirmed=True),
            ))
        self.assertIn('собственные файлы', result['error'])

    def test_listing_outside_the_allowed_roots_is_refused(self):
        with authorized(1):
            result = run(execute_tool('list_dir', {'path': '/etc'},
                                      ToolContext(user_id=1)))
        self.assertIn('не разрешён', result['error'])

    def test_a_dead_process_group_falls_back_to_killing_the_process(self):
        with mock.patch('os.killpg', side_effect=ProcessLookupError), authorized(1):
            result = run(execute_tool(
                'run_shell', {'command': 'sleep 5', 'timeout': 1},
                ToolContext(user_id=1, confirmed=True),
            ))
        self.assertIn('таймаут', result['error'].lower())

    def test_language_class_on_raw_code_is_kept(self):
        html = formatting.format_for_telegram(
            '<pre><code class="language-python">print(1)</code></pre>'
        )
        self.assertIn('class="language-python"', html)

    def test_an_unknown_code_class_is_dropped(self):
        html = formatting.format_for_telegram('<code class="hljs">x</code>')
        self.assertNotIn('hljs', html)

    def test_a_long_answer_is_split_and_tags_reopened(self):
        body = ' '.join(f'слово{i}' for i in range(1500))
        chunks = formatting.split_html(f'<b>{body}</b>')
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), formatting.TELEGRAM_LIMIT)
            self.assertTrue(chunk.startswith('<b>') and chunk.endswith('</b>'))

    def test_a_single_unbreakable_word_is_still_split(self):
        chunks = formatting.split_html('я' * (formatting.TELEGRAM_LIMIT * 2))
        self.assertGreater(len(chunks), 1)

    def test_a_tag_longer_than_the_whole_limit(self):
        # Nothing has been buffered yet when the flush is triggered.
        huge = '<' + 'a' * (formatting.TELEGRAM_LIMIT + 10) + '>'
        chunks = formatting.split_html(huge + 'хвост' * 200)
        self.assertEqual(len(chunks), 2)

    def test_many_tags_in_a_row_near_the_limit(self):
        piece = '<i>x</i>' * 700
        chunks = formatting.split_html(piece)
        self.assertGreater(len(chunks), 1)

    def test_a_tool_result_that_is_not_an_object(self):
        from assistant.providers import GoogleAIProvider
        contents = GoogleAIProvider.to_contents([
            {"role": "assistant", "content": "", "_raw": object(), "_provider": "google",
             "tool_calls": [{"id": "a", "type": "function",
                             "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "name": "t", "content": "[1, 2]"},
        ])
        self.assertEqual(contents[1].parts[0].function_response.response, {"result": [1, 2]})

    def test_media_models_all_silent_returns_nothing(self):
        from assistant.providers import GoogleAIProvider

        class Silent:
            async def generate_content(self, model, contents, config=None):
                return SimpleNamespace(text='')

        provider = GoogleAIProvider('key')
        provider.client = SimpleNamespace(aio=SimpleNamespace(models=Silent()))
        self.assertEqual(run(provider.describe_media(b'x', 'audio/ogg', 'p')), '')

    def test_a_parked_call_with_broken_arguments_still_describes_itself(self):
        from assistant.agent import pending_command
        command = pending_command([{"id": "a", "type": "function",
                                    "function": {"name": "run_shell",
                                                 "arguments": "{сломано}"}}])
        self.assertIn('run_shell', command)


class TestAccessEdges(unittest.TestCase):
    def test_a_chat_with_an_authorized_member_is_allowed(self):
        bot = FakeBot(member_status='member')
        with authorized(5):
            self.assertTrue(run(chat_is_allowed(-100, bot, sender_id=99)))

    def test_a_chat_the_authorized_user_left_is_not(self):
        from telegram.constants import ChatMemberStatus
        bot = FakeBot(member_status=ChatMemberStatus.LEFT)
        with authorized(5):
            self.assertFalse(run(chat_is_allowed(-200, bot, sender_id=99)))

    def test_an_api_failure_is_treated_as_not_a_member(self):
        bot = FakeBot(member_status='raise')
        with authorized(5):
            self.assertFalse(run(chat_is_allowed(-300, bot, sender_id=99)))

    def test_the_verdict_is_cached(self):
        # The second bot raises on every membership query, so True can only
        # come from the cache. assertTrue(True) here proved nothing, and the
        # cache could be deleted outright with the suite still green.
        bot = FakeBot(member_status='member')
        with authorized(5):
            run(chat_is_allowed(-400, bot, sender_id=99))
            self.assertTrue(
                run(chat_is_allowed(-400, FakeBot(member_status='raise'), sender_id=99))
            )


class TestConfigParsing(unittest.TestCase):
    def test_a_non_numeric_setting_falls_back(self):
        os.environ['EDGE_TEST_INT'] = 'много'
        self.addCleanup(os.environ.pop, 'EDGE_TEST_INT', None)
        self.assertEqual(_env('EDGE_TEST_INT', 7), 7)

    def test_a_non_numeric_float_setting_falls_back(self):
        os.environ['EDGE_TEST_FLOAT'] = 'быстро'
        self.addCleanup(os.environ.pop, 'EDGE_TEST_FLOAT', None)
        self.assertEqual(_env('EDGE_TEST_FLOAT', 1.5, float), 1.5)

    def test_user_ids_survive_junk(self):
        self.assertEqual(parse_user_ids('1, x, 2'), frozenset({1, 2}))


class TestCancelledTurn(unittest.TestCase):
    def test_cancel_reaches_the_turn_the_message_handler_parked(self):
        """/cancel end to end, not commands.cancel against a hand-parked task.

        The wiring is the whole feature - the turn parks itself inside the lock
        and /cancel has to find it there - and asserting only that no task is
        left behind passed just as well when nothing was ever parked.
        """
        class Slow(FakeProvider):
            async def chat_completion(self, messages, model, tools=None, effort=""):
                await asyncio.sleep(10)
                return ChatResult(text='поздно')

        async def scenario():
            context = FakeContext(providers={'slow': Slow()})
            message = FakeMessage('вопрос', date=NOW())
            turn = asyncio.create_task(
                messages.handle_message(FakeUpdate(message), context)
            )
            await asyncio.sleep(0.05)  # let it reach the provider call
            stop = FakeMessage('/cancel', date=NOW())
            await commands.cancel(FakeUpdate(stop), context)
            try:
                await turn
            except asyncio.CancelledError:
                pass
            return context, message, stop

        with authorized(1):
            context, message, stop = run(scenario())
        self.assertEqual(stop.replies, ['Прервано.'])
        self.assertEqual(message.replies, [])  # the slow answer never landed
        self.assertIsNone(state.take_task(context, 1, 1))


if __name__ == '__main__':
    unittest.main()
