"""Wiring: what starts, what shuts down, what is registered."""
import unittest
from types import SimpleNamespace
from unittest import mock

from assistant import app
from fakes import FakeBot, FakeProvider, run


class FakeApp:
    def __init__(self):
        self.bot_data = {}
        self.bot = FakeBot()


class TestPostInit(unittest.TestCase):
    def test_defaults_come_from_the_first_ready_provider(self):
        provider = FakeProvider(default_model='m2')
        fake = FakeApp()
        with mock.patch.object(app, 'build_providers',
                               return_value={'fake': provider}) as built:
            built.return_value = {'fake': provider}
            run(app.post_init(fake))

        self.assertEqual(fake.bot_data['default_provider'], 'fake')
        self.assertEqual(fake.bot_data['default_model'], 'm2')
        self.assertIs(fake.bot_data['providers']['fake'], provider)

    def test_bot_commands_are_published(self):
        fake = FakeApp()
        with mock.patch.object(app, 'build_providers',
                               return_value={'fake': FakeProvider()}):
            run(app.post_init(fake))
        self.assertIn(('cancel', 'Прервать текущий запрос'), fake.bot.commands)


class TestPostShutdown(unittest.TestCase):
    def test_every_provider_is_closed(self):
        first, second = FakeProvider(), FakeProvider()
        fake = FakeApp()
        fake.bot_data['providers'] = {'a': first, 'b': second}
        run(app.post_shutdown(fake))
        self.assertTrue(first.closed and second.closed)

    def test_a_provider_failing_to_close_does_not_stop_the_others(self):
        class Stubborn(FakeProvider):
            name = 'stubborn'

            async def close(self):
                raise RuntimeError('socket stuck')

        healthy = FakeProvider()
        fake = FakeApp()
        fake.bot_data['providers'] = {'bad': Stubborn(), 'good': healthy}
        run(app.post_shutdown(fake))
        self.assertTrue(healthy.closed)

    def test_shutdown_before_startup_finished(self):
        run(app.post_shutdown(FakeApp()))


class TestBuildApplication(unittest.TestCase):
    def test_handlers_and_persistence_are_wired(self):
        built = app.build_application()
        # group -1 holds the command logger, group 0 the real handlers.
        self.assertIn(-1, built.handlers)
        self.assertGreaterEqual(len(built.handlers[0]), 8)
        self.assertEqual(type(built.persistence).__name__, 'PicklePersistence')
        self.assertGreater(built.update_processor.max_concurrent_updates, 1)


class TestMain(unittest.TestCase):
    def test_main_validates_then_polls(self):
        polled = SimpleNamespace(called=False)

        class Runner:
            def run_polling(self, **kwargs):
                polled.called = True

        with mock.patch.object(app, 'setup_logging'), \
                mock.patch.object(app, 'build_application', return_value=Runner()):
            app.main()

        self.assertTrue(polled.called)


if __name__ == '__main__':
    unittest.main()
