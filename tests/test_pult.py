"""Пульт: разбор показаний мака и кнопки под ними.

Ни одна команда не запускается - `run_command` подменяется, а на вход идёт
настоящий вывод, снятый с этой машины.
"""
import unittest
from unittest import mock

from assistant.config import settings
from assistant.handlers import pult
from fakes import FakeMessage, FakeQuery, FakeUpdate, run

OWNER = 7280158232
SECOND_ACCOUNT = 511703056
GROUP = -1001234567890

BATTERY = '''
    "CurrentCapacity" = 25
    "IsCharging" = No
    "ExternalConnected" = No
    "TimeRemaining" = 239
    "CycleCount" = 598
    "DesignCapacity" = 8694
    "AppleRawMaxCapacity" = 7664
    "Temperature" = 3069
    "VirtualTemperature" = 3369
'''
VOLUME = 'output volume:31, input volume:47, alert volume:100, output muted:false\n'
LOAD = '{ 18.00 8.25 7.88 }\n10\n'


class PultTestCase(unittest.TestCase):
    def setUp(self):
        saved = settings.owner_id
        object.__setattr__(settings, 'owner_id', OWNER)
        self.addCleanup(object.__setattr__, settings, 'owner_id', saved)
        self.commands: list[str] = []

    def machine(self, volume: str = VOLUME, awake: bool = True):
        """Замещает единственный шов до системы - запуск команд."""
        async def fake(command, timeout):
            self.commands.append(command)
            if 'AppleSmartBattery' in command:
                return {"stdout": BATTERY, "returncode": 0}
            if 'get volume settings' in command:
                return {"stdout": volume, "returncode": 0}
            if 'vm.loadavg' in command:
                return {"stdout": LOAD, "returncode": 0}
            if 'pmset -g' in command:
                return {"stdout": "SleepDisabled\t\t1\n" if awake else "", "returncode": 0}
            return {"stdout": "", "returncode": 0}

        for module in (pult, pult.lid):
            patcher = mock.patch.object(module, 'run_command', fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tap(self, data: str, user_id: int = OWNER, chat_id: int = OWNER) -> FakeQuery:
        query = FakeQuery(data, user_id=user_id)
        run(pult.pult_callback(
            FakeUpdate(user_id=user_id, chat_id=chat_id, callback_query=query), None
        ))
        return query


class TestReadings(PultTestCase):
    def test_the_battery_dump_becomes_numbers(self):
        snap = pult.battery(BATTERY)
        self.assertEqual(snap['percent'], 25)
        self.assertFalse(snap['charging'])
        self.assertEqual(snap['minutes'], 239)
        self.assertEqual(snap['cycles'], 598)
        self.assertEqual(snap['health'], 88)  # 7664 из 8694

    def test_the_package_sensor_is_what_gets_shown(self):
        # Поверхностный датчик занижает: человек спрашивает, горячая ли машина.
        self.assertAlmostEqual(pult.battery(BATTERY)['temp'], 33.69)

    def test_a_still_counting_estimate_is_not_45_days(self):
        # 65535 - это «пока считаю», и в минутах оно выглядит как полтора месяца.
        self.assertIsNone(pult.battery('"TimeRemaining" = 65535')['minutes'])

    def test_mute_is_read_from_the_same_call_as_the_level(self):
        # `output volume of (get volume settings)` mute не видит вовсе, а второй
        # вызов osascript стоит ещё 180мс.
        muted = pult.volume('output volume:50, output muted:true')
        self.assertEqual(muted['level'], 50)
        self.assertTrue(muted['muted'])

    def test_load_is_reported_against_the_core_count(self):
        parsed = pult.load(LOAD)
        self.assertEqual(parsed['load'], 18.0)
        self.assertEqual(parsed['cores'], 10)


class TestTruncation(PultTestCase):
    def test_the_battery_command_asks_only_for_the_keys_it_parses(self):
        # Полный дамп больше, чем run_command отдаёт наружу (последние 5000
        # символов): строка BatteryData на несколько килобайт вытесняет голову,
        # и заряд читается как 0%. Фильтр в самой команде - единственное, что
        # это держит.
        for key in ('CurrentCapacity', 'IsCharging', 'VirtualTemperature', 'CycleCount'):
            self.assertIn(key, pult.BATTERY)
        self.assertIn('grep', pult.BATTERY)


class TestScreen(PultTestCase):
    def test_muted_shows_as_off_rather_than_zero(self):
        self.machine(volume='output volume:31, output muted:true')
        snap = run(pult.snapshot())
        self.assertIn('🔇', pult.text(snap))
        self.assertNotIn('31%', pult.text(snap))

    def test_the_screen_names_every_asked_for_metric(self):
        self.machine()
        text = pult.text(run(pult.snapshot()))
        self.assertIn('25%', text)      # заряд
        self.assertIn('33.7°C', text)   # температура
        self.assertIn('31%', text)      # громкость

    def test_the_lid_state_is_visible_and_togglable(self):
        self.machine(awake=False)
        snap = run(pult.snapshot())
        self.assertIn('заснёт', pult.text(snap))
        labels = [b.text for row in pult.keyboard(snap).inline_keyboard for b in row]
        self.assertIn('🧛 не спать', labels)


class TestControls(PultTestCase):
    def test_volume_steps_from_the_current_level(self):
        self.machine()
        self.tap('pult:vol:+')
        self.assertIn("set volume output volume 41", ' '.join(self.commands))

    def test_volume_never_leaves_the_range(self):
        # osascript зажимает молча, и ползунок разъехался бы с машиной.
        self.machine(volume='output volume:95, output muted:false')
        self.tap('pult:vol:+')
        self.assertIn("set volume output volume 100", ' '.join(self.commands))

    def test_mute_toggles_to_the_other_state(self):
        self.machine(volume='output volume:31, output muted:true')
        self.tap('pult:mute')
        self.assertIn("set volume output muted false", ' '.join(self.commands))


class TestOnlyTheOwner(PultTestCase):
    def test_the_second_account_touches_nothing(self):
        self.machine()
        query = self.tap('pult:vol:+', user_id=SECOND_ACCOUNT, chat_id=SECOND_ACCOUNT)
        self.assertEqual(self.commands, [], "команда ушла на машину от постороннего")
        self.assertIn('владельцу', query.answers[0])

    def test_a_group_touches_nothing(self):
        self.machine()
        self.tap('pult:mute', user_id=OWNER, chat_id=GROUP)
        self.assertEqual(self.commands, [])

    def test_the_command_stays_silent_for_a_stranger(self):
        self.machine()
        message = FakeMessage()
        run(pult.show_pult(
            FakeUpdate(message=message, user_id=SECOND_ACCOUNT, chat_id=SECOND_ACCOUNT), None
        ))
        self.assertEqual(message.replies, [])


if __name__ == '__main__':
    unittest.main()
