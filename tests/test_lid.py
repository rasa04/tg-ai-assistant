"""The lid-sleep switch: who may flip it, and what pmset is asked to do.

`pmset` is never executed here - `run_command` is the one seam, and every test
replaces it, so the command line that would have run is inspected instead.
"""
import unittest
from unittest import mock

from assistant.config import settings
from assistant.handlers import lid
from fakes import FakeQuery, FakeUpdate, run

OWNER = 7280158232
SECOND_ACCOUNT = 511703056
GROUP = -1001234567890

AWAKE = "System-wide power settings:\n SleepDisabled\t\t1\nCurrently in use:\n sleep 0\n"
ASLEEP = "Currently in use:\n sleep 0\n displaysleep 10\n"


class LidTestCase(unittest.TestCase):
    def setUp(self):
        saved = settings.owner_id
        object.__setattr__(settings, 'owner_id', OWNER)
        self.addCleanup(object.__setattr__, settings, 'owner_id', saved)
        self.commands: list[str] = []

    def shell(self, *results):
        """Replaces run_command, recording every command line it is given."""
        queue = list(results)

        async def fake(command, timeout):
            self.commands.append(command)
            return queue.pop(0) if queue else {"stdout": "", "returncode": 0}

        patcher = mock.patch.object(lid, 'run_command', fake)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tap(self, data: str, user_id: int = OWNER, chat_id: int = OWNER) -> FakeQuery:
        query = FakeQuery(data, user_id=user_id)
        update = FakeUpdate(user_id=user_id, chat_id=chat_id, callback_query=query)
        run(lid.lid_callback(update, None))
        return query


class TestReadingState(LidTestCase):
    def test_sleep_disabled_one_reads_as_awake(self):
        self.shell({"stdout": AWAKE, "returncode": 0})
        self.assertIs(run(lid.current()), True)

    def test_the_line_is_absent_when_the_mac_still_sleeps(self):
        self.shell({"stdout": ASLEEP, "returncode": 0})
        self.assertIs(run(lid.current()), False)

    def test_a_failed_pmset_is_unknown_rather_than_off(self):
        # Reporting "will sleep" for a broken pmset invites closing the lid.
        self.shell({"stdout": "", "returncode": 1})
        self.assertIsNone(run(lid.current()))


class TestFlipping(LidTestCase):
    def test_only_the_two_spellings_sudoers_grants_are_used(self):
        self.shell({"returncode": 0}, {"stdout": AWAKE, "returncode": 0})
        self.tap('lid:1')
        self.assertEqual(self.commands[0], 'sudo -n pmset -a disablesleep 1')

    def test_off_asks_for_zero(self):
        self.shell({"returncode": 0}, {"stdout": ASLEEP, "returncode": 0})
        self.tap('lid:0')
        self.assertEqual(self.commands[0], 'sudo -n pmset -a disablesleep 0')

    def test_a_missing_sudoers_rule_explains_itself(self):
        self.shell({"returncode": 1, "stderr": "sudo: a password is required"})
        query = self.tap('lid:1')
        self.assertIn("README", query.answers[0])


class TestOnlyTheOwnerFlipsIt(LidTestCase):
    def test_the_second_authorized_account_is_refused(self):
        self.shell()
        query = self.tap('lid:1', user_id=SECOND_ACCOUNT, chat_id=SECOND_ACCOUNT)
        self.assertEqual(self.commands, [], "pmset was reached by a non-owner")
        self.assertIn("владельцу", query.answers[0])

    def test_the_owner_in_a_group_is_refused(self):
        # The card would be tappable by everyone the group holds.
        self.shell()
        self.tap('lid:1', user_id=OWNER, chat_id=GROUP)
        self.assertEqual(self.commands, [])

    def test_an_unset_owner_id_refuses_everyone(self):
        object.__setattr__(settings, 'owner_id', 0)
        self.shell()
        self.tap('lid:1')
        self.assertEqual(self.commands, [])


if __name__ == '__main__':
    unittest.main()
