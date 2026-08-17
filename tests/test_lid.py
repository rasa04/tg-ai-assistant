"""The lid-sleep switch: what pmset is asked to do.

`pmset` is never executed here - `run_command` is the one seam, and every test
replaces it, so the command line that would have run is inspected instead.
Who may flip it is a question about the button, and that lives in test_pult.
"""
import unittest
from unittest import mock

from assistant.config import settings
from assistant.handlers import lid
from fakes import run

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
        self.shell({"returncode": 0})
        run(lid.switch(True))
        self.assertEqual(self.commands[0], 'sudo -n pmset -a disablesleep 1')

    def test_off_asks_for_zero(self):
        self.shell({"returncode": 0})
        run(lid.switch(False))
        self.assertEqual(self.commands[0], 'sudo -n pmset -a disablesleep 0')

    def test_a_missing_sudoers_rule_explains_itself(self):
        self.shell({"returncode": 1, "stderr": "sudo: a password is required"})
        self.assertIn("README", run(lid.switch(True)))



if __name__ == '__main__':
    unittest.main()
