import logging
import unittest

from assistant.logging_setup import REDACTED, RedactFilter


def record(message: str) -> logging.LogRecord:
    return logging.LogRecord("t", logging.INFO, "p", 1, message, (), None)


class TestRedactFilter(unittest.TestCase):
    def test_secret_is_masked(self):
        entry = record("GET https://api.telegram.org/botSUPERSECRETTOKEN/getMe")
        RedactFilter(secrets=["SUPERSECRETTOKEN"]).filter(entry)
        self.assertNotIn("SUPERSECRETTOKEN", entry.getMessage())
        self.assertIn(REDACTED, entry.getMessage())

    def test_multiple_secrets_are_masked(self):
        entry = record("a=AAA b=BBB")
        RedactFilter(secrets=["AAA", "BBB"]).filter(entry)
        self.assertEqual(entry.getMessage(), f"a={REDACTED} b={REDACTED}")

    def test_clean_message_is_untouched(self):
        entry = record("nothing to see")
        RedactFilter(secrets=["AAA"]).filter(entry)
        self.assertEqual(entry.getMessage(), "nothing to see")

    def test_no_secrets_configured_is_a_passthrough(self):
        entry = record("anything")
        self.assertTrue(RedactFilter(secrets=[]).filter(entry))

    def test_formatted_message_is_redacted(self):
        entry = logging.LogRecord("t", logging.INFO, "p", 1, "token=%s", ("AAA",), None)
        RedactFilter(secrets=["AAA"]).filter(entry)
        self.assertEqual(entry.getMessage(), f"token={REDACTED}")


if __name__ == '__main__':
    unittest.main()
