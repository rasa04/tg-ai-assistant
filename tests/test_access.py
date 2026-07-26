import unittest

from assistant.access import RateLimitBucket, ChatCache, rate_limit_buckets, prune_rate_limits
from assistant.config import Settings, parse_user_ids, settings


class TestRateLimit(unittest.TestCase):
    def test_window_blocks_after_limit(self):
        bucket = RateLimitBucket()
        for _ in range(settings.max_requests_per_window):
            self.assertTrue(bucket.allow())
        self.assertFalse(bucket.allow())

    def test_buckets_are_independent(self):
        first, second = RateLimitBucket(), RateLimitBucket()
        first.allow()
        self.assertEqual(len(second.timestamps), 0)

    def test_prune_drops_idle_buckets(self):
        rate_limit_buckets.clear()
        rate_limit_buckets[123].timestamps = []
        prune_rate_limits()
        self.assertNotIn(123, rate_limit_buckets)


class TestChatCache(unittest.TestCase):
    def test_roundtrip(self):
        cache = ChatCache(ttl=60)
        self.assertIsNone(cache.get(1))
        cache.set(1, True)
        self.assertTrue(cache.get(1))

    def test_expiry(self):
        cache = ChatCache(ttl=0)
        cache.set(1, True)
        self.assertIsNone(cache.get(1))

    def test_stats_counts_both_sides(self):
        cache = ChatCache(ttl=60)
        cache.set(1, True)
        cache.set(2, False)
        self.assertEqual(cache.stats(), (1, 1))


class TestSettings(unittest.TestCase):
    def test_parses_mixed_separators(self):
        self.assertEqual(parse_user_ids("1, 2  3"), frozenset({1, 2, 3}))

    def test_ignores_garbage(self):
        self.assertEqual(parse_user_ids("1, abc, 2"), frozenset({1, 2}))

    def test_empty_is_empty(self):
        self.assertEqual(parse_user_ids(""), frozenset())

    def test_validate_requires_token(self):
        with self.assertRaises(RuntimeError):
            Settings(telegram_token=None, authorized_users=frozenset({1})).validate()

    def test_validate_requires_authorized_users(self):
        with self.assertRaises(RuntimeError):
            Settings(telegram_token="t", authorized_users=frozenset()).validate()

    def test_valid_settings_pass(self):
        Settings(telegram_token="t", authorized_users=frozenset({1})).validate()


if __name__ == '__main__':
    unittest.main()
