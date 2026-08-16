"""The button menu: what each account is offered, and what a tap does."""
import unittest
from unittest import mock

from assistant import state
from assistant.config import settings
from assistant.handlers import menu
from fakes import FakeContext, FakeMessage, FakeQuery, FakeUpdate, run

OWNER = 7280158232
SECOND_ACCOUNT = 511703056
GROUP = -1001234567890

SESSIONS = {"sessions": [
    {"name": "chatty", "cwd": "/Users/o/lab/ai", "status": "idle",
     "idle_seconds": 120, "messageable": True},
    {"name": "deaf", "cwd": "/Users/o/lab/old", "status": "busy",
     "idle_seconds": 5, "messageable": False},
]}


def targets(markup) -> list[str]:
    return [button.callback_data for row in markup.inline_keyboard for button in row]


class MenuTestCase(unittest.TestCase):
    def setUp(self):
        saved = settings.owner_id
        object.__setattr__(settings, 'owner_id', OWNER)
        self.addCleanup(object.__setattr__, settings, 'owner_id', saved)
        self.context = FakeContext()

    def tap(self, data: str, user_id: int = OWNER, chat_id: int = OWNER) -> FakeQuery:
        query = FakeQuery(data, user_id=user_id)
        update = FakeUpdate(user_id=user_id, chat_id=chat_id, callback_query=query)
        run(menu.menu_callback(update, self.context))
        return query

    def open_menu(self, user_id: int = OWNER, chat_id: int = OWNER) -> FakeMessage:
        message = FakeMessage()
        update = FakeUpdate(message=message, user_id=user_id, chat_id=chat_id)
        run(menu.show_menu(update, self.context))
        return message


class TestWhoSeesWhat(MenuTestCase):
    def test_the_owner_gets_the_session_and_lid_buttons(self):
        markup = self.open_menu().markups[0]
        self.assertIn('menu:sessions', targets(markup))
        self.assertIn('menu:lid', targets(markup))

    def test_the_second_account_is_offered_neither(self):
        markup = self.open_menu(user_id=SECOND_ACCOUNT, chat_id=SECOND_ACCOUNT).markups[0]
        self.assertNotIn('menu:sessions', targets(markup))
        self.assertIn('menu:model', targets(markup), "остальное должно остаться")

    def test_the_owner_in_a_group_is_offered_neither(self):
        markup = self.open_menu(chat_id=GROUP).markups[0]
        self.assertNotIn('menu:lid', targets(markup))


class TestTapsAreCheckedToo(MenuTestCase):
    """A keyboard the tapper never saw is one edit away: old message, other chat."""

    def test_a_session_tap_from_the_second_account_is_refused(self):
        with mock.patch.object(menu, 'list_claude_sessions') as listing:
            query = self.tap('menu:sessions', user_id=SECOND_ACCOUNT, chat_id=SECOND_ACCOUNT)
        listing.assert_not_called()
        self.assertIn("владельцу", query.answers[0])

    def test_a_lid_tap_from_a_group_is_refused(self):
        with mock.patch.object(menu.lid, 'current') as current:
            self.tap('menu:lid', chat_id=GROUP)
        current.assert_not_called()


class TestScreens(MenuTestCase):
    def test_reset_actually_forgets(self):
        state.get_history(self.context, OWNER).append({"role": "user", "content": "привет"})
        self.tap('menu:reset')
        self.assertEqual(state.get_history(self.context, OWNER), [])

    def test_every_screen_offers_a_way_back(self):
        for action in ('menu:reset', 'menu:cancel', 'menu:stats'):
            query = self.tap(action)
            self.assertIn('menu:main', targets(query.markups[-1]), action)

    def test_sessions_are_listed_unreachable_last(self):
        async def listing(args, ctx):
            return SESSIONS
        with mock.patch.object(menu, 'list_claude_sessions', listing):
            query = self.tap('menu:sessions')
        text = query.edited[-1]
        self.assertLess(text.index('chatty'), text.index('deaf'))
        self.assertIn('только чтение', text)

    def test_a_refusal_is_shown_rather_than_an_empty_list(self):
        async def listing(args, ctx):
            return {"error": "Claude Code доступен только владельцу"}
        with mock.patch.object(menu, 'list_claude_sessions', listing):
            query = self.tap('menu:sessions')
        self.assertIn('только владельцу', query.edited[-1])

    def test_no_sessions_says_so(self):
        async def listing(args, ctx):
            return {"sessions": []}
        with mock.patch.object(menu, 'list_claude_sessions', listing):
            query = self.tap('menu:sessions')
        self.assertIn('Ни одной', query.edited[-1])


if __name__ == '__main__':
    unittest.main()
