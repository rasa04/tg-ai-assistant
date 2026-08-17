"""The button menu: what each account is offered, and what a tap does."""
import unittest
from unittest import mock

from assistant import state
from assistant.config import settings
from assistant.handlers import menu
from assistant.providers.claude import EFFORTS
from fakes import FakeContext, FakeMessage, FakeQuery, FakeUpdate, run

OWNER = 7280158232
SECOND_ACCOUNT = 511703056
GROUP = -1001234567890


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
    def test_the_owner_gets_the_pult_button(self):
        markup = self.open_menu().markups[0]
        self.assertIn('menu:pult', targets(markup))

    def test_the_second_account_is_not_offered_it(self):
        markup = self.open_menu(user_id=SECOND_ACCOUNT, chat_id=SECOND_ACCOUNT).markups[0]
        self.assertNotIn('menu:pult', targets(markup))
        self.assertIn('menu:model', targets(markup), "остальное должно остаться")

    def test_the_owner_in_a_group_is_offered_neither(self):
        markup = self.open_menu(chat_id=GROUP).markups[0]
        self.assertNotIn('menu:pult', targets(markup))


class TestTapsAreCheckedToo(MenuTestCase):
    """A keyboard the tapper never saw is one edit away: old message, other chat."""

    def test_a_pult_tap_from_the_second_account_is_refused(self):
        query = self.tap('menu:pult', user_id=SECOND_ACCOUNT, chat_id=SECOND_ACCOUNT)
        self.assertIn("владельцу", query.answers[0])

    def test_a_pult_tap_from_a_group_is_refused(self):
        with mock.patch.object(menu.pult, 'snapshot') as snapshot:
            self.tap('menu:pult', chat_id=GROUP)
        snapshot.assert_not_called()


class TestScreens(MenuTestCase):
    def test_a_button_from_an_older_build_says_so(self):
        # Кнопка «Сессии Claude» висит в старых сообщениях; молчание в ответ
        # читается как поломка бота.
        query = self.tap('menu:sessions')
        self.assertIn('больше нет', query.edited[-1])
        self.assertIn('menu:main', targets(query.markups[-1]))

    def test_reset_actually_forgets(self):
        state.get_history(self.context, OWNER).append({"role": "user", "content": "привет"})
        self.tap('menu:reset')
        self.assertEqual(state.get_history(self.context, OWNER), [])

    def test_every_screen_offers_a_way_back(self):
        for action in ('menu:reset', 'menu:cancel', 'menu:stats'):
            query = self.tap(action)
            self.assertIn('menu:main', targets(query.markups[-1]), action)

    def test_the_effort_screen_offers_every_level(self):
        # EFFORTS живёт в providers/claude.py - там, где усилие и применяется.
        # Без этого теста опечатка в импорте всплывёт только на живом тапе.
        query = self.tap('menu:effort')
        self.assertEqual(
            targets(query.markups[-1]),
            [f'menu:effort:{level}' for level in EFFORTS] + ['menu:effort:', 'menu:main'],
        )

    def test_a_chosen_effort_is_remembered(self):
        self.tap('menu:effort:high')
        self.assertEqual(state.current_effort(self.context), 'high')


if __name__ == '__main__':
    unittest.main()
