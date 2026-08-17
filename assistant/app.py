"""Application wiring and entry point."""
import logging

from telegram.ext import (
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    PersistenceInput,
    PicklePersistence,
    filters,
)

from .config import PROJECT_ROOT, settings
from .handlers import commands, confirm, errors, lid, menu, messages, models, pult
from .logging_setup import setup_logging
from .providers import build_providers

logger = logging.getLogger(__name__)


async def post_init(app) -> None:
    providers = await build_providers()
    # The first one that came up, in PROVIDERS order - see providers/__init__.
    first = next(iter(providers))

    app.bot_data['providers'] = providers
    app.bot_data['default_provider'] = first
    app.bot_data['default_model'] = providers[first].default_model

    await app.bot.set_my_commands(commands.BOT_COMMANDS)
    logger.info(
        'Providers ready: %s (default: %s/%s)',
        list(providers), first, app.bot_data['default_model'],
    )


async def post_shutdown(app) -> None:
    for provider in app.bot_data.get('providers', {}).values():
        try:
            await provider.close()
        except Exception as exc:
            logger.warning('Error closing %s: %s', provider.name, exc)


def build_application():
    app = (
        ApplicationBuilder()
        .token(settings.telegram_token)
        # Without this PTB handles one update at a time, so a 90s model call or
        # a 120s shell command freezes the bot for everyone - /reset and the
        # cancel button included.
        # One dialogue's turns are serialised anyway - see state.turn_lock.
        .concurrent_updates(True)
        # Conversations survive a restart. bot_data is excluded on purpose: it
        # holds live provider clients, and a socket cannot be pickled.
        .persistence(PicklePersistence(
            filepath=PROJECT_ROOT / 'state.pkl',
            store_data=PersistenceInput(bot_data=False, callback_data=False),
        ))
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    # Own group, so it only logs and lets the real handler run as usual.
    app.add_handler(MessageHandler(filters.COMMAND, commands.log_command), group=-1)

    app.add_handler(CommandHandler('start', commands.start))
    app.add_handler(CommandHandler('help', commands.start))
    app.add_handler(CommandHandler('reset', commands.reset))
    app.add_handler(CommandHandler('cancel', commands.cancel))
    app.add_handler(CommandHandler('stats', commands.stats))
    app.add_handler(CommandHandler('reload', commands.reload))
    app.add_handler(CommandHandler('menu', menu.show_menu))
    app.add_handler(CommandHandler('model', models.show_model_menu))
    app.add_handler(CommandHandler('lid', lid.show_lid_menu))
    app.add_handler(CommandHandler('pult', pult.show_pult))

    app.add_handler(CallbackQueryHandler(
        confirm.confirm_callback, pattern=confirm.CALLBACK_PATTERN
    ))
    app.add_handler(CallbackQueryHandler(
        models.model_callback, pattern=models.CALLBACK_PATTERN
    ))
    app.add_handler(CallbackQueryHandler(
        lid.lid_callback, pattern=lid.CALLBACK_PATTERN
    ))
    app.add_handler(CallbackQueryHandler(
        menu.menu_callback, pattern=menu.CALLBACK_PATTERN
    ))
    app.add_handler(CallbackQueryHandler(
        pult.pult_callback, pattern=pult.CALLBACK_PATTERN
    ))

    # UpdateType.MESSAGE excludes edits and channel posts, which have no
    # effective_user and would crash the handler. Voice and photo are read by
    # Gemini and continue as text - see handlers/media.py.
    app.add_handler(MessageHandler(
        (filters.TEXT | filters.VOICE | filters.AUDIO | filters.PHOTO)
        & ~filters.COMMAND & filters.UpdateType.MESSAGE,
        messages.handle_message,
    ))

    app.add_error_handler(errors.error_handler)
    return app


def main() -> None:
    setup_logging()
    settings.validate()

    app = build_application()
    logger.info('Starting bot (authorized users: %s)', sorted(settings.authorized_users))
    app.run_polling(drop_pending_updates=True)
