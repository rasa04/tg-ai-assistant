"""Application wiring and entry point."""
import logging

from telegram.ext import (
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from .config import settings
from .handlers import commands, confirm, errors, messages, models
from .logging_setup import setup_logging
from .providers import build_providers

logger = logging.getLogger(__name__)


async def post_init(app) -> None:
    providers = await build_providers()
    first = next(iter(providers))

    app.bot_data['providers'] = providers
    app.bot_data['current_provider'] = first
    app.bot_data['current_model'] = providers[first].default_model
    app.bot_data['model_options'] = await providers[first].list_models()

    await app.bot.set_my_commands(commands.BOT_COMMANDS)
    logger.info(
        'Providers ready: %s (active: %s/%s)',
        list(providers), first, app.bot_data['current_model'],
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
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    app.add_handler(CommandHandler('start', commands.start))
    app.add_handler(CommandHandler('help', commands.start))
    app.add_handler(CommandHandler('reset', commands.reset))
    app.add_handler(CommandHandler('stats', commands.stats))
    app.add_handler(CommandHandler('reload', commands.reload))
    app.add_handler(CommandHandler('model', models.show_model_menu))

    app.add_handler(CallbackQueryHandler(
        confirm.confirm_callback, pattern=confirm.CALLBACK_PATTERN
    ))
    app.add_handler(CallbackQueryHandler(
        models.model_callback, pattern=models.CALLBACK_PATTERN
    ))

    # UpdateType.MESSAGE excludes edits and channel posts, which have no
    # effective_user and would crash the handler.
    app.add_handler(MessageHandler(
        filters.TEXT & ~filters.COMMAND & filters.UpdateType.MESSAGE,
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


if __name__ == '__main__':
    main()
