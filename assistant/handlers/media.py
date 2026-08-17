"""Voice and photo, turned into a user turn.

Gemini reads audio and images natively, and its text travels through the
ordinary flow - so history, trimming, tools and a provider that cannot see all
keep working without knowing an attachment was ever involved. A photo also
carries its bytes along, for the providers that can look at them directly.
"""
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Bot API refuses to hand over anything larger anyway.
MAX_MEDIA_BYTES = 20 * 1024 * 1024
# Claude rejects a base64 image over 5MB; past this the description is all the
# model gets, which is what every provider did before pixels were passed along.
MAX_IMAGE_BYTES = 4 * 1024 * 1024

VOICE_PROMPT = "Расшифруй речь дословно. Верни только текст, без комментариев."
PHOTO_PROMPT = (
    "Опиши изображение так, чтобы по описанию можно было ответить на вопрос о нём: "
    "что на нём, весь читаемый текст дословно, значимые детали."
)


async def media_to_message(message, providers: dict) -> Optional[dict]:
    """Returns the user turn for a voice/photo message, None if there is nothing
    to read - having already told the user why.

    A photo travels twice: as Gemini's description in `content`, and as the
    bytes themselves under `_image`. Providers that can see get the real
    pixels; the rest fall back to the description and keep working.
    """
    voice = message.voice or message.audio
    photo = message.photo[-1] if message.photo else None
    if not voice and not photo:
        return None

    # By capability, not by name: any provider that grows describe_media works.
    reader = next(
        (p for p in providers.values() if hasattr(p, 'describe_media')), None
    )
    if reader is None:
        await message.reply_text(
            "Голос и фото читает только Gemini, а ключ GOOGLE_AI_API_KEY не настроен."
        )
        return None

    source = voice or photo
    if (source.file_size or 0) > MAX_MEDIA_BYTES:
        await message.reply_text("Вложение слишком большое.")
        return None

    file = await source.get_file()
    data = bytes(await file.download_as_bytearray())

    if voice:
        mime, prompt, label = voice.mime_type or 'audio/ogg', VOICE_PROMPT, 'голосовое'
    else:
        mime, prompt, label = 'image/jpeg', PHOTO_PROMPT, 'фото'

    try:
        described = await reader.describe_media(data, mime, prompt)
    except Exception as exc:
        logger.error('Media read failed: %s: %s', type(exc).__name__, exc)
        described = ""

    if not described:
        await message.reply_text("⚠️ Не удалось разобрать вложение.")
        return None

    logger.info('Read %s: %d bytes -> %d chars', label, len(data), len(described))
    if voice:
        # Расшифровку видно до ответа: если распозналось не то, это должно быть
        # понятно сразу, а не по странной реакции на несказанное.
        await message.reply_text(f"🎤 {described}")
    caption = (message.caption or '').strip()
    turn: dict = {
        "role": "user",
        "content": f"[{label}] {described}" + (f"\n{caption}" if caption else ""),
    }
    if photo and len(data) <= MAX_IMAGE_BYTES:
        turn["_image"] = {"data": data, "mime": mime, "caption": caption}
    return turn
