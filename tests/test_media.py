import asyncio
import unittest

from assistant.handlers.media import MAX_MEDIA_BYTES, media_to_text


class FakeFile:
    def __init__(self, data: bytes):
        self.data = data

    async def download_as_bytearray(self):
        return bytearray(self.data)


class FakeSource:
    def __init__(self, data: bytes = b'audio', file_size: int | None = None,
                 mime_type: str | None = None):
        self.data = data
        self.file_size = file_size if file_size is not None else len(data)
        self.mime_type = mime_type

    async def get_file(self):
        return FakeFile(self.data)


class FakeMessage:
    def __init__(self, voice=None, photo=None, caption=None, audio=None):
        self.voice, self.photo, self.caption, self.audio = voice, photo or [], caption, audio
        self.replies: list[str] = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)


class FakeGoogle:
    def __init__(self, described: str = "привет мир", fail: bool = False):
        self.described, self.fail = described, fail
        self.seen: list[tuple] = []

    async def describe_media(self, data, mime_type, prompt):
        if self.fail:
            raise RuntimeError("quota")
        self.seen.append((data, mime_type, prompt))
        return self.described


def run(message, providers):
    return asyncio.run(media_to_text(message, providers))


class TestMediaToText(unittest.TestCase):
    def test_plain_text_message_is_not_touched(self):
        message = FakeMessage()
        self.assertIsNone(run(message, {'google': FakeGoogle()}))
        self.assertEqual(message.replies, [])

    def test_voice_becomes_a_labelled_transcript(self):
        google = FakeGoogle("вот расшифровка")
        message = FakeMessage(voice=FakeSource(b'ogg-bytes', mime_type='audio/ogg'))
        self.assertEqual(run(message, {'google': google}), "[голосовое] вот расшифровка")
        self.assertEqual(google.seen[0][:2], (b'ogg-bytes', 'audio/ogg'))

    def test_photo_caption_is_kept_as_the_question(self):
        message = FakeMessage(photo=[FakeSource(b'small'), FakeSource(b'largest')],
                              caption="что тут не так?")
        result = run(message, {'google': FakeGoogle("скриншот терминала")})
        self.assertEqual(result, "[фото] скриншот терминала\nчто тут не так?")

    def test_largest_photo_size_is_the_one_downloaded(self):
        google = FakeGoogle()
        message = FakeMessage(photo=[FakeSource(b'thumb'), FakeSource(b'full')])
        run(message, {'google': google})
        self.assertEqual(google.seen[0][0], b'full')

    def test_without_google_the_user_is_told_why(self):
        message = FakeMessage(voice=FakeSource())
        self.assertIsNone(run(message, {'cerebras': object()}))
        self.assertIn("GOOGLE_AI_API_KEY", message.replies[0])

    def test_oversized_attachment_is_refused_before_download(self):
        message = FakeMessage(voice=FakeSource(file_size=MAX_MEDIA_BYTES + 1))
        self.assertIsNone(run(message, {'google': FakeGoogle()}))
        self.assertIn("слишком большое", message.replies[0])

    def test_provider_failure_does_not_propagate(self):
        message = FakeMessage(voice=FakeSource())
        self.assertIsNone(run(message, {'google': FakeGoogle(fail=True)}))
        self.assertIn("Не удалось", message.replies[0])


if __name__ == '__main__':
    unittest.main()
