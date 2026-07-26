import unittest

from assistant.formatting import format_for_telegram, split_html, strip_tags


class TestFormatForTelegram(unittest.TestCase):
    def test_markdown_bold_becomes_html(self):
        self.assertEqual(format_for_telegram("**12,3 ГБ**"), "<b>12,3 ГБ</b>")

    def test_headings_become_bold(self):
        self.assertEqual(format_for_telegram("## Заголовок"), "<b>Заголовок</b>")

    def test_fenced_code_is_escaped(self):
        out = format_for_telegram("```python\nif a < b:\n    pass\n```")
        self.assertIn('<pre><code class="language-python">', out)
        self.assertIn("if a &lt; b:", out)

    def test_inline_code_is_escaped(self):
        self.assertEqual(format_for_telegram("`a<b`"), "<code>a&lt;b</code>")

    def test_bare_angle_brackets_are_escaped(self):
        self.assertEqual(format_for_telegram("5 < 7 & 8 > 2"), "5 &lt; 7 &amp; 8 &gt; 2")

    def test_unsupported_tags_are_dropped(self):
        self.assertEqual(format_for_telegram("<div>hi</div>"), "hi")

    def test_script_content_is_neutralised(self):
        self.assertNotIn("<script>", format_for_telegram("<script>alert(1)</script>"))

    def test_unbalanced_tags_are_closed(self):
        self.assertEqual(format_for_telegram("<b>bold"), "<b>bold</b>")

    def test_stray_closing_tag_is_ignored(self):
        self.assertEqual(format_for_telegram("text</b>"), "text")

    def test_allowed_tags_survive(self):
        out = format_for_telegram('<b>a</b> <i>b</i> <tg-spoiler>c</tg-spoiler>')
        self.assertEqual(out, '<b>a</b> <i>b</i> <tg-spoiler>c</tg-spoiler>')

    def test_link_with_bad_scheme_is_dropped(self):
        out = format_for_telegram('<a href="javascript:alert(1)">x</a>')
        self.assertNotIn("javascript", out)
        self.assertEqual(out, "x")

    def test_https_link_survives(self):
        out = format_for_telegram('<a href="https://example.com">x</a>')
        self.assertEqual(out, '<a href="https://example.com">x</a>')

    def test_think_block_is_stripped(self):
        self.assertEqual(format_for_telegram("<think>reasoning</think>Ответ"), "Ответ")

    def test_br_becomes_newline(self):
        self.assertEqual(format_for_telegram("a<br>b"), "a\nb")

    def test_empty_input_is_empty_output(self):
        self.assertEqual(format_for_telegram(""), "")


class TestSplitHtml(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(split_html("hello"), ["hello"])

    def test_long_text_is_split_within_limit(self):
        chunks = split_html(" ".join(["word"] * 3000), limit=200)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 200)

    def test_open_tags_are_reopened_across_chunks(self):
        chunks = split_html("<b>" + ("x " * 400) + "</b>", limit=100)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 100)
            self.assertEqual(chunk.count("<b>"), chunk.count("</b>"))

    def test_unbreakable_token_is_hard_split(self):
        chunks = split_html("y" * 500, limit=100)
        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertEqual("".join(chunks), "y" * 500)

    def test_no_content_is_lost(self):
        text = " ".join(f"w{i}" for i in range(500))
        self.assertEqual("".join(split_html(text, limit=120)).split(), text.split())


class TestStripTags(unittest.TestCase):
    def test_tags_removed_and_entities_restored(self):
        self.assertEqual(strip_tags("<b>a &lt; b</b>"), "a < b")


if __name__ == '__main__':
    unittest.main()
