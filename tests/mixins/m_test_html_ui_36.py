from mixins._common import *

class TestHTMLUISuiteMixin36:
    def test_35_zero_emojis_across_all_html_pages(self):
        """Verifies zero Unicode emojis appear across all 85+ HTML pages."""
        failures = []
        for rel, raw in self.raw_html.items():
            m = EMOJI_RE.search(raw)
            if m:
                failures.append(f"{rel}: contains forbidden emoji '{m.group(0)}'")
        self.assertEqual(failures, [], "Emoji violations:\n" + "\n".join(failures[:15]))

