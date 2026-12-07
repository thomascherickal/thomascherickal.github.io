from mixins._common import *

class TestHTMLUISuiteMixin97:
    def test_97_error_scenario_emoji_and_superscript_citation_detected(self):
        """Negative fault-injection: verifies Unicode emojis and superscript [1] citations are reliably caught."""
        bad_html = '<html><body><p>Launch \U0001F680 now<sup><a href="#ref-1">[1]</a></sup></p></body></html>'
        self.assertIsNotNone(EMOJI_RE.search(bad_html))
        sup_re = re.compile(r"<sup>\s*(?:<a[^>]*>)?\s*\[\d+\]\s*(?:</a>)?\s*</sup>", re.I)
        self.assertIsNotNone(sup_re.search(bad_html))

