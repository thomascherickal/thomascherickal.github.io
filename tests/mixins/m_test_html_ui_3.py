from mixins._common import *

class TestHTMLUISuiteMixin3:
    def test_01_all_html_pages_discovered(self):
        """Verifies the HTML UI suite covers all 60+ standalone website pages."""
        self.assertGreaterEqual(len(self.pages), 60, f"Expected >= 60 HTML pages, found {len(self.pages)}")

