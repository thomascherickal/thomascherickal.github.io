from mixins._common import *

class TestHTMLUISuiteMixin78:
    def test_77_articles_and_writing_pages_exist_and_cross_link(self):
        """Verifies articles.html and writing.html remain separate pages and cross-link cleanly to each other."""
        self.assertIn("articles.html", self.soups)
        self.assertIn("writing.html", self.soups)
        self.assertIn("writing.html", self.raw_html["articles.html"])
        self.assertIn("articles.html", self.raw_html["writing.html"])

