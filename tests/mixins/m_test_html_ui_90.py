from mixins._common import *

class TestHTMLUISuiteMixin90:
    def test_90_claude_guides_never_include_article_footer(self):
        """Verifies no claude-training/claude-*.html page includes an article-footer block."""
        claude = [p for p in self.pages if p.startswith("claude-training/")]
        failures = [rel for rel in claude if "article-footer" in self.raw_html[rel]]
        self.assertEqual(failures, [], f"Forbidden article-footer in Claude pages: {failures}")

