from mixins._common import *

class TestHTMLUISuiteMixin11:
    def test_09_footer_social_links_grid_has_24_links_on_index(self):
        """Verifies index.html footer renders the full 24-link social & contact grid."""
        footer = self.soups["index.html"].find("footer")
        self.assertIsNotNone(footer)
        links = footer.select("a[href]")
        self.assertGreaterEqual(len(links), 24, f"Expected >= 24 footer links, found {len(links)}")
        footer_html = str(footer)
        for required in ("mailto:thomascherickal@gmail.com", "mastodon.social", "t.me/thomascherickal"):
            self.assertIn(required, footer_html, f"index.html footer missing {required}")

