from mixins._common import *

class TestHTMLUISuiteMixin21:
    def test_20_index_hero_and_work_with_me_grid_ui(self):
        """Verifies index.html hero CTAs and Work With Me cards render cleanly."""
        soup = self.soups["index.html"]
        hero_links = soup.find_all("a", href=re.compile(r"(pricing|contact)\.html"))
        self.assertGreaterEqual(len(hero_links), 2, "index.html missing primary pricing/contact CTA links")
        self.assertIn("Work With Me", soup.get_text(" ", strip=True))

