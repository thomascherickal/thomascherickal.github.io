from mixins._common import *

class TestHTMLUISuiteMixin104:
    def test_104_complete_twitter_and_og_cards(self):
        """SEO/Social: verifies every indexable HTML page includes og:image and full Twitter Card meta tags."""
        missing = []
        for rel, soup in self.soups.items():
            if rel in ("404.html", "mermaid.html"):
                continue
            if not soup.find("meta", attrs={"property": "og:image"}):
                missing.append(f"{rel}: missing og:image")
            for name in ("twitter:card", "twitter:title", "twitter:description"):
                if not soup.find("meta", attrs={"name": name}):
                    missing.append(f"{rel}: missing {name}")
        self.assertEqual(missing, [], "Missing social meta tags:\n" + "\n".join(missing[:20]))

