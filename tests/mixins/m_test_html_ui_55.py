from mixins._common import *

class TestHTMLUISuiteMixin55:
    def test_54_meaningful_titles_and_zero_malformed_meta_tags(self):
        """Verifies every page title is at least 15 chars and zero malformed meta-og/meta-twitter tags exist."""
        failures = []
        for rel, raw in self.raw_html.items():
            title_txt = self.soups[rel].title.get_text(strip=True) if self.soups[rel].title else ""
            if len(title_txt) < 15:
                failures.append(f"{rel}: overly short <title> '{title_txt}'")
            for bad in ("meta-og:", "meta-twitter:", "meta-consultant"):
                if bad in raw:
                    failures.append(f"{rel}: malformed meta tag '{bad}'")
        self.assertEqual(failures, [], "Title/meta hygiene failures:\n" + "\n".join(failures[:15]))

