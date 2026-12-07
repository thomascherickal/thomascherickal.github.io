from mixins._common import *

class TestHTMLUISuiteMixin102:
    def test_102_unique_titles_and_meta_descriptions(self):
        """SEO: verifies zero duplicate <title> tags and zero duplicate meta descriptions across indexable pages."""
        titles = {}
        descs = {}
        for rel, soup in self.soups.items():
            if rel in ("404.html", "mermaid.html"):
                continue
            t = soup.title.get_text(strip=True) if soup.title else ""
            titles.setdefault(t, []).append(rel)
            dm = soup.find("meta", attrs={"name": "description"})
            d = (dm.get("content") or "").strip() if dm else ""
            descs.setdefault(d, []).append(rel)
        dup_t = {k: v for k, v in titles.items() if len(v) > 1}
        dup_d = {k: v for k, v in descs.items() if len(v) > 1}
        self.assertEqual(dup_t, {}, f"Duplicate <title> tags found: {dup_t}")
        self.assertEqual(dup_d, {}, f"Duplicate meta descriptions found: {dup_d}")

