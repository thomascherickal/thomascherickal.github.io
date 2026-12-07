from mixins._common import *

class TestHTMLUISuiteMixin4:
    def test_02_document_shell_and_seo_meta_tags(self):
        """Verifies DOCTYPE, lang='en', viewport, title, meta description, and canonical URL on all pages."""
        failures = []
        for rel, raw in self.raw_html.items():
            soup = self.soups[rel]
            if not raw.lstrip().lower().startswith("<!doctype html>"):
                failures.append(f"{rel}: missing <!DOCTYPE html>")
            html_tag = soup.find("html")
            if not html_tag or not html_tag.get("lang"):
                failures.append(f"{rel}: missing <html lang=...>")
            if not soup.title or not soup.title.get_text(strip=True):
                failures.append(f"{rel}: missing or empty <title>")
            if not soup.find("meta", attrs={"name": "viewport"}):
                failures.append(f"{rel}: missing viewport meta tag")
            desc = soup.find("meta", attrs={"name": "description"})
            if not desc or not (desc.get("content") or "").strip():
                failures.append(f"{rel}: missing meta description")
            canon = soup.find("link", attrs={"rel": "canonical"})
            if not canon or not (canon.get("href") or "").startswith("https://"):
                failures.append(f"{rel}: missing https canonical link")
        self.assertEqual(failures, [], "Document shell/SEO issues:\n" + "\n".join(failures[:15]))

