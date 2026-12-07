from mixins._common import *

class TestHTMLUISuiteMixin54:
    def test_53_html_lang_en_and_responsive_viewport_all_pages(self):
        """Verifies every page sets lang='en' and includes width=device-width in its viewport meta tag."""
        failures = []
        for rel, soup in self.soups.items():
            html_tag = soup.find("html")
            if not html_tag or (html_tag.get("lang") or "").lower() != "en":
                failures.append(f"{rel}: expected lang='en'")
            vp = soup.find("meta", attrs={"name": "viewport"})
            content = (vp.get("content") or "").lower() if vp else ""
            if "width=device-width" not in content:
                failures.append(f"{rel}: viewport missing width=device-width")
        self.assertEqual(failures, [], "Language/viewport failures:\n" + "\n".join(failures[:15]))

