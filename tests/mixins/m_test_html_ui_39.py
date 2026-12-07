from mixins._common import *

class TestHTMLUISuiteMixin39:
    def test_38_zero_mixed_content_http_subresources(self):
        """Catches insecure http:// subresources (img/script/link/iframe) that trigger HTTPS mixed-content blocks."""
        failures = []
        for rel, soup in self.soups.items():
            for tag, attr in (("img", "src"), ("script", "src"), ("link", "href"), ("iframe", "src")):
                for el in soup.find_all(tag):
                    val = (el.get(attr) or "").strip().lower()
                    if val.startswith("http://"):
                        failures.append(f"{rel}: insecure mixed-content <{tag} {attr}='{val[:60]}'>")
        self.assertEqual(failures, [], "HTTPS mixed-content errors:\n" + "\n".join(failures[:15]))

