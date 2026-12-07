from mixins._common import *

class TestHTMLUISuiteMixin5:
    def test_03_charset_utf8_declared_on_all_pages(self):
        """Verifies every HTML page declares UTF-8 charset in <head>."""
        failures = []
        for rel, soup in self.soups.items():
            meta_charset = soup.find("meta", attrs={"charset": True})
            if not meta_charset or meta_charset.get("charset", "").lower() != "utf-8":
                failures.append(f"{rel}: missing <meta charset='utf-8'>")
        self.assertEqual(failures, [], "Charset failures:\n" + "\n".join(failures[:15]))

