from mixins._common import *

class TestHTMLUISuiteMixin46:
    def test_45_zero_localhost_or_example_urls_in_json_ld(self):
        """Catches accidental localhost, 127.0.0.1, or example.com URLs leaked into JSON-LD schemas."""
        failures = []
        for rel, soup in self.soups.items():
            for sc in soup.find_all("script", attrs={"type": "application/ld+json"}):
                raw_json = (sc.string or sc.get_text() or "").lower()
                for bad in ("localhost:", "127.0.0.1", "example.com"):
                    if bad in raw_json:
                        failures.append(f"{rel}: JSON-LD contains non-production host '{bad}'")
        self.assertEqual(failures, [], "Non-production JSON-LD URLs:\n" + "\n".join(failures[:15]))

