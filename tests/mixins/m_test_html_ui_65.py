from mixins._common import *

class TestHTMLUISuiteMixin65:
    def test_64_all_iframes_if_present_have_accessible_titles(self):
        """Verifies any embedded <iframe> element includes a non-empty title attribute for screen readers."""
        failures = []
        for rel, soup in self.soups.items():
            for iframe in soup.find_all("iframe"):
                if not (iframe.get("title") or "").strip():
                    failures.append(f"{rel}: <iframe> missing accessible title attribute")
        self.assertEqual(failures, [], "Iframe accessibility failures:\n" + "\n".join(failures))

