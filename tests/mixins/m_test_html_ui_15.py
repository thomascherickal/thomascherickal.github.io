from mixins._common import *

class TestHTMLUISuiteMixin15:
    def test_13_no_empty_or_javascript_void_hrefs(self):
        """Verifies no anchor tag uses javascript:void(0) or empty href=''."""
        failures = []
        for rel, soup in self.soups.items():
            for a in soup.find_all("a", href=True):
                href = a["href"].strip().lower()
                if href == "" or href.startswith("javascript:"):
                    failures.append(f"{rel}: invalid href '{a['href']}'")
        self.assertEqual(failures, [], "Invalid anchor hrefs:\n" + "\n".join(failures[:15]))

