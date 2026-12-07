from mixins._common import *

class TestHTMLUISuiteMixin43:
    def test_42_zero_broken_relative_html_links_across_all_pages(self):
        """Catches 404 internal .html links across all 85+ pages before deployment."""
        failures = []
        for rel, soup in self.soups.items():
            page_dir = os.path.dirname(os.path.join(REPO_DIR, rel))
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                if href.startswith(("http://", "https://", "mailto:", "tel:", "#", "data:")):
                    continue
                clean = href.split("?")[0].split("#")[0]
                if clean.endswith(".html"):
                    target = os.path.normpath(os.path.join(page_dir, clean))
                    if not os.path.exists(target):
                        failures.append(f"{rel}: broken internal HTML link '{href}'")
        self.assertEqual(failures, [], "Broken internal HTML links:\n" + "\n".join(failures[:15]))

