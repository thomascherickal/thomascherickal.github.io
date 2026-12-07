from mixins._common import *

class TestHTMLUISuiteMixin34:
    def test_33_local_stylesheets_and_scripts_exist_on_disk(self):
        """Verifies every local <link rel='stylesheet'> and <script src=...> resolves to an existing file."""
        failures = []
        for rel, soup in self.soups.items():
            page_dir = os.path.dirname(os.path.join(REPO_DIR, rel))
            for link in soup.find_all("link", rel="stylesheet", href=True):
                href = link["href"].strip()
                if not href.startswith(("http://", "https://", "//")):
                    clean = href.split("?")[0].split("#")[0]
                    if not os.path.exists(os.path.normpath(os.path.join(page_dir, clean))):
                        failures.append(f"{rel}: missing local CSS '{href}'")
            for sc in soup.find_all("script", src=True):
                src = sc["src"].strip()
                if not src.startswith(("http://", "https://", "//")):
                    clean = src.split("?")[0].split("#")[0]
                    if not os.path.exists(os.path.normpath(os.path.join(page_dir, clean))):
                        failures.append(f"{rel}: missing local JS '{src}'")
        self.assertEqual(failures, [], "Missing local CSS/JS assets:\n" + "\n".join(failures[:15]))

