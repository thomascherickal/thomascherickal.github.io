from mixins._common import *

class TestHTMLUISuiteMixin42:
    def test_41_404_error_page_provides_recovery_navigation(self):
        """Verifies 404.html exists, parses cleanly, and provides a recovery link back to home."""
        err_path = os.path.join(REPO_DIR, "404.html")
        self.assertTrue(os.path.exists(err_path), "Missing 404.html error recovery page")
        with open(err_path, encoding="utf-8") as f:
            raw = f.read()
        soup = BeautifulSoup(raw, HTML_PARSER)
        self.assertIsNotNone(soup.title, "404.html missing <title>")
        hrefs = [a.get("href", "") for a in soup.find_all("a", href=True)]
        self.assertTrue(
            any(h in ("/", "index.html", "/index.html", "./index.html") or h.endswith("thedigitalfuturist.com") for h in hrefs),
            "404.html missing recovery link back to home page",
        )

