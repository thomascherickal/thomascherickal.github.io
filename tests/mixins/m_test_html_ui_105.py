from mixins._common import *

class TestHTMLUISuiteMixin105:
    def test_105_sitemap_and_rss_and_robots_integrity(self):
        """SEO/GEO: verifies sitemap.xml covers all indexable pages, rss.xml exists, and robots.txt blocks dev dirs."""
        with open(os.path.join(REPO_DIR, "sitemap.xml"), encoding="utf-8") as f:
            sm = f.read()
        locs = re.findall(r"<loc>(.*?)</loc>", sm)
        sm_paths = set()
        for loc in locs:
            p = loc.replace("https://thedigitalfuturist.com/", "").strip("/")
            p = p if p else "index.html"
            self.assertTrue(os.path.exists(os.path.join(REPO_DIR, p)), f"Sitemap dead URL: {loc}")
            sm_paths.add(p)
        for rel in self.soups:
            if rel not in ("404.html", "mermaid.html"):
                self.assertIn(rel, sm_paths, f"Indexable page missing from sitemap.xml: {rel}")

        self.assertTrue(os.path.exists(os.path.join(REPO_DIR, "rss.xml")), "Missing rss.xml")
        with open(os.path.join(REPO_DIR, "robots.txt"), encoding="utf-8") as f:
            rb = f.read()
        for token in ("Disallow: /internal-use/", "Disallow: /tests/", "Disallow: /failed-tests/", "OAI-SearchBot", "ClaudeBot", "PerplexityBot"):
            self.assertIn(token, rb, f"robots.txt missing {token}")

