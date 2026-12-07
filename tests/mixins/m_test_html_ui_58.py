from mixins._common import *

class TestHTMLUISuiteMixin58:
    def test_57_all_navbar_dropdown_links_resolve_to_existing_files(self):
        """Verifies every relative link inside the centralized navbar dropdowns resolves to an existing file."""
        nav = self.soups["index.html"].find("nav")
        self.assertIsNotNone(nav)
        failures = []
        for a in nav.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            clean = href.split("?")[0].split("#")[0]
            target = os.path.join(REPO_DIR, clean.lstrip("/"))
            if not (os.path.isfile(target) or os.path.isfile(os.path.join(target, "index.html"))):
                failures.append(f"Navbar broken target: {href}")
        self.assertEqual(failures, [], "Broken navbar dropdown links:\n" + "\n".join(failures))

