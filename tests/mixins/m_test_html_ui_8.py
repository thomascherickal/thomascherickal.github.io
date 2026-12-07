from mixins._common import *

class TestHTMLUISuiteMixin8:
    def test_06_centralized_single_navbar_architecture(self):
        """Verifies every page uses strictly the single centralized navbar (no rogue secondary <nav> elements)."""
        failures = []
        for rel, soup in self.soups.items():
            navs = soup.find_all("nav")
            if len(navs) != 1:
                failures.append(f"{rel}: expected exactly 1 <nav>, found {len(navs)}")
        self.assertEqual(failures, [], "Navbar count violations:\n" + "\n".join(failures[:15]))

