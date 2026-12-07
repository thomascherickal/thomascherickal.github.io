from mixins._common import *

class TestHTMLUISuiteMixin60:
    def test_59_navbar_lists_claude_before_gemini_consistently(self):
        """Verifies the centralized navbar orders Claude before Gemini in top-level navigation."""
        nav = self.soups["index.html"].find("nav")
        toggles = [t.get_text(" ", strip=True) for t in nav.select("a.nav-dropdown-toggle")]
        claude_idx = next((i for i, t in enumerate(toggles) if t.startswith("Claude")), -1)
        gemini_idx = next((i for i, t in enumerate(toggles) if t.startswith("Gemini")), -1)
        self.assertGreaterEqual(claude_idx, 0, "Navbar missing Claude dropdown")
        self.assertGreaterEqual(gemini_idx, 0, "Navbar missing Gemini dropdown")
        self.assertLess(claude_idx, gemini_idx, "Navbar must place Claude before Gemini")

