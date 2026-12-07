from mixins._common import *

class TestHTMLUISuiteMixin59:
    def test_58_navbar_includes_claude_plugins_apps_and_code_mode(self):
        """Verifies the centralized navbar lists Claude Plugins, Claude Apps, and Claude Code Mode."""
        nav_html = str(self.soups["index.html"].find("nav"))
        for slug in (
            "claude-training/claude-plugins.html",
            "claude-training/claude-apps.html",
            "claude-training/claude-code-mode.html",
        ):
            self.assertIn(slug, nav_html, f"Navbar missing {slug}")
        for removed in ("claude-training/claude-skills.html", "claude-training/claude-connectors.html"):
            self.assertNotIn(removed, nav_html, f"Navbar still references deleted {removed}")

