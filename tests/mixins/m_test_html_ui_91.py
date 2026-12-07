from mixins._common import *

class TestHTMLUISuiteMixin91:
    def test_91_claude_plugins_covers_unified_skills_and_connectors(self):
        """Verifies claude-plugins.html documents how Claude unified Skills and Connectors into Plugins."""
        txt = self.soups["claude-training/claude-plugins.html"].get_text(" ", strip=True)
        for token in ("Skills", "Connectors", "Plugins Hub", "SKILL.md", "MCP"):
            self.assertIn(token, txt, f"claude-plugins.html missing '{token}'")

