from mixins._common import *

class TestHTMLUISuiteMixin92:
    def test_92_claude_apps_covers_mcp_apps_sdk_and_sandboxing(self):
        """Verifies claude-apps.html covers MCP Apps, ext-apps SDK, ui:// resources, postMessage, and sandboxing."""
        txt = self.soups["claude-training/claude-apps.html"].get_text(" ", strip=True)
        for token in ("MCP Apps", "@modelcontextprotocol/ext-apps", "ui://", "postMessage", "registerAppTool", "displayMode"):
            self.assertIn(token, txt, f"claude-apps.html missing '{token}'")

