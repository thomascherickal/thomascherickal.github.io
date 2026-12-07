from mixins._common import *

class TestHTMLUISuiteMixin93:
    def test_93_claude_code_mode_covers_sandbox_hooks_and_activation(self):
        """Verifies claude-code-mode.html covers CLAUDE_CODE_EXPERIMENTAL_CODE_MODE, PreToolUse, tool_input.code, and PTC."""
        txt = self.soups["claude-training/claude-code-mode.html"].get_text(" ", strip=True)
        for token in ("CLAUDE_CODE_EXPERIMENTAL_CODE_MODE", "PreToolUse", "tool_input.code", "Ctrl+O", "Programmatic Tool Calling"):
            self.assertIn(token, txt, f"claude-code-mode.html missing '{token}'")

