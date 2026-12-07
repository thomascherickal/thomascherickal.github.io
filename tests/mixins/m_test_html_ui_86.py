from mixins._common import *

class TestHTMLUISuiteMixin86:
    def test_86_exactly_18_claude_and_18_gemini_training_guides(self):
        """Verifies exact counts of 18 Claude training guides and 18 Gemini training guides."""
        claude = [f for f in os.listdir(os.path.join(REPO_DIR, "claude-training")) if f.endswith(".html")]
        gemini = [f for f in os.listdir(os.path.join(REPO_DIR, "gemini-training")) if f.endswith(".html")]
        self.assertEqual(len(claude), 18, f"Expected 18 Claude guides, found {len(claude)}")
        self.assertEqual(len(gemini), 18, f"Expected 18 Gemini guides, found {len(gemini)}")

