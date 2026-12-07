from mixins._common import *

class TestHTMLUISuiteMixin32:
    def test_31_all_training_guides_have_structured_headings(self):
        """Verifies all 36 Gemini and Claude training guides render multiple <h2> sections."""
        guides = [p for p in self.pages if p.startswith(("gemini-training/", "claude-training/"))]
        self.assertGreaterEqual(len(guides), 34, f"Expected >= 34 training guides, found {len(guides)}")
        failures = []
        for rel in guides:
            h2s = self.soups[rel].find_all("h2")
            if len(h2s) < 2:
                failures.append(f"{rel}: expected >= 2 <h2> headings, found {len(h2s)}")
        self.assertEqual(failures, [], "Training guide structure failures:\n" + "\n".join(failures[:15]))

