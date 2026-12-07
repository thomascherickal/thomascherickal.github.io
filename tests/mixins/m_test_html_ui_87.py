from mixins._common import *

class TestHTMLUISuiteMixin87:
    def test_87_all_36_training_guides_have_toc_and_references(self):
        """Verifies all 36 Claude and Gemini guides render #table-of-contents and #references anchors."""
        guides = [p for p in self.pages if p.startswith(("claude-training/", "gemini-training/"))]
        failures = []
        for rel in guides:
            soup = self.soups[rel]
            if not soup.find(id="table-of-contents"):
                failures.append(f"{rel}: missing #table-of-contents")
            if not soup.find(id="references"):
                failures.append(f"{rel}: missing #references")
        self.assertEqual(failures, [], "Training guide ToC/References failures:\n" + "\n".join(failures[:15]))

