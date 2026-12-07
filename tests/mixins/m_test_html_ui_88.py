from mixins._common import *

class TestHTMLUISuiteMixin88:
    def test_88_all_36_training_guides_use_unnumbered_content_headings(self):
        """Verifies all 36 training guides obey the unnumbered h2/h3 heading rule (numbering belongs only in ToC)."""
        guides = [p for p in self.pages if p.startswith(("claude-training/", "gemini-training/"))]
        failures = []
        for rel in guides:
            for h in self.soups[rel].find_all(["h2", "h3"]):
                txt = h.get_text(strip=True)
                if re.match(r"^\d+[\.\)]\s+", txt):
                    failures.append(f"{rel}: numbered content heading '{txt[:40]}'")
        self.assertEqual(failures, [], "Numbered heading violations:\n" + "\n".join(failures[:15]))

