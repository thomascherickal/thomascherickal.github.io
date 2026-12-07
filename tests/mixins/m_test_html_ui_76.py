from mixins._common import *

class TestHTMLUISuiteMixin76:
    def test_75_zero_forbidden_legacy_entity_mentions_sitewide(self):
        """Verifies deprecated legacy entity strings (Augmentron, study-abroad) never appear across all 85+ pages."""
        failures = []
        for rel, raw in self.raw_html.items():
            low = raw.lower()
            for tok in ("augmentron", "study-abroad", "study abroad"):
                if tok in low:
                    failures.append(f"{rel}: contains forbidden legacy string '{tok}'")
        self.assertEqual(failures, [], "Legacy entity violations:\n" + "\n".join(failures[:15]))

