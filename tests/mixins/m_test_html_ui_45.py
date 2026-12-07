from mixins._common import *

class TestHTMLUISuiteMixin45:
    def test_44_zero_deprecated_pricing_or_support_regressions_sitewide(self):
        """Catches stale pricing/support regressions across all 85+ HTML pages."""
        forbidden = [
            "Zero Charge Support Periods",
            "Support Phase (Day 15)",
            "Support Phase (Day 30)",
            "20% in Five Milestone",
            "strictly 1 person only",
        ]
        failures = []
        for rel, raw in self.raw_html.items():
            low = raw.lower()
            for phrase in forbidden:
                if phrase.lower() in low:
                    failures.append(f"{rel}: contains deprecated phrase '{phrase}'")
        self.assertEqual(failures, [], "Deprecated pricing/policy regressions:\n" + "\n".join(failures[:15]))

