from mixins._common import *

class TestHTMLUISuiteMixin74:
    def test_73_all_six_pricing_tier_pages_linked_from_pricing_hubs(self):
        """Verifies all 6 pricing/pricing-tier-*.html pages exist and are linked from training-pricing.html and parity-pricing.html."""
        tiers = [p for p in self.pages if p.startswith("pricing/pricing-tier-")]
        self.assertEqual(len(tiers), 6, f"Expected 6 tier pages, found {len(tiers)}")
        for hub in ("training-pricing.html", "parity-pricing.html"):
            raw = self.raw_html[hub]
            for tier in tiers:
                self.assertIn(tier, raw, f"{hub}: missing link to {tier}")

