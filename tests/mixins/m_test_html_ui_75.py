from mixins._common import *

class TestHTMLUISuiteMixin75:
    def test_74_zero_upfront_guarantee_copy_rendered_on_pricing_and_guarantees(self):
        """Verifies $0 upfront and Walkaway Guarantee copy render clearly on training-pricing.html and guarantees.html."""
        for rel in ("training-pricing.html", "guarantees.html"):
            txt = self.soups[rel].get_text(" ", strip=True).lower()
            self.assertIn("$0", txt, f"{rel}: missing $0 upfront copy")
            self.assertIn("walk", txt, f"{rel}: missing walkaway guarantee copy")

