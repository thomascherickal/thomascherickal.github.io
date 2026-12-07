from mixins._common import *

class TestHTMLUISuiteMixin20:
    def test_18_ten_installments_structure_rendered_on_pricing_pages(self):
        """Verifies 10 equal 10% milestone installment copy renders across index, pricing, contact, and tier pages."""
        targets = [
            "index.html",
            "training-pricing.html",
            "contact.html",
            "pricing/pricing-tier-1-usa-uk-eu-100.html",
            "pricing/pricing-tier-2-brazil-malaysia-75.html",
            "pricing/pricing-tier-3-india-egypt-50.html",
            "pricing/pricing-tier-4-tech-startups-50.html",
            "pricing/pricing-tier-5-colleges-non-profits-25.html",
            "pricing/pricing-tier-6-crisis-affected-10.html",
        ]
        for rel in targets:
            txt = self.soups[rel].get_text(" ", strip=True)
            self.assertIn("10% in Ten Milestone", txt, f"{rel}: missing 10% in Ten Milestone heading")
            self.assertNotIn("20% in Five", txt, f"{rel}: stale 20% in Five copy")

