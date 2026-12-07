from mixins._common import *

class TestHTMLUISuiteMixin24:
    def test_23_tier_pages_calculator_dom_contract(self):
        """Verifies all 6 pricing-tier-*.html pages mount their tier calculator DOM controls and script."""
        tier_pages = [
            ("pricing/pricing-tier-1-usa-uk-eu-100.html", "pricing-calculator-tier-1.js"),
            ("pricing/pricing-tier-2-brazil-malaysia-75.html", "pricing-calculator-tier-2.js"),
            ("pricing/pricing-tier-3-india-egypt-50.html", "pricing-calculator-tier-3.js"),
            ("pricing/pricing-tier-4-tech-startups-50.html", "pricing-calculator-tier-4.js"),
            ("pricing/pricing-tier-5-colleges-non-profits-25.html", "pricing-calculator-tier-5.js"),
            ("pricing/pricing-tier-6-crisis-affected-10.html", "pricing-calculator-tier-6.js"),
        ]
        for rel, script_name in tier_pages:
            soup = self.soups[rel]
            self.assertIsNotNone(soup.find(id="calc-display-price"), f"{rel}: missing #calc-display-price")
            self.assertIsNotNone(soup.find(id="calc-participants"), f"{rel}: missing #calc-participants")
            scripts = [s.get("src", "") for s in soup.find_all("script", src=True)]
            self.assertTrue(
                any(script_name in s for s in scripts),
                f"{rel}: missing script tag for {script_name}",
            )

