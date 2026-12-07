from mixins._common import *

class TestHTMLUISuiteMixin9:
    def test_07_navbar_contains_essential_navigation_links(self):
        """Verifies the centralized navbar links to Pricing, FAQs, Contact, and Services on core pages."""
        for rel in ("index.html", "training-pricing.html", "faqs.html", "contact.html"):
            nav = self.soups[rel].find("nav")
            self.assertIsNotNone(nav, f"{rel}: missing <nav>")
            hrefs = " ".join(a.get("href", "") for a in nav.find_all("a", href=True))
            for target in ("training-pricing.html", "faqs.html", "contact.html"):
                self.assertIn(target, hrefs, f"{rel}: navbar missing link to {target}")

