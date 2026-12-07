from mixins._common import *

class TestHTMLUISuiteMixin31:
    def test_30_all_service_pages_include_pricing_and_linkedin_links(self):
        """Verifies all 16 service pages link to training-pricing.html and LinkedIn consultation."""
        service_pages = [p for p in self.pages if p.startswith("business-services/")]
        self.assertEqual(len(service_pages), 16, f"Expected 16 service pages, found {len(service_pages)}")
        failures = []
        for rel in service_pages:
            hrefs = " ".join(a.get("href", "") for a in self.soups[rel].find_all("a", href=True))
            if "training-pricing.html" not in hrefs:
                failures.append(f"{rel}: missing training-pricing.html link")
            if "linkedin.com/in/thomascherickal" not in hrefs:
                failures.append(f"{rel}: missing LinkedIn CTA link")
        self.assertEqual(failures, [], "Service page CTA failures:\n" + "\n".join(failures[:15]))

