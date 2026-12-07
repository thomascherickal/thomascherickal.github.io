from mixins._common import *

class TestHTMLUISuiteMixin17:
    def test_15_cta_banners_include_free_linkedin_consultation(self):
        """Verifies every section.cta-banner includes the Free LinkedIn Consultation CTA."""
        failures = []
        for rel, soup in self.soups.items():
            for banner in soup.select("section.cta-banner"):
                linkedin_links = [
                    a for a in banner.find_all("a", href=True)
                    if "linkedin.com/in/thomascherickal" in a["href"]
                ]
                if not linkedin_links:
                    failures.append(f"{rel}: section.cta-banner missing Free LinkedIn Consultation link")
        self.assertEqual(failures, [], "CTA banner failures:\n" + "\n".join(failures[:15]))

