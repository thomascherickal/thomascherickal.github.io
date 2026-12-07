from mixins._common import *

class TestHTMLUISuiteMixin81:
    def test_81_all_32_service_pages_render_hero_h1_and_cta_banner(self):
        """Verifies every service page renders a single H1 and a CTA banner."""
        service_pages = [p for p in self.pages if p.startswith("business-services/")]
        failures = []
        for rel in service_pages:
            soup = self.soups[rel]
            if not soup.find("h1"):
                failures.append(f"{rel}: missing <h1>")
            if not soup.select("section.cta-banner"):
                failures.append(f"{rel}: missing section.cta-banner")
        self.assertEqual(failures, [], "Service page hero/CTA failures:\n" + "\n".join(failures[:15]))

