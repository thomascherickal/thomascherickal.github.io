from mixins._common import *

class TestHTMLUISuiteMixin72:
    def test_71_service_pages_load_shared_cta_and_button_css(self):
        """Verifies all 32 business and personal service pages load cta.css and buttons.css."""
        service_pages = [p for p in self.pages if p.startswith(("business-services/", "personal-services/"))]
        failures = []
        for rel in service_pages:
            hrefs = " ".join(l.get("href", "") for l in self.soups[rel].find_all("link", rel="stylesheet"))
            for css in ("cta.css", "buttons.css"):
                if css not in hrefs:
                    failures.append(f"{rel}: missing {css}")
        self.assertEqual(failures, [], "Service page CSS failures:\n" + "\n".join(failures[:15]))

