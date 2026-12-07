from mixins._common import *

class TestHTMLUISuiteMixin83:
    def test_83_business_directory_renders_rich_service_cards(self):
        """Verifies all-business-services.html renders at least 16 distinct service cards/blocks."""
        soup = self.soups["all-business-services.html"]
        links = {a["href"] for a in soup.find_all("a", href=True) if "business-service-" in a["href"]}
        self.assertGreaterEqual(len(links), 16)
        self.assertGreaterEqual(len(soup.find_all("h2")) + len(soup.find_all("h3")), 16)

