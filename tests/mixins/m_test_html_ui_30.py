from mixins._common import *

class TestHTMLUISuiteMixin30:
    def test_29_service_directory_pages_list_all_services(self):
        """Verifies all-business-services.html links to all 16 AI services."""
        biz_links = [
            a["href"] for a in self.soups["all-business-services.html"].find_all("a", href=True)
            if "business-services/business-service-" in a["href"]
        ]
        self.assertGreaterEqual(len(set(biz_links)), 16, f"Expected 16 service links, found {len(set(biz_links))}")

