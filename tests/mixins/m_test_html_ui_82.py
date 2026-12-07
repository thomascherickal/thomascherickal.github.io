from mixins._common import *

class TestHTMLUISuiteMixin82:
    def test_82_all_32_service_pages_link_to_contact_page(self):
        """Verifies all 16 service pages include a link to contact.html."""
        service_pages = [p for p in self.pages if p.startswith("business-services/")]
        failures = [rel for rel in service_pages if "contact.html" not in self.raw_html[rel]]
        self.assertEqual(failures, [], "Service pages missing contact.html link:\n" + "\n".join(failures[:15]))

