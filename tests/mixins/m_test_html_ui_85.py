from mixins._common import *

class TestHTMLUISuiteMixin85:
    def test_85_all_32_service_pages_embed_json_ld_schema(self):
        """Verifies every service page embeds at least one JSON-LD schema block."""
        service_pages = [p for p in self.pages if p.startswith("business-services/")]
        failures = [
            rel for rel in service_pages
            if not self.soups[rel].find("script", attrs={"type": "application/ld+json"})
        ]
        self.assertEqual(failures, [], "Service pages missing JSON-LD:\n" + "\n".join(failures[:15]))

