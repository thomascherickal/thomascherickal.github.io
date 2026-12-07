from mixins._common import *

class TestHTMLUISuiteMixin62:
    def test_61_zero_typo_whatsapp_number_across_all_pages(self):
        """Verifies the mistyped legacy WhatsApp number (9198844452724) never appears anywhere on the site."""
        failures = [rel for rel, raw in self.raw_html.items() if "9198844452724" in raw]
        self.assertEqual(failures, [], f"Typo WhatsApp number found on: {failures}")

