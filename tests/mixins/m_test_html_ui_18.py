from mixins._common import *

class TestHTMLUISuiteMixin18:
    def test_16_index_brand_tagline_and_business_website(self):
        """Verifies index.html displays canonical tagline 'The Future Is Now' and business website."""
        raw = self.raw_html["index.html"]
        self.assertIn("The Future Is Now", raw)
        self.assertIn("https://thedigitalfuturist.com", raw)
        self.assertNotIn("The Digital Futurist · Remote Worldwide", raw)

