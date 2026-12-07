from mixins._common import *

class TestHTMLUISuiteMixin70:
    def test_69_shared_components_js_loaded_across_site_pages(self):
        """Verifies shared components.js is loaded on core, pricing, service, and training pages."""
        loaded = sum(
            1 for soup in self.soups.values()
            if any("components.js" in (s.get("src") or "") for s in soup.find_all("script", src=True))
        )
        self.assertGreaterEqual(loaded, 60, f"Expected >= 60 pages loading components.js, found {loaded}")

