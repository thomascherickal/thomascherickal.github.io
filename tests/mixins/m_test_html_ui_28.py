from mixins._common import *

class TestHTMLUISuiteMixin28:
    def test_27_faqs_search_and_category_filter_ui(self):
        """Verifies faqs.html exposes search input and category filter buttons."""
        soup = self.soups["faqs.html"]
        search_inputs = soup.find_all("input", attrs={"type": re.compile(r"^(text|search)$", re.I)})
        self.assertGreaterEqual(len(search_inputs), 1, "faqs.html missing FAQ search input")
        filter_btns = soup.select("[data-filter], .faq-filter-btn, .filter-btn")
        self.assertGreaterEqual(len(filter_btns), 3, "faqs.html missing category filter buttons")

