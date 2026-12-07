from mixins._common import *

class TestHTMLUISuiteMixin79:
    def test_78_expertise_page_renders_core_sections_and_cta(self):
        """Verifies expertise.html renders multiple structured sections and primary contact/LinkedIn CTA buttons."""
        soup = self.soups["expertise.html"]
        self.assertGreaterEqual(len(soup.find_all("h2")), 3, "expertise.html should have >= 3 <h2> sections")
        self.assertIsNotNone(soup.select_one("a.btn-linkedin"), "expertise.html missing LinkedIn CTA button")
        self.assertIsNotNone(soup.select_one("a.btn[href='contact.html']"), "expertise.html missing contact CTA button")

