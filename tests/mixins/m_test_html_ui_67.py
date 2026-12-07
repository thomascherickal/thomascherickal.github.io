from mixins._common import *

class TestHTMLUISuiteMixin67:
    def test_66_core_design_system_stylesheets_loaded_on_all_pages(self):
        """Verifies all 6 core design-system stylesheets load on every page."""
        required_css = ("fonts.css", "styles.css", "navbar.css", "footer.css", "buttons.css", "responsive.css")
        failures = []
        for rel, soup in self.soups.items():
            hrefs = " ".join(l.get("href", "") for l in soup.find_all("link", rel="stylesheet"))
            for css in required_css:
                if css not in hrefs:
                    failures.append(f"{rel}: missing core stylesheet {css}")
        self.assertEqual(failures, [], "Missing core stylesheets:\n" + "\n".join(failures[:15]))

