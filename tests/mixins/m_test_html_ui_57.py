from mixins._common import *

class TestHTMLUISuiteMixin57:
    def test_56_navbar_has_aria_label_and_brand_logo_all_pages(self):
        """Verifies every page navbar sets aria-label and displays The Digital Futurist brand logo."""
        failures = []
        for rel, soup in self.soups.items():
            nav = soup.find("nav")
            if not nav or not (nav.get("aria-label") or "").strip():
                failures.append(f"{rel}: <nav> missing aria-label")
                continue
            logo = nav.find("img", class_="nav-brand-logo")
            if not logo or not logo.get("alt"):
                failures.append(f"{rel}: navbar missing brand logo with alt text")
        self.assertEqual(failures, [], "Navbar branding/ARIA failures:\n" + "\n".join(failures[:15]))

