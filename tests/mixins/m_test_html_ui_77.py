from mixins._common import *

class TestHTMLUISuiteMixin77:
    def test_76_cta_banners_use_standardized_btn_classes(self):
        """Verifies links inside section.cta-banner use standardized .btn classes with zero inline font-size overrides."""
        failures = []
        for rel, soup in self.soups.items():
            for banner in soup.select("section.cta-banner"):
                btns = banner.select("a.btn")
                if not btns:
                    failures.append(f"{rel}: section.cta-banner missing a.btn actions")
                    continue
                for b in btns:
                    st = (b.get("style") or "").lower().replace(" ", "")
                    if "font-size:" in st:
                        failures.append(f"{rel}: CTA button has ad-hoc inline font-size override")
        self.assertEqual(failures, [], "CTA button uniformity failures:\n" + "\n".join(failures[:15]))

