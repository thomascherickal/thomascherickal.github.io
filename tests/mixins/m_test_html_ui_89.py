from mixins._common import *

class TestHTMLUISuiteMixin89:
    def test_89_all_36_training_guides_include_standard_cta_banner(self):
        """Verifies every Claude and Gemini guide includes a standard section.cta-banner with LinkedIn & Pricing links."""
        guides = [p for p in self.pages if p.startswith(("claude-training/", "gemini-training/"))]
        failures = []
        for rel in guides:
            banner = self.soups[rel].select_one("section.cta-banner")
            if not banner:
                failures.append(f"{rel}: missing section.cta-banner")
                continue
            bhtml = str(banner)
            if "training-pricing.html" not in bhtml or "linkedin.com/in/thomascherickal" not in bhtml:
                failures.append(f"{rel}: cta-banner missing training-pricing.html or LinkedIn link")
        self.assertEqual(failures, [], "Training guide CTA banner failures:\n" + "\n".join(failures[:15]))

