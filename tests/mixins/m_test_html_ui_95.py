from mixins._common import *

class TestHTMLUISuiteMixin95:
    def test_95_canonical_author_description_present_in_json_ld(self):
        """Verifies JSON-LD across home and flagship Claude guides uses the canonical site/author description."""
        canonical_desc = "Thomas Cherickal - Generative AI Consultant and The Digital Futurist."
        for rel in (
            "index.html",
            "claude-training/claude-plugins.html",
            "claude-training/claude-apps.html",
            "claude-training/claude-code-mode.html",
        ):
            scripts = self.soups[rel].find_all("script", attrs={"type": "application/ld+json"})
            blob = " ".join((s.string or s.get_text() or "") for s in scripts)
            self.assertIn(canonical_desc, blob, f"{rel}: JSON-LD missing canonical author/site description")
        pricing_blob = " ".join(
            (s.string or s.get_text() or "")
            for s in self.soups["training-pricing.html"].find_all("script", attrs={"type": "application/ld+json"})
        )
        self.assertIn("OfferCatalog", pricing_blob, "training-pricing.html: JSON-LD missing OfferCatalog")
        self.assertIn("https://thedigitalfuturist.com/#website", pricing_blob)

