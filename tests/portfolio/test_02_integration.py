#!/usr/bin/env python3
"""Type 2 - Integration Tests: Cross-page wiring, sitemap, and schema/ sync."""

import json
import unittest
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from helpers import REPO_DIR, PORTFOLIO_DIR, case_study_html, demo_html, parse_soup


class TestPortfolioIntegration(unittest.TestCase):
    def test_homepage_and_navbar_wire_into_portfolio_hub(self):
        """Verifies index.html and header.html link cleanly to /portfolio/ and /portfolio/#apps."""
        for fname in ("index.html", "header.html"):
            soup = parse_soup(REPO_DIR / fname)
            hrefs = {a.get("href", "") for a in soup.find_all("a", href=True)}
            self.assertTrue(bool({"https://thedigitalfuturist.com/portfolio/index.html", "portfolio/index.html"} & hrefs), f"{fname} missing portfolio hub link")
            self.assertIn("https://thedigitalfuturist.com/portfolio/index.html#apps", hrefs, f"{fname} missing portfolio #apps link")

    def test_portfolio_hub_links_back_to_home_pricing_and_intelligence_repo(self):
        """Verifies portfolio/index.html links to /, /development-pricing.html, and /portfolio/the-intelligence-repository.html."""
        soup = parse_soup(PORTFOLIO_DIR / "index.html")
        hrefs = {a.get("href", "") for a in soup.find_all("a", href=True)}
        self.assertIn("/", hrefs)
        self.assertIn("/development-pricing.html", hrefs)
        self.assertIn("/portfolio/the-intelligence-repository.html", hrefs)

    def test_sitemap_lists_portfolio_hub_and_all_case_studies(self):
        """Verifies sitemap.xml includes https://thedigitalfuturist.com/portfolio/ and all 7 case studies."""
        sm = (REPO_DIR / "sitemap.xml").read_text(encoding="utf-8")
        self.assertIn("<loc>https://thedigitalfuturist.com/portfolio/</loc>", sm)
        for p in case_study_html():
            self.assertIn(f"<loc>https://thedigitalfuturist.com/portfolio/{p.name}</loc>", sm)

    def test_all_18_portfolio_schemas_synced_in_schema_dir(self):
        """Verifies schema/ contains valid synced JSON-LD files for hub, 7 case studies, and 10 demos."""
        schema_dir = REPO_DIR / "schema"
        expected = ["portfolio-index-schema.json"] + [f"{p.stem}-schema.json" for p in case_study_html()]
        for d in demo_html():
            slug = "-".join(d.relative_to(PORTFOLIO_DIR / "demos").with_suffix("").parts)
            expected.append(f"portfolio-demo-{slug}-schema.json")
        for sf in expected:
            fp = schema_dir / sf
            self.assertTrue(fp.is_file(), f"Missing synced schema: schema/{sf}")
            data = json.loads(fp.read_text(encoding="utf-8"))
            self.assertIn("@graph", data)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
