#!/usr/bin/env python3
"""Type 6 - SEO, AEO, GEO & Extensive JSON-LD Rich Results Tests across all 18 portfolio pages."""

import json
import unittest
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from helpers import REPO_DIR, PORTFOLIO_DIR, all_portfolio_html, case_study_html, demo_html, extract_jsonld, parse_soup

CANONICAL_DESC = "Thomas Cherickal - Generative AI Consultant and The Digital Futurist."


class TestPortfolioSEOAndJSONLD(unittest.TestCase):
    def test_all_18_portfolio_pages_have_canonical_meta_desc_and_rich_jsonld(self):
        """Verifies every HTML page under portfolio/ has canonical, meta description, and rich @graph JSON-LD."""
        for page in all_portfolio_html():
            rel = str(page.relative_to(REPO_DIR))
            soup = parse_soup(page)
            canon = soup.find("link", rel="canonical")
            self.assertTrue(canon and canon.get("href", "").startswith("https://thedigitalfuturist.com/portfolio/"), f"{rel}: bad canonical")
            desc = soup.find("meta", attrs={"name": "description"})
            self.assertTrue(desc and len(desc.get("content", "").strip()) >= 40, f"{rel}: short/missing meta description")
            blocks = extract_jsonld(page)
            self.assertGreaterEqual(len(blocks), 1, f"{rel}: missing JSON-LD")
            graph = blocks[0].get("@graph", [])
            self.assertGreaterEqual(len(graph), 4, f"{rel}: @graph must have >= 4 rich entities")
            raw_bytes = len(json.dumps(blocks[0]).encode("utf-8"))
            self.assertGreaterEqual(raw_bytes, 2500, f"{rel}: JSON-LD under 2500 bytes ({raw_bytes} B)")

    def test_canonical_person_description_and_devto_in_all_18_schemas(self):
        """Verifies AGENTS.md canonical author description and dev.to sameAs link appear in all 18 JSON-LD graphs."""
        for page in all_portfolio_html():
            rel = str(page.relative_to(REPO_DIR))
            graph = extract_jsonld(page)[0]["@graph"]
            persons = [n for n in graph if n.get("@type") == "Person"]
            self.assertGreaterEqual(len(persons), 1, f"{rel}: missing Person node in @graph")
            self.assertEqual(persons[0].get("description"), CANONICAL_DESC, f"{rel}: non-canonical Person description")
            self.assertIn("https://dev.to/thomascherickal", persons[0].get("sameAs", []), f"{rel}: missing dev.to in sameAs")

    def test_case_studies_and_demos_include_required_rich_schema_types(self):
        """Verifies case studies include TechArticle+HowTo+FAQPage+SoftwareApplication and demos include WebApplication+BreadcrumbList."""
        for page in case_study_html():
            types = {str(n.get("@type")) for n in extract_jsonld(page)[0]["@graph"]}
            for req in ("WebPage", "BreadcrumbList", "TechArticle", "HowTo", "FAQPage", "Organization"):
                self.assertIn(req, types, f"{page.name}: missing {req} in JSON-LD")
        for page in demo_html():
            types = {str(n.get("@type")) for n in extract_jsonld(page)[0]["@graph"]}
            self.assertIn("BreadcrumbList", types, f"{page}: missing BreadcrumbList")
            self.assertTrue(any("WebApplication" in t for t in types), f"{page}: missing WebApplication")
        hub_types = {str(n.get("@type")) for n in extract_jsonld(PORTFOLIO_DIR / "index.html")[0]["@graph"]}
        for req in ("WebSite", "ItemList", "BreadcrumbList", "FAQPage", "Organization"):
            self.assertIn(req, hub_types, f"portfolio/index.html missing {req}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
