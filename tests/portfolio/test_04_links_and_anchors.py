#!/usr/bin/env python3
"""Type 4 - Deep Broken-Link & Anchor Integrity Tests across all portfolio HTML and JS files."""

import unittest
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from helpers import REPO_DIR, PORTFOLIO_DIR, all_portfolio_html, check_links_in_file, parse_soup


class TestPortfolioLinksAndAnchors(unittest.TestCase):
    def test_zero_broken_internal_links_or_anchors_in_all_18_portfolio_pages(self):
        """Checks every internal href and #fragment anchor across all 18 HTML pages under portfolio/."""
        errors = []
        for page in all_portfolio_html():
            errors.extend(check_links_in_file(page, REPO_DIR))
        self.assertEqual(errors, [], "Broken links/anchors in portfolio/:\n" + "\n".join(errors))

    def test_zero_broken_local_src_resources_in_all_18_portfolio_pages(self):
        """Verifies every local <img src>, <script src>, and <link href> resolves to an existing file on disk."""
        missing = []
        for page in all_portfolio_html():
            soup = parse_soup(page)
            for tag in soup.find_all(["img", "script", "link"]):
                val = (tag.get("src") or tag.get("href") or "").strip()
                if not val or val.startswith(("http://", "https://", "data:", "#", "mailto:")):
                    continue
                clean = val.split("?")[0].split("#")[0]
                if not clean:
                    continue
                target = (REPO_DIR / clean.lstrip("/")) if clean.startswith("/") else (page.parent / clean)
                if not target.resolve().exists():
                    missing.append(f"{page.relative_to(REPO_DIR)}: missing asset '{val}'")
        self.assertEqual(missing, [], "Broken local src/href assets:\n" + "\n".join(missing))

    def test_zero_stale_portfolio_subdomain_references(self):
        """Ensures zero stale portfolio.thedigitalfuturist.com URLs remain anywhere under portfolio/."""
        stale = []
        for page in list(all_portfolio_html()) + [PORTFOLIO_DIR / "data" / "projects.js", PORTFOLIO_DIR / "assets" / "app.js"]:
            if "portfolio.thedigitalfuturist.com" in page.read_text(encoding="utf-8").lower():
                stale.append(str(page.relative_to(REPO_DIR)))
        self.assertEqual(stale, [], f"Stale portfolio.thedigitalfuturist.com references found in: {stale}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
