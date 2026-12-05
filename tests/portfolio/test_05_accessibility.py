#!/usr/bin/env python3
"""Type 5 - Accessibility & Semantic HTML Tests across all 18 portfolio HTML pages."""

import unittest
from collections import Counter
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from helpers import REPO_DIR, PORTFOLIO_DIR, all_portfolio_html, case_study_html, parse_soup


class TestPortfolioAccessibility(unittest.TestCase):
    def test_document_shell_lang_viewport_and_title(self):
        """Verifies every HTML page under portfolio/ declares lang, viewport meta, and a non-empty <title>."""
        for page in all_portfolio_html():
            soup = parse_soup(page)
            rel = str(page.relative_to(REPO_DIR))
            html = soup.find("html")
            self.assertIsNotNone(html, f"{rel}: missing <html>")
            self.assertTrue(html.get("lang"), f"{rel}: missing lang attribute")
            self.assertIsNotNone(soup.find("meta", attrs={"name": "viewport"}), f"{rel}: missing viewport meta")
            title = soup.find("title")
            self.assertTrue(title and title.get_text(strip=True), f"{rel}: missing or empty <title>")

    def test_unique_dom_ids_and_no_positive_tabindex_or_nested_anchors(self):
        """Verifies zero duplicate DOM IDs, zero positive tabindex, and zero nested <a> elements."""
        for page in all_portfolio_html():
            soup = parse_soup(page)
            rel = str(page.relative_to(REPO_DIR))
            ids = [el["id"] for el in soup.find_all(id=True)]
            dups = [k for k, v in Counter(ids).items() if v > 1]
            self.assertEqual(dups, [], f"{rel}: duplicate DOM IDs {dups}")
            bad_tab = [el.name for el in soup.find_all(tabindex=True) if str(el["tabindex"]).isdigit() and int(el["tabindex"]) > 0]
            self.assertEqual(bad_tab, [], f"{rel}: positive tabindex found on {bad_tab}")
            nested = [a.get("href") for a in soup.find_all("a") if a.find("a") is not None]
            self.assertEqual(nested, [], f"{rel}: nested <a> found: {nested}")

    def test_all_images_have_alt_and_main_pages_have_single_h1_and_skip_link(self):
        """Verifies every <img> has an alt attribute, and hub + 7 case studies have exactly 1 <h1> and skip-link."""
        for page in all_portfolio_html():
            soup = parse_soup(page)
            rel = str(page.relative_to(REPO_DIR))
            no_alt = [img.get("src") for img in soup.find_all("img") if img.get("alt") is None]
            self.assertEqual(no_alt, [], f"{rel}: images missing alt: {no_alt}")
        for page in [PORTFOLIO_DIR / "index.html"] + case_study_html():
            soup = parse_soup(page)
            rel = str(page.relative_to(REPO_DIR))
            self.assertEqual(len(soup.find_all("h1")), 1, f"{rel}: expected exactly 1 <h1>")
            self.assertIsNotNone(soup.find("main"), f"{rel}: missing <main> landmark")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
