#!/usr/bin/env python3
"""
test_mobile_responsive_boundaries.py - Mobile Viewport Overflow & Text Boundary Regression Suite.

Ensures zero CSS, template, or HTML inline styles can cause horizontal mobile overflow
or text escaping card/button/screen boundaries on narrow mobile viewports (320px-768px).

Strict Repo Compliance:
- Zero emojis.
- Zero em-dashes.
"""

import glob
import os
import re
import unittest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestMobileResponsiveBoundaries(unittest.TestCase):
    def test_01_zero_unguarded_minmax_tracks_in_css_templates_and_html(self):
        """Every minmax(NNNpx, ...) with NNN >= 150 must use minmax(min(100%, NNNpx), ...) to prevent mobile overflow."""
        offenders = []
        scan_paths = (
            sorted(glob.glob(os.path.join(REPO_DIR, "css", "*.css")))
            + sorted(glob.glob(os.path.join(REPO_DIR, "portfolio", "**", "*.css"), recursive=True))
            + sorted(glob.glob(os.path.join(REPO_DIR, "templates", "**", "*.j2"), recursive=True))
        )
        for dp, dn, fn in os.walk(REPO_DIR):
            dn[:] = [d for d in dn if d not in (".git", "node_modules", "__pycache__", "md-html-sync", "tests")]
            for f in sorted(fn):
                if f.endswith(".html"):
                    scan_paths.append(os.path.join(dp, f))

        pat = re.compile(r"minmax\(\s*(\d+)px\s*,")
        for path in scan_paths:
            rel = os.path.relpath(path, REPO_DIR)
            with open(path, encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            for m in pat.finditer(txt):
                if int(m.group(1)) >= 150:
                    offenders.append(f"{rel}: {m.group(0)}")
        self.assertEqual(offenders, [], "Unguarded minmax() tracks >= 150px found:\n" + "\n".join(offenders[:20]))

    def test_02_responsive_css_loaded_last_among_stylesheets(self):
        """Main-site HTML pages loading responsive.css must place it as the final <link rel='stylesheet'> in <head>."""
        offenders = []
        for dp, dn, fn in os.walk(REPO_DIR):
            dn[:] = [
                d for d in dn
                if d not in (".git", "node_modules", "__pycache__", "md-html-sync", "tests", "templates", "article-footers")
            ]
            for f in sorted(fn):
                if not f.endswith(".html") or f in ("header.html", "footer.html", "google43d90cf6a204dc6d.html"):
                    continue
                path = os.path.join(dp, f)
                rel = os.path.relpath(path, REPO_DIR)
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    raw = fh.read()
                if "responsive.css" not in raw or "</head>" not in raw:
                    continue
                head = raw[: raw.find("</head>")]
                links = re.findall(r'<link\b[^>]*rel="stylesheet"[^>]*>', head)
                if links and "responsive.css" not in links[-1]:
                    offenders.append(f"{rel}: last stylesheet is {links[-1]}")
        self.assertEqual(offenders, [], "Stylesheets loaded after responsive.css:\n" + "\n".join(offenders))

    def test_03_zero_fixed_two_column_inline_grids_in_html(self):
        """Inline style attributes must not hardcode grid-template-columns: 1fr 1fr without mobile wrapping."""
        offenders = []
        pat = re.compile(r'style="[^"]*grid-template-columns\s*:\s*1fr\s+1fr\s*[;"]')
        for dp, dn, fn in os.walk(REPO_DIR):
            dn[:] = [d for d in dn if d not in (".git", "node_modules", "__pycache__", "md-html-sync", "tests")]
            for f in sorted(fn):
                if not f.endswith(".html"):
                    continue
                path = os.path.join(dp, f)
                rel = os.path.relpath(path, REPO_DIR)
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    txt = fh.read()
                if pat.search(txt):
                    offenders.append(rel)
        self.assertEqual(offenders, [], f"Hardcoded inline 1fr 1fr grids found: {offenders}")

    def test_04_mobile_button_and_text_boundary_rules_present(self):
        """Core, footer, navbar, and portfolio stylesheets must enforce mobile text wrapping and min-width: 0."""
        with open(os.path.join(REPO_DIR, "css", "responsive.css"), encoding="utf-8") as f:
            resp = f.read()
        self.assertIn("white-space: normal !important;", resp)
        self.assertIn("overflow-wrap: anywhere;", resp)
        self.assertIn("min-width: 0;", resp)

        with open(os.path.join(REPO_DIR, "css", "buttons.css"), encoding="utf-8") as f:
            btns = f.read()
        self.assertIn("white-space: normal !important;", btns)

        with open(os.path.join(REPO_DIR, "footer.html"), encoding="utf-8") as f:
            footer_html = f.read()
        self.assertNotIn("white-space:nowrap", footer_html.replace(" ", ""))

        with open(os.path.join(REPO_DIR, "portfolio", "assets", "styles.css"), encoding="utf-8") as f:
            pstyles = f.read()
        self.assertIn("overflow-wrap: anywhere;", pstyles)
        self.assertIn("white-space: normal;", pstyles)

    def test_05_header_nav_has_zero_stray_paragraphs_or_prose_blocks(self):
        """Primary <nav> in header.html and synced pages must contain only brand, toggle, badge, and nav-links items."""
        from bs4 import BeautifulSoup

        for rel in ("header.html", "index.html", "guarantees.html", "training-pricing.html"):
            with open(os.path.join(REPO_DIR, rel), encoding="utf-8") as f:
                soup = BeautifulSoup(f.read(), "lxml")
            nav = soup.find("nav")
            self.assertIsNotNone(nav, f"{rel}: missing <nav>")
            stray = nav.find_all(["p", "section", "article", "h1", "h2", "h3"])
            self.assertEqual(stray, [], f"{rel}: stray prose element(s) inside <nav>: {stray}")


if __name__ == "__main__":
    unittest.main()
