#!/usr/bin/env python3
"""Tests for build-time modular HTML components, SSOT Guarantees blocks, extracted CSS, and shared JS."""

import os
import sys
import unittest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from python import build_components


class TestModularHTMLComponents(unittest.TestCase):
    def test_partial_component_templates_and_shared_assets_exist(self):
        """Verifies all extracted partial templates, SSOT Jinja2 blocks, shared CSS, and shared JS exist."""
        partials = build_components._load_partial_components()
        for tok in ("FAVICONS", "PORTFOLIO_CTA", "MERMAID_INIT"):
            self.assertIn(tok, partials, f"Missing partial template for {tok}")
            self.assertTrue(partials[tok].strip(), f"Empty partial template for {tok}")
        for rel in (
            "css/developer.css",
            "css/portfolio.css",
            "js/copy-code.js",
            "js/portfolio-slideshow.js",
            "js/scroll-reveal.js",
            "templates/blocks/guarantees_banner.html.j2",
            "templates/blocks/guarantees_pillars.html.j2",
            "templates/blocks/guarantees_comparison_rows.html.j2",
            "templates/blocks/guarantees_apache_rights.html.j2",
        ):
            self.assertTrue(os.path.isfile(os.path.join(REPO_DIR, rel)), f"Missing shared asset {rel}")

    def test_adjust_partial_paths_prefixes_subdir_links_only(self):
        """Verifies relative href/src paths get ../ only in subdirectories and preserve external URLs."""
        sample = '<a href="contact.html">C</a><a href="https://example.com">E</a><link href="assets/favicon.ico" />'
        self.assertEqual(build_components._adjust_partial_paths(sample, False), sample)
        sub = build_components._adjust_partial_paths(sample, True)
        self.assertIn('href="../contact.html"', sub)
        self.assertIn('href="../assets/favicon.ico"', sub)
        self.assertIn('href="https://example.com"', sub)

    def test_pages_use_modular_markers_and_ssot_guarantees_banner(self):
        """Verifies all commercial, developer, tier, and service pages render <!--ssot:block.guarantees_banner-->."""
        for rel in (
            "index.html",
            "guarantees.html",
            "training-pricing.html",
            "development-pricing.html",
            "parity-pricing.html",
            "contact.html",
            "python-ai-engineer.html",
            "go-cloud-engineer.html",
            "rust-systems-engineer.html",
            "all-business-services.html",
            "pricing/pricing-tier-1-usa-uk-eu-100.html",
            "business-services/business-service-ai-developer-training.html",
        ):
            html = open(os.path.join(REPO_DIR, rel), encoding="utf-8").read()
            self.assertIn("<!--ssot:block.guarantees_banner-->", html, f"{rel} missing SSOT guarantees_banner")
            self.assertIn("Strictly $0 Upfront Deposit", html)
            self.assertIn("10% in Ten Milestone Installments", html)
            self.assertIn("Software Development", html)


if __name__ == "__main__":
    unittest.main()
