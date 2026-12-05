#!/usr/bin/env python3
"""Tests for Developer Pages, Development Pricing SSOT Data, and Standalone Calculator."""

import os
import sys
import unittest
from bs4 import BeautifulSoup, builder_registry

HTML_PARSER = "lxml" if builder_registry.lookup("lxml") is not None else "html.parser"

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from python.ssot.load import SSOTData
from python.ssot.format import dev_hourly_rate, dev_tier_price, dev_tier_price_list, call_formatter
from python.ssot.validate import validate_all


class TestDeveloperAndDevPricing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = SSOTData()

    def _soup(self, rel):
        with open(os.path.join(REPO_DIR, rel), encoding="utf-8") as f:
            return BeautifulSoup(f.read(), HTML_PARSER)

    def test_development_pricing_ssot_data_and_formatters(self):
        """Verifies data/development-pricing.json passes schema validation and SSOT formatters."""
        self.assertEqual(validate_all(), [])
        self.assertEqual(self.data.get("development-pricing.quality_and_billing_rules.test_coverage_target_percent"), 100)
        self.assertEqual(dev_hourly_rate(self.data, "python-ai"), "$150/hr")
        self.assertEqual(dev_hourly_rate(self.data, "go-cloud"), "$175/hr")
        self.assertEqual(dev_hourly_rate(self.data, "rust-systems"), "$200/hr")
        self.assertEqual(dev_tier_price(self.data, "python-ai:agent-orchestrator:1"), "$10,000")
        self.assertEqual(dev_tier_price(self.data, "go-cloud:ai-edge-gateway:2"), "$10,500")
        self.assertEqual(dev_tier_price(self.data, "rust-systems:pyo3-accelerator:5"), "$3,000")
        self.assertEqual(dev_tier_price(self.data, "rust-systems:wgpu-compute-kernel:6"), "Custom")
        self.assertEqual(
            dev_tier_price_list(self.data, "python-ai:local-llm-stack"),
            "$8,000 / $6,000 / $4,000 / $4,000 / $2,000 / Custom",
        )
        self.assertEqual(call_formatter(self.data, "dev_hourly_rate(go-cloud)"), "$175/hr")
        self.assertEqual(call_formatter(self.data, "dev_tier_price(rust-systems:cpu-slm-runner:3)"), "$8,000")
        self.assertEqual(call_formatter(self.data, "dev_min_tier_price(python-ai:1)"), "$8,000")
        self.assertEqual(call_formatter(self.data, "dev_min_tier_price(go-cloud:2)"), "$7,500")
        self.assertEqual(call_formatter(self.data, "dev_min_tier_price(rust-systems:5)"), "$3,000")
        self.assertEqual(call_formatter(self.data, "dev_min_tier_price(python-ai:6)"), "Custom")
        self.assertIn("Custom", call_formatter(self.data, "dev_tier_price_list(go-cloud:finops-budget-proxy)"))

    def test_three_developer_pages_structure_and_portfolio_links(self):
        """Verifies python-ai-engineer, go-cloud-engineer, and rust-systems-engineer pages."""
        specs = [
            ("python-ai-engineer.html", "portfolio/valkyrie-studio.html"),
            ("go-cloud-engineer.html", "portfolio/enterprise-ai-gateway.html"),
            ("rust-systems-engineer.html", "portfolio/ferrum-gpu.html"),
        ]
        for rel, expected_proj in specs:
            soup = self._soup(rel)
            main = soup.find("main")
            self.assertEqual(len(soup.find_all("h1")), 1, f"{rel} must have 1 H1")
            self.assertEqual(len(main.find_all("h2")), 6, f"{rel} must have 6 H2 sections")
            self.assertGreaterEqual(len(main.get_text(" ", strip=True).split()), 950, f"{rel} under 950 words")
            hrefs = {a.get("href", "") for a in soup.find_all("a", href=True)}
            self.assertIn(expected_proj, hrefs)
            self.assertIn("development-pricing.html", hrefs)
            self.assertIn("https://linkedin.com/in/thomascherickal", hrefs)

    def test_development_pricing_page_and_standalone_calculator(self):
        """Verifies development-pricing.html mounts standalone calculator isolated from training calculator."""
        soup = self._soup("development-pricing.html")
        for el_id in ("btn-dev-python", "btn-dev-go", "btn-dev-rust", "dev-calc-scope", "dev-display-price", "dev-calc-cta"):
            self.assertIsNotNone(soup.find(id=el_id), f"Missing #{el_id}")
        scripts = [s.get("src", "") for s in soup.find_all("script", src=True)]
        self.assertIn("development-pricing-calculator.js", scripts)
        self.assertNotIn("training-pricing-calculator.js", scripts)
        self.assertGreaterEqual(len(soup.select("table.data-table")), 3)
        self.assertEqual(len(soup.select(".dev-project-card")), 18)
        self.assertNotIn("Enterprise AI Platform", soup.get_text(" ", strip=True))

    def test_header_dropdowns_and_faqs_dev_pricing_category(self):
        """Verifies Developer and Pricing dropdowns in header.html and Development Pricing FAQs."""
        header = self._soup("header.html")
        nav_hrefs = [a.get("href", "") for a in header.select("nav a[href]")]
        for expected in ("python-ai-engineer.html", "go-cloud-engineer.html", "rust-systems-engineer.html", "training-pricing.html", "development-pricing.html"):
            self.assertIn(expected, nav_hrefs)
        pricing_links = {a.get_text(" ", strip=True): a.get("href", "") for a in header.select("nav a[href]")}
        self.assertEqual(pricing_links.get("AI Training Pricing"), "training-pricing.html")
        self.assertEqual(pricing_links.get("Development Pricing"), "development-pricing.html")

        faqs = self._soup("faqs.html")
        self.assertIsNotNone(faqs.find(id="category-dev-pricing"))
        for fid in ("faq-67", "faq-68", "faq-69", "faq-70"):
            self.assertIsNotNone(faqs.find(id=fid), f"Missing #{fid} in faqs.html")
