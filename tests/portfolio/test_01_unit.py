#!/usr/bin/env python3
"""Type 1 - Unit Tests: Portfolio data structure, projects.js assets, and metadata."""

import re
import unittest
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from helpers import PORTFOLIO_DIR, all_portfolio_html, case_study_html, demo_html


class TestPortfolioUnit(unittest.TestCase):
    def test_portfolio_inventory_counts(self):
        """Verifies portfolio/ contains 1 hub, 7 case studies, and 10 interactive demos (18 HTML total)."""
        self.assertTrue((PORTFOLIO_DIR / "index.html").is_file())
        self.assertTrue((PORTFOLIO_DIR / "LICENSE").is_file())
        self.assertEqual(len(case_study_html()), 7)
        self.assertEqual(len(demo_html()), 10)
        self.assertEqual(len(all_portfolio_html()), 18)

    def test_projects_js_assets_and_demo_paths_exist(self):
        """Verifies every local src, lightSrc, icon, download, and demo path in data/projects.js exists on disk."""
        raw = (PORTFOLIO_DIR / "data" / "projects.js").read_text(encoding="utf-8")
        body = re.sub(r"/\*[\s\S]*?\*/", "", raw)
        refs = re.findall(r'(?:src|lightSrc|icon|download):\s*"([^"]+)"', body)
        self.assertGreaterEqual(len(refs), 80)
        missing = [r for r in refs if not r.startswith(("http://", "https://")) and not (PORTFOLIO_DIR / r).is_file()]
        self.assertEqual(missing, [], f"Missing files referenced in data/projects.js: {missing}")

    def test_projects_js_core_ids_and_internal_links(self):
        """Verifies all 6 core project IDs and internal consulting/skills links in data/projects.js."""
        body = (PORTFOLIO_DIR / "data" / "projects.js").read_text(encoding="utf-8")
        for pid in ("ferrum-cpu", "ferrum-gpu", "valkyrie-agent-studio", "go-ai-gateway", "cpp-enterprise-data-guard", "julia-ai-roi-simulation"):
            self.assertIn(f'id: "{pid}"', body)
        self.assertIn('consulting: "/"', body)
        self.assertIn('skills: "/portfolio/the-intelligence-repository.html"', body)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
