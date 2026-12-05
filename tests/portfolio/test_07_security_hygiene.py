#!/usr/bin/env python3
"""Type 7 - Security, Performance & AGENTS.md Hygiene Tests across portfolio/."""

import glob
import os
import unittest
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from helpers import EMOJI_RE, REPO_DIR, PORTFOLIO_DIR, all_portfolio_html, parse_soup


class TestPortfolioSecurityAndHygiene(unittest.TestCase):
    def test_noopener_on_all_blank_links_and_zero_mixed_http_or_document_write(self):
        """Verifies rel='noopener' on target='_blank', zero http:// mixed assets, and zero document.write."""
        for page in all_portfolio_html():
            rel = str(page.relative_to(REPO_DIR))
            txt = page.read_text(encoding="utf-8")
            soup = parse_soup(page)
            bad_blank = [a.get("href") for a in soup.find_all("a", target="_blank") if "noopener" not in (a.get("rel") or [])]
            self.assertEqual(bad_blank, [], f"{rel}: target=_blank missing noopener: {bad_blank}")
            mixed = [t.get("src") or t.get("href") for t in soup.find_all(["img", "script", "link"]) if (t.get("src") or t.get("href") or "").startswith("http://")]
            self.assertEqual(mixed, [], f"{rel}: mixed http:// assets: {mixed}")
            if page.parent.name != "go-ai-gateway":
                self.assertNotIn("document.write(", txt, f"{rel}: uses unsafe document.write")

    def test_zero_emojis_and_zero_em_dashes_across_portfolio(self):
        """Enforces AGENTS.md Zero Emojis and Zero Em-Dashes rules across all portfolio HTML and JS files."""
        files = list(all_portfolio_html()) + [PORTFOLIO_DIR / "data" / "projects.js", PORTFOLIO_DIR / "assets" / "app.js"]
        for f in files:
            rel = str(f.relative_to(REPO_DIR))
            txt = f.read_text(encoding="utf-8")
            self.assertIsNone(EMOJI_RE.search(txt), f"{rel}: contains prohibited emoji")
            for bad in ("\u2014", "&mdash;", "&#8212;"):
                self.assertNotIn(bad, txt, f"{rel}: contains prohibited em-dash ({bad!r})")

    def test_all_portfolio_images_under_400kb_and_zero_localhost_urls(self):
        """Enforces AGENTS.md < 400 KB image size ceiling and zero localhost URLs in portfolio HTML/JSON-LD."""
        oversized = []
        for f in sorted(glob.glob(str(PORTFOLIO_DIR / "**" / "*"), recursive=True)):
            if os.path.isfile(f) and f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif")):
                sz = os.path.getsize(f)
                if sz > 400 * 1024:
                    oversized.append((os.path.relpath(f, REPO_DIR), round(sz / 1024, 1)))
        self.assertEqual(oversized, [], f"Portfolio images exceeding 400 KB: {oversized}")
        for page in all_portfolio_html():
            txt = page.read_text(encoding="utf-8")
            self.assertNotIn("http://localhost", txt, f"{page.name}: contains localhost URL")
            self.assertNotIn("https://example.com", txt, f"{page.name}: contains example.com URL")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
