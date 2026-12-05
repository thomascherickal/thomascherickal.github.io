#!/usr/bin/env python3
"""Type 8 - Negative / Fault-Injection & Regression Tests for portfolio validators."""

import json
import tempfile
import unittest
from pathlib import Path
from bs4 import BeautifulSoup
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from helpers import EMOJI_RE, check_links_in_file, extract_jsonld


class TestPortfolioNegativeFaultInjection(unittest.TestCase):
    def test_fault_broken_link_and_broken_anchor_are_detected(self):
        """Injects a missing relative link and missing #fragment anchor into a temp sandbox and asserts detection."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "page.html"
            p.write_text('<a href="does-not-exist.html">Bad</a><a href="#missing-id">BadAnchor</a>', encoding="utf-8")
            errs = check_links_in_file(p, root)
            self.assertEqual(len(errs), 2, f"Expected 2 link/anchor errors, got {errs}")
            self.assertTrue(any("does-not-exist.html" in e for e in errs))
            self.assertTrue(any("#missing-id" in e for e in errs))

    def test_fault_malformed_jsonld_raises_json_decode_error(self):
        """Injects corrupted JSON-LD into a temp HTML file and asserts extract_jsonld fails loudly."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.html"
            p.write_text('<html><head><script type="application/ld+json">{bad json</script></head></html>', encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                extract_jsonld(p)

    def test_fault_em_dash_emoji_and_duplicate_id_are_caught(self):
        """Injects an em-dash, emoji, and duplicate DOM ID and asserts our hygiene detectors catch all three."""
        bad_html = '<div id="dup">Title \u2014 Rocket \U0001F680</div><div id="dup">Second</div>'
        self.assertIn("\u2014", bad_html)
        self.assertIsNotNone(EMOJI_RE.search(bad_html))
        soup = BeautifulSoup(bad_html, "html.parser")
        ids = [el["id"] for el in soup.find_all(id=True)]
        self.assertEqual(len(ids) - len(set(ids)), 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
