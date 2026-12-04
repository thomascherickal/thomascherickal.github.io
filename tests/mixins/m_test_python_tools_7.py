#!/usr/bin/env python3
"""
test_python_tools.py - Comprehensive Unit Tests for Python Utility Tools.
Covers build.py, build_components.py, build_md_files.py, md_html_sync.py,
sync_schemas.py, sync_pricing.py, generate_sitemap.py, generate_metrics.py,
generate_favicons.py, generate_og_card.py, sync_og_card.py, delete_page.py,
and run_tests.py.

Strict Repo Compliance:
- Zero emojis.
- Zero em-dashes (spaced hyphens ' - ' or plain hyphens '-' used).
"""

import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from bs4 import BeautifulSoup
from PIL import Image

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON_DIR = os.path.join(REPO_DIR, "python")
EXPERT_DIR = os.path.join(REPO_DIR, "nlp-fuzzy-expert")
import sys
for d in (PYTHON_DIR, EXPERT_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import build
import build_components
import build_md_files
import delete_page
import generate_favicons
import generate_metrics
import generate_og_card
import generate_sitemap
import md_html_sync
import run_tests
import sync_og_card
import sync_schemas



class TestPythonToolsMixin7:
    def test_md_html_sync_bidirectional_and_cli(self):
        """Verifies md_html_sync HTML->MD, MD->HTML, run_sync conflict resolution, watch, and CLI."""
        sync_dir = os.path.join(self.temp_dir, "md-html-sync")
        os.makedirs(os.path.join(sync_dir, "business-services"), exist_ok=True)
        os.makedirs(os.path.join(sync_dir, "claude-training"), exist_ok=True)
        os.makedirs(os.path.join(self.temp_dir, "business-services"), exist_ok=True)
        os.makedirs(os.path.join(self.temp_dir, "claude-training"), exist_ok=True)
        state_file = os.path.join(sync_dir, ".sync-state.json")

        # Create index.html, faqs.html, training-pricing.html, service page, and claude page
        index_html = os.path.join(self.temp_dir, "index.html")
        with open(index_html, "w", encoding="utf-8") as f:
            f.write(
                '<html><body><main><h1 class="hero-name">Thomas Cherickal</h1>'
                '<h2 class="hero-subtitle">Consultant</h2>'
                '<p class="hero-eyebrow"><img src="logo.png">The Future Is Now</p>'
                '<p class="hero-tagline">Tagline</p><p class="hero-bio">Bio text</p>'
                '<span class="role-chip">AI Architect</span>'
                '<div class="stat-item"><div class="stat-num">500+</div><div class="stat-label">Articles</div></div>'
                '<div class="home-services-grid"><a class="home-nav-card" href="s.html">'
                '<span class="home-nav-icon">01</span><h3 class="home-nav-title">Svc</h3>'
                '<p class="home-nav-desc">Desc</p></a></div>'
                '</main></body></html>'
            )

        faqs_html = os.path.join(self.temp_dir, "faqs.html")
        with open(faqs_html, "w", encoding="utf-8") as f:
            f.write(
                '<html><body><main><div class="faq-card"><h2>Q1?</h2>'
                '<p class="faq-answer">Old answer</p></div></main></body></html>'
            )

        pricing_html = os.path.join(self.temp_dir, "training-pricing.html")
        with open(pricing_html, "w", encoding="utf-8") as f:
            f.write(
                '<html><body><main><div class="package-card"><h2>Pkg</h2>'
                '<div>$3000 - Flagship</div></div></main></body></html>'
            )

        svc_html = os.path.join(self.temp_dir, "business-services", "svc.html")
        with open(svc_html, "w", encoding="utf-8") as f:
            f.write(
                '<html><body><main><h1>Old Svc</h1><h2>1. Overview</h2><p>Text</p>'
                '<table class="data-table"><tbody><tr><td><strong>Week 1</strong></td>'
                '<td>F</td><td>D</td><td>C</td></tr></tbody></table></main></body></html>'
            )

        claude_html = os.path.join(self.temp_dir, "claude-training", "c1.html")
        with open(claude_html, "w", encoding="utf-8") as f:
            f.write('<html><body><main><h1>Old Claude</h1></main></body></html>')

        mappings = {
            "index.html": "home.md",
            "faqs.html": "faqs.md",
            "training-pricing.html": "training-pricing.md",
            "business-services/svc.html": "business-services/svc.md",
            "claude-training/c1.html": "claude-training/c1.md"
        }

        with patch.object(md_html_sync, "REPO_DIR", self.temp_dir), \
             patch.object(md_html_sync, "SYNC_DIR", sync_dir), \
             patch.object(md_html_sync, "STATE_FILE", state_file), \
             patch.object(md_html_sync, "PAGE_MAPPINGS", mappings), \
             patch("sys.stdout", new_callable=io.StringIO):
            # Missing file checks
            self.assertEqual(md_html_sync.get_file_hash(os.path.join(self.temp_dir, "missing.txt")), "")
            self.assertEqual(md_html_sync.get_file_mtime(os.path.join(self.temp_dir, "missing.txt")), 0.0)
            self.assertFalse(md_html_sync.sync_html_to_md("missing.html", "missing.md"))
            self.assertFalse(md_html_sync.sync_md_to_html("missing.md", "missing.html"))

            # Initial sync (creates MD files)
            count = md_html_sync.run_sync()
            self.assertEqual(count, 5)

            # Unchanged sync pass
            self.assertEqual(md_html_sync.run_sync(), 0)

            # Force html_to_md and md_to_html via main()
            md_html_sync.main(["--html-to-md"])
            md_html_sync.main(["--md-to-html"])

            # Edit markdown files to trigger MD -> HTML propagation
            home_md = os.path.join(sync_dir, "home.md")
            with open(home_md, "r", encoding="utf-8") as f:
                hm = f.read()
            with open(home_md, "w", encoding="utf-8") as f:
                f.write(hm.replace("# Thomas Cherickal", "# Thomas C."))

            svc_md = os.path.join(sync_dir, "business-services", "svc.md")
            with open(svc_md, "w", encoding="utf-8") as f:
                f.write("# Updated Svc\n\n| **Week 1** | Focus 1 | Deliv 1 | Crit 1 |\n")

            self.assertGreaterEqual(md_html_sync.run_sync(), 2)

            # Test both changed conflict resolution (HTML newer vs MD newer)
            with open(index_html, "a", encoding="utf-8") as f:
                f.write("<!-- edit -->")
            with open(home_md, "a", encoding="utf-8") as f:
                f.write("\n<!-- md edit -->\n")
            os.utime(index_html, (2000000000, 2000000000))
            os.utime(home_md, (1900000000, 1900000000))
            self.assertEqual(md_html_sync.run_sync(), 1)

            # Test orphan pruning in state
            state = md_html_sync.load_state()
            state["deleted_orphan.html"] = {"html_hash": "123"}
            md_html_sync.save_state(state)
            md_html_sync.run_sync()
            self.assertNotIn("deleted_orphan.html", md_html_sync.load_state())

            # Test watch() with change then KeyboardInterrupt
            w_calls = {"n": 0}

            def fake_watch_sleep(_):
                w_calls["n"] += 1
                if w_calls["n"] == 1:
                    with open(home_md, "a", encoding="utf-8") as f:
                        f.write("\n")
                else:
                    raise KeyboardInterrupt()

            with patch("time.sleep", side_effect=fake_watch_sleep):
                md_html_sync.main(["--watch"])

