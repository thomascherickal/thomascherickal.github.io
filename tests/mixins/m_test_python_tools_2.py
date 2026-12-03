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



class TestPythonToolsMixin2:
    def test_build_components_sandbox_all_branches(self):
        """Verifies build_components.build() and watch() across root and subdir HTML templates."""
        header_f = os.path.join(self.temp_dir, "header.html")
        footer_f = os.path.join(self.temp_dir, "footer.html")
        with open(header_f, "w", encoding="utf-8") as f:
            f.write('<nav><a href="index.html">Home</a><a href="business-services/s.html">S</a><img src="assets/logo.png"></nav>')
        with open(footer_f, "w", encoding="utf-8") as f:
            f.write('<footer><a href="contact.html">Contact</a><img src="assets/icon.png"></footer>')

        # 1. Page with skip-link and footer inside <main>, plus legacy mermaid script
        p1 = os.path.join(self.temp_dir, "page1.html")
        with open(p1, "w", encoding="utf-8") as f:
            f.write(
                '<html><head><script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>'
                '<script>mermaid.initialize({});</script></head>'
                '<body><a class="skip-link" href="#main">Skip</a>'
                '<main><h1>P1</h1><!-- START:FOOTER --><footer>Old</footer><!-- END:FOOTER --></main>'
                '</body></html>'
            )

        # 2. Page without skip-link, without </main>, only <body> and </body>
        p2 = os.path.join(self.temp_dir, "page2.html")
        with open(p2, "w", encoding="utf-8") as f:
            f.write('<html><body><h1>P2</h1></body></html>')

        # 3. Subdirectory page with existing header/footer blocks
        sub_dir = os.path.join(self.temp_dir, "business-services")
        os.makedirs(sub_dir, exist_ok=True)
        p3 = os.path.join(sub_dir, "sub.html")
        with open(p3, "w", encoding="utf-8") as f:
            f.write(
                '<html><body><!-- START:HEADER --><nav>Old</nav><!-- END:HEADER -->'
                '<main>Sub</main><script src="./components.js"></script></body></html>'
            )

        # 4. Excluded files
        with open(os.path.join(self.temp_dir, "google43d123.html"), "w", encoding="utf-8") as f:
            f.write("google")
        with open(os.path.join(self.temp_dir, "article-footer_dark.html"), "w", encoding="utf-8") as f:
            f.write("footer")

        with patch.object(build_components, "REPO_DIR", self.temp_dir), \
             patch.object(build_components, "HEADER_SRC", header_f), \
             patch.object(build_components, "FOOTER_SRC", footer_f), \
             patch("sync_schemas.sync_html_to_schemas", side_effect=RuntimeError("mock schema err")), \
             patch("md_html_sync.run_sync", side_effect=RuntimeError("mock md err")), \
             patch("generate_metrics.generate_metrics", side_effect=RuntimeError("mock metrics err")), \
             patch("sync_og_card.sync_og_card", side_effect=RuntimeError("mock og err")), \
             patch("sys.stdout", new_callable=io.StringIO):
            build_components.build()
            # Run second time to cover 'No changes needed' branch
            build_components.build()

        with open(p1, "r", encoding="utf-8") as f:
            c1 = f.read()
        self.assertIn("<!-- START:HEADER -->", c1)
        self.assertIn("<!-- START:FOOTER -->", c1)
        self.assertNotIn("mermaid@10.9.1", c1)
        self.assertIn('src="components.js"', c1)

        with open(p3, "r", encoding="utf-8") as f:
            c3 = f.read()
        self.assertIn('href="../index.html"', c3)
        self.assertIn('src="../components.js"', c3)

        # Test watch() loop with mtime change then KeyboardInterrupt
        call_count = {"n": 0}

        def fake_sleep(_):
            call_count["n"] += 1
            if call_count["n"] == 1:
                os.utime(header_f, (999999999, 999999999))
            else:
                raise KeyboardInterrupt()

        with patch.object(build_components, "HEADER_SRC", header_f), \
             patch.object(build_components, "FOOTER_SRC", footer_f), \
             patch.object(build_components, "build") as mock_b, \
             patch("time.sleep", side_effect=fake_sleep), \
             patch("sys.stdout", new_callable=io.StringIO):
            build_components.watch()
            self.assertEqual(mock_b.call_count, 1)

