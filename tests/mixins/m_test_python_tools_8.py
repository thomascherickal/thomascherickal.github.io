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



class TestPythonToolsMixin8:
    def test_generate_favicons_and_og_card_suite(self):
        """Verifies generate_favicons, generate_og_card, and sync_og_card in a sandbox."""
        # 1. Missing source image raises FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            generate_favicons.generate_favicons(assets_dir=self.temp_dir)

        # 2. Valid synthetic JPEG generates WEBP, PNGs, ICO, and SVG
        jpeg_path = os.path.join(self.temp_dir, "site-icon.jpeg")
        img = Image.new("RGB", (32, 32), color=(10, 20, 40))
        img.save(jpeg_path, format="JPEG")

        with patch("sys.stdout", new_callable=io.StringIO):
            res = generate_favicons.generate_favicons(assets_dir=self.temp_dir)
            self.assertTrue(res)
            self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "site-icon.webp")))
            self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "favicon.ico")))
            self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "favicon.svg")))

        # 3. generate_og_card
        out_og = os.path.join(self.temp_dir, "og-card.png")

        def fake_chrome_run(cmd, check=True):
            Image.new("RGB", (120, 63), color=(0, 0, 0)).save(out_og, format="PNG")

        with patch("subprocess.run", side_effect=fake_chrome_run), \
             patch("sys.stdout", new_callable=io.StringIO):
            gen_path = generate_og_card.generate_og_card(icon_path=jpeg_path, output_path=out_og)
            self.assertEqual(gen_path, out_og)
            self.assertTrue(os.path.exists(out_og))

        # 4. sync_og_card
        fake_index = os.path.join(self.temp_dir, "index.html")
        with open(fake_index, "w", encoding="utf-8") as f:
            f.write(
                '<div class="stats-strip">'
                '<div class="stat-num">500+</div><div class="stat-label">Articles</div>'
                '<div class="stat-num">10+</div><div class="stat-label">Platforms</div>'
                '<div class="stat-num">10+</div><div class="stat-label">Languages</div>'
                '<div class="stat-num">2020</div><div class="stat-label">Since</div>'
                '</div><!-- end -->'
            )

        fake_gen_script = os.path.join(self.temp_dir, "generate_og_card.py")
        shutil.copyfile(os.path.join(PYTHON_DIR, "generate_og_card.py"), fake_gen_script)

        with patch.object(sync_og_card, "INDEX_HTML", fake_index), \
             patch.object(sync_og_card, "GENERATE_SCRIPT", fake_gen_script), \
             patch.object(sync_og_card, "OG_CARD_PATH", out_og), \
             patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="Generated")), \
             patch("sys.stdout", new_callable=io.StringIO):
            stats = sync_og_card.extract_index_stats()
            self.assertEqual(len(stats), 4)
            sync_og_card.sync_og_card(force_render=True)
            sync_og_card.sync_og_card(force_render=False)

            # Error branches in sync_og_card
            with patch("subprocess.run", return_value=MagicMock(returncode=1, stderr="fail")):
                with self.assertRaises(RuntimeError):
                    sync_og_card.regenerate_og_card()

            with open(fake_index, "w", encoding="utf-8") as f:
                f.write("<html>No strip</html>")
            with self.assertRaises(ValueError):
                sync_og_card.extract_index_stats()

