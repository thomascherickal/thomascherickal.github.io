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



class TestPythonToolsMixin1:
    """Verifies core build, synchronization, and maintenance scripts in python/."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_build_wrapper_main(self):
        """Verifies build.py wrapper dispatches build and watch modes."""
        with patch("build.build") as mock_b, patch("build.watch") as mock_w:
            build.main([])
            mock_b.assert_called_once()
            mock_w.assert_not_called()

            mock_b.reset_mock()
            build.main(["--watch"])
            mock_b.assert_called_once()
            mock_w.assert_called_once()

    def test_build_components_extract_nav_and_footer(self):
        """Verifies extracting nav and footer tags and handling missing tags."""
        header_sample = '<header><nav class="nav">Nav Content</nav></header>'
        footer_sample = '<div class="wrap"><footer>Footer Content</footer></div>'
        self.assertEqual(build_components.extract_nav(header_sample), '<nav class="nav">Nav Content</nav>')
        self.assertEqual(build_components.extract_footer(footer_sample), '<footer>Footer Content</footer>')

        with self.assertRaises(ValueError):
            build_components.extract_nav("<div>No nav</div>")
        with self.assertRaises(ValueError):
            build_components.extract_footer("<div>No footer</div>")

