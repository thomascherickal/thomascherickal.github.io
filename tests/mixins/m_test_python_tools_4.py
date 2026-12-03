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



class TestPythonToolsMixin4:
    def test_generate_metrics_and_sitemap(self):
        """Verifies generate_metrics and generate_sitemap functions."""
        self.assertIn("500 bytes", generate_metrics.format_bytes(500))
        self.assertIn("KB", generate_metrics.format_bytes(2048))
        self.assertIn("MB", generate_metrics.format_bytes(2 * 1024 * 1024))
        self.assertIn("git version", generate_metrics.get_git_output(["--version"]))
        self.assertEqual(generate_metrics.get_git_output(["nonexistent-subcommand-xyz"]), "")

        with patch("sys.stdout", new_callable=io.StringIO):
            generate_metrics.generate_metrics()

        temp_sitemap = os.path.join(self.temp_dir, "sitemap.xml")
        with patch.object(generate_sitemap, "SITEMAP_FILE", temp_sitemap), \
             patch("sys.stdout", new_callable=io.StringIO):
            generate_sitemap.generate_sitemap()
            self.assertTrue(os.path.exists(temp_sitemap))

