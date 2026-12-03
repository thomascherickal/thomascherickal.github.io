#!/usr/bin/env python3
"""
test_check_links.py - Unit Tests for Link and Anchor Verifier.

Strict Repo Compliance:
- Zero emojis.
- Zero em-dashes (spaced hyphens ' - ' or plain hyphens '-' used).
"""

import os
import sys
import unittest
import tempfile
import shutil
from unittest.mock import patch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON_DIR = os.path.join(REPO_DIR, "python")
sys.path.insert(0, PYTHON_DIR)

import check_links



class TestCheckLinksMixin2:
    @patch("check_links.REPO_DIR")
    @patch("check_links.get_html_files")
    def test_check_links_detects_broken_file_and_fragment(self, mock_get_files, mock_repo_dir):
        """Verifies check_links detects broken file references and missing fragments."""
        mock_repo_dir.__str__.return_value = self.temp_dir
        f1 = os.path.join(self.temp_dir, "broken.html")
        with open(f1, "w", encoding="utf-8") as f:
            f.write('<a href="missing.html">Missing File</a><a href="#missing-anchor">Missing Anchor</a><a href="?query=1">Query</a>')

        mock_get_files.return_value = [f1]
        res = check_links.check_links()
        self.assertFalse(res)

    @patch("check_links.REPO_DIR")
    @patch("check_links.get_html_files")
    def test_check_links_resolves_root_and_directory(self, mock_get_files, mock_repo_dir):
        """Verifies check_links resolves root-relative paths and directory index.html."""
        check_links.REPO_DIR = self.temp_dir
        sub_dir = os.path.join(self.temp_dir, "subdir")
        os.makedirs(sub_dir, exist_ok=True)
        idx = os.path.join(sub_dir, "index.html")
        with open(idx, "w", encoding="utf-8") as f:
            f.write('<h1 id="root-heading">Hello</h1>')

        source = os.path.join(self.temp_dir, "source.html")
        with open(source, "w", encoding="utf-8") as f:
            f.write('<a href="/subdir/#root-heading">Subdir Root Link</a>')

        mock_get_files.return_value = [source, idx]
        try:
            res = check_links.check_links()
            self.assertTrue(res)
        finally:
            check_links.REPO_DIR = REPO_DIR

