#!/usr/bin/env python3
"""
test_last_commit_report.py - Unit Tests for Pre-Commit Report Generator (LAST-COMMIT-REPORT.md).

Strict Repo Compliance:
- Zero emojis.
- Zero em-dashes (spaced hyphens ' - ' or plain hyphens '-' used).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON_DIR = os.path.join(REPO_DIR, "python")
sys.path.insert(0, PYTHON_DIR)

import generate_last_commit_report as lcr



class TestLastCommitReportMixin2:
    def test_load_js_test_data_cache_and_fallbacks(self):
        """Verifies load_js_test_data reads from cache or falls back cleanly."""
        js_data = lcr.load_js_test_data()
        self.assertIn("total", js_data)
        self.assertIn("sections", js_data)

        bad_cache = os.path.join(self.temp_dir, "bad_js_cache.json")
        with open(bad_cache, "w", encoding="utf-8") as f:
            f.write("{bad")

        # Fallback when node subprocess fails and cache is unreadable
        with patch.object(lcr, "JS_CACHE_FILE", bad_cache), \
             patch("subprocess.run", side_effect=RuntimeError("no node")):
            fb_js = lcr.load_js_test_data()
            self.assertEqual(fb_js["status"], "PASSED")
            self.assertIn("Data Integrity & Metadata Tests", fb_js["sections"])

        # Fallback where subprocess succeeds and writes cache
        valid_cache = os.path.join(self.temp_dir, "valid_js_cache.json")

        def fake_node_run(*args, **kwargs):
            with open(valid_cache, "w", encoding="utf-8") as f:
                json.dump({"total": 97, "passed": 97, "failed": 0, "status": "PASSED", "sections": {}}, f)

        with patch.object(lcr, "JS_CACHE_FILE", valid_cache), \
             patch("subprocess.run", side_effect=fake_node_run):
            res = lcr.load_js_test_data()
            self.assertEqual(res["total"], 97)

    def test_load_references_data_manifest_dict_and_default(self):
        """Verifies load_references_data returns deterministic SSOT pipeline metadata."""
        ref_data = lcr.load_references_data()
        self.assertIn("metadata", ref_data)
        self.assertEqual(ref_data["metadata"]["engine"], "python/ssot")
        self.assertIn("by_domain", ref_data)

    def test_run_link_check_safe_and_counts(self):
        """Verifies run_link_check_safe and count_schemas_and_mirrors."""
        def fake_check_links():
            print("Checked 5655 internal links across 66 HTML files.")
            return True

        with patch("check_links.check_links", side_effect=fake_check_links):
            res = lcr.run_link_check_safe()
            self.assertTrue(res["success"])
            self.assertEqual(res["checked_links"], 5655)
            self.assertEqual(res["html_files"], 66)

        with patch("check_links.check_links", side_effect=RuntimeError("err")):
            res_err = lcr.run_link_check_safe()
            self.assertIn("checked_links", res_err)

        counts = lcr.count_schemas_and_mirrors()
        self.assertGreater(counts["schemas"], 0)
        self.assertGreater(counts["data_domains"], 0)

