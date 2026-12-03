#!/usr/bin/env python3
"""
test_coverage_report.py - Unit Tests for Test Coverage Reporter.

Strict Repo Compliance:
- Zero emojis.
- Zero em-dashes (spaced hyphens ' - ' or plain hyphens '-' used).
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON_DIR = os.path.join(REPO_DIR, "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import generate_test_coverage_report as cov_reporter



class TestCoverageReportMixin1:
    """Verifies coverage formatting, metric computation, and report generation."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_format_line_ranges(self):
        """Verifies formatting line numbers into concise readable ranges."""
        self.assertEqual(cov_reporter.format_line_ranges([]), "-")
        self.assertEqual(cov_reporter.format_line_ranges([5]), "5")
        self.assertEqual(cov_reporter.format_line_ranges([1, 2, 3, 5, 7, 8, 9]), "1-3, 5, 7-9")
        self.assertEqual(cov_reporter.format_line_ranges([10, 11, 12]), "10-12")

    def test_get_git_info(self):
        """Verifies retrieving git commit and branch info, plus fallback on error."""
        commit_hash, branch = cov_reporter.get_git_info()
        self.assertIsInstance(commit_hash, str)
        self.assertIsInstance(branch, str)
        self.assertTrue(len(commit_hash) > 0)
        self.assertTrue(len(branch) > 0)

        with patch("subprocess.check_output", side_effect=RuntimeError("git err")):
            c_err, b_err = cov_reporter.get_git_info()
            self.assertEqual(c_err, "unknown")
            self.assertEqual(b_err, "main")

    def test_run_python_coverage_with_mocked_subprocess(self):
        """Verifies run_python_coverage handles fresh and missing .coverage files."""
        cov_json = os.path.join(self.temp_dir, "cov.json")

        def fake_subproc(cmd, **kwargs):
            if "json" in cmd:
                with open(cov_json, "w", encoding="utf-8") as f:
                    json.dump({"files": {"python/build.py": {"summary": {"num_statements": 10}}}}, f)

        # Case 1: no .coverage file -> runs coverage run + coverage json
        with patch.object(cov_reporter, "REPO_DIR", self.temp_dir), \
             patch("subprocess.run", side_effect=fake_subproc):
            res = cov_reporter.run_python_coverage(cov_json)
            self.assertIn("files", res)

        # Case 2: fresh .coverage exists, but json output fails to write
        fake_cov = os.path.join(self.temp_dir, ".coverage")
        with open(fake_cov, "w", encoding="utf-8") as f:
            f.write("cov")
        missing_json = os.path.join(self.temp_dir, "missing.json")
        with patch.object(cov_reporter, "REPO_DIR", self.temp_dir), \
             patch("subprocess.run"):
            res_empty = cov_reporter.run_python_coverage(missing_json)
            self.assertEqual(res_empty, {})

