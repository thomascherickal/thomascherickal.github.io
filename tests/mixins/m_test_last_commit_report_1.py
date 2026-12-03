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



class TestLastCommitReportMixin1:
    """Verifies generate_last_commit_report.py across normal and fallback code paths."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_run_git_cmd_success_and_errors(self):
        """Verifies run_git_cmd handles normal execution, CalledProcessError, and generic Exception."""
        branch = lcr.run_git_cmd(["rev-parse", "--abbrev-ref", "HEAD"])
        self.assertTrue(len(branch) > 0)

        err_msg = lcr.run_git_cmd(["invalid-git-subcommand-xyz"])
        self.assertIn("Error executing git", err_msg)

        with patch("subprocess.run", side_effect=RuntimeError("mock failure")):
            exc_msg = lcr.run_git_cmd(["status"])
            self.assertIn("Exception executing git", exc_msg)

    def test_load_python_test_data_cache_and_fallback(self):
        """Verifies load_python_test_data reads from cache or falls back to static discovery."""
        data = lcr.load_python_test_data()
        self.assertIn("tests_run", data)
        self.assertIn("modules", data)

        # Test static discovery fallback with a lightweight temporary test directory
        fake_tests_dir = os.path.join(self.temp_dir, "tests")
        os.makedirs(fake_tests_dir, exist_ok=True)
        sample_test_py = os.path.join(fake_tests_dir, "test_sample.py")
        with open(sample_test_py, "w", encoding="utf-8") as f:
            f.write(
                "import unittest\n"
                "class SampleTest(unittest.TestCase):\n"
                "    def test_with_doc(self):\n"
                "        '''Sample doc.'''\n"
                "        self.assertTrue(True)\n"
                "    def test_without_doc(self):\n"
                "        self.assertTrue(True)\n"
            )

        bad_cache = os.path.join(self.temp_dir, "bad_cache.json")
        with open(bad_cache, "w", encoding="utf-8") as f:
            f.write("{invalid json")

        with patch.object(lcr, "PY_CACHE_FILE", bad_cache), \
             patch.object(lcr, "TESTS_DIR", fake_tests_dir):
            fallback_data = lcr.load_python_test_data()
            self.assertEqual(fallback_data["status"], "PASSED")
            self.assertIn("test_sample", fallback_data["modules"])
            self.assertEqual(fallback_data["modules"]["test_sample"]["total"], 2)

