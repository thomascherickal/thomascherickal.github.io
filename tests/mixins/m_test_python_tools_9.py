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



class TestPythonToolsMixin9:
    def test_run_tests_recording_result_and_runner(self):
        """Verifies RecordingTestResult methods and run_all_tests outcomes."""
        stream = io.StringIO()
        res = run_tests.RecordingTestResult(stream, descriptions=True, verbosity=1)

        class DummyTest(unittest.TestCase):
            def test_dummy(self):
                """Dummy doc."""
                pass

        t = DummyTest("test_dummy")
        res.startTest(t)
        res.addSuccess(t)
        res.startTest(t)
        try:
            raise AssertionError("fail msg")
        except AssertionError:
            res.addFailure(t, sys.exc_info())
        res.startTest(t)
        try:
            raise RuntimeError("err msg")
        except RuntimeError:
            res.addError(t, sys.exc_info())
        res.startTest(t)
        res.addSkip(t, "skip reason")

        Statuses = [r["status"] for r in res.test_records]
        self.assertEqual(Statuses, ["PASSED", "FAILED", "ERROR", "SKIPPED"])

        # Test run_all_tests with mocked runner (success, failure, and SSOT tamper detection)
        fake_result_ok = MagicMock()
        fake_result_ok.testsRun = 5
        fake_result_ok.failures = []
        fake_result_ok.errors = []
        fake_result_ok.skipped = []
        fake_result_ok.wasSuccessful.return_value = True
        fake_result_ok.test_records = res.test_records

        temp_cache_dir = os.path.join(self.temp_dir, "tests_cache")
        os.makedirs(temp_cache_dir, exist_ok=True)

        with patch.object(run_tests, "TESTS_DIR", temp_cache_dir), \
             patch("unittest.TextTestRunner.run", return_value=fake_result_ok), \
             patch("sys.stdout", new_callable=io.StringIO):
            code_ok = run_tests.run_all_tests()
            self.assertEqual(code_ok, 0)

        # Simulate test failure
        fake_result_fail = MagicMock()
        fake_result_fail.testsRun = 5
        fake_result_fail.failures = [(t, "AssertionError")]
        fake_result_fail.errors = [(t, "RuntimeError")]
        fake_result_fail.skipped = []
        fake_result_fail.wasSuccessful.return_value = False
        fake_result_fail.test_records = res.test_records

        with patch.object(run_tests, "TESTS_DIR", temp_cache_dir), \
             patch("unittest.TextTestRunner.run", return_value=fake_result_fail), \
             patch("sys.stdout", new_callable=io.StringIO):
            code_fail = run_tests.run_all_tests()
            self.assertEqual(code_fail, 1)

        # Simulate SSOT data mutation detection
        with patch.object(run_tests, "TESTS_DIR", temp_cache_dir), \
             patch("unittest.TextTestRunner.run", return_value=fake_result_ok), \
             patch.object(run_tests, "get_data_dir_hashes", side_effect=[{"a.json": "h1"}, {"a.json": "h2", "new.json": "h3"}]), \
             patch("sys.stdout", new_callable=io.StringIO):
            code_tamper = run_tests.run_all_tests()
            self.assertEqual(code_tamper, 1)

