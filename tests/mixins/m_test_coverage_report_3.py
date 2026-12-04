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



class TestCoverageReportMixin3:
    def test_generate_coverage_report_mocked(self):
        """Verifies report generation with mocked coverage engines."""
        mock_py = {
            "files": {
                os.path.join(REPO_DIR, "python", "check_links.py"): {
                    "summary": {
                        "num_statements": 100,
                        "covered_lines": 95,
                        "missing_lines": 5,
                        "percent_covered": 95.0
                    },
                    "missing_lines": list(range(1, 25))
                }
            }
        }
        mock_js = {
            "training-pricing-calculator.js": {
                "path": os.path.join(REPO_DIR, "training-pricing-calculator.js"),
                "executable_lines": 600,
                "covered_lines": 590,
                "missed_lines": 10,
                "coverage_pct": 98.33,
                "missing": list(range(1, 25))
            }
        }

        report_file = os.path.join(self.temp_dir, "LAST-COMMIT-REPORT.md")
        with open(report_file, "w", encoding="utf-8") as f:
            f.write("# Git Commit Report\n\nSome initial commit details.\n")

        with patch("generate_test_coverage_report.run_python_coverage", return_value=mock_py):
            with patch("generate_test_coverage_report.run_javascript_coverage", return_value=mock_js):
                content = cov_reporter.generate_coverage_report(output_path=report_file)
                self.assertTrue(os.path.exists(report_file))
                self.assertIn("# Git Commit Report", content)
                self.assertIn("## Test Coverage Report (Python & JavaScript)", content)
                self.assertIn("### Coverage Executive Summary", content)
                self.assertIn("training-pricing-calculator.js", content)
                self.assertIn("check_links.py", content)
                self.assertNotIn(chr(0x2014), content)

                # Test idempotency (replacing coverage block without duplicating)
                content_second = cov_reporter.generate_coverage_report(output_path=report_file)
                self.assertEqual(content_second.count("## Test Coverage Report"), 1)

    def test_legacy_coverage_file_cleanup(self):
        """Verifies that legacy TEST_COVERAGE_REPORT.md is deleted when report runs."""
        legacy_file = os.path.join(self.temp_dir, "TEST_COVERAGE_REPORT.md")
        with open(legacy_file, "w", encoding="utf-8") as f:
            f.write("Old coverage report\n")

        report_file = os.path.join(self.temp_dir, "LAST-COMMIT-REPORT.md")
        with patch.object(cov_reporter, "LEGACY_COVERAGE_PATH", legacy_file):
            with patch("generate_test_coverage_report.run_python_coverage", return_value={"files": {}}):
                with patch("generate_test_coverage_report.run_javascript_coverage", return_value={}):
                    cov_reporter.generate_coverage_report(output_path=report_file)
                    self.assertFalse(os.path.exists(legacy_file))

