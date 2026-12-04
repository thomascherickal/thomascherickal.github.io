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



class TestCoverageReportMixin2:
    def test_run_javascript_coverage_v8_parsing(self):
        """Verifies run_javascript_coverage parses V8 byte-offset ranges into line stats."""
        v8_dir = os.path.join(self.temp_dir, "v8")
        os.makedirs(v8_dir, exist_ok=True)

        # Create a tiny JS file in temp_dir
        js_file = os.path.join(self.temp_dir, "training-pricing-calculator.js")
        js_src = "// Comment line\nconst a = 1;\nconst b = 2;\n"
        with open(js_file, "w", encoding="utf-8") as f:
            f.write(js_src)

        def fake_node_run(cmd, **kwargs):
            # Write one valid V8 json covering only 'const a = 1;' and one corrupt json
            v8_valid = os.path.join(v8_dir, "cov1.json")
            with open(v8_valid, "w", encoding="utf-8") as f:
                json.dump({
                    "result": [{
                        "url": "file:///path/training-pricing-calculator.js",
                        "functions": [{
                            "ranges": [
                                {"startOffset": 0, "endOffset": 28, "count": 1},
                                {"startOffset": 28, "endOffset": len(js_src), "count": 0}
                            ]
                        }]
                    }]
                }, f)
            with open(os.path.join(v8_dir, "corrupt.json"), "w", encoding="utf-8") as f:
                f.write("{corrupt")

        with patch.object(cov_reporter, "REPO_DIR", self.temp_dir), \
             patch("subprocess.run", side_effect=fake_node_run):
            results = cov_reporter.run_javascript_coverage(v8_dir)
            self.assertIn("training-pricing-calculator.js", results)
            info = results["training-pricing-calculator.js"]
            self.assertEqual(info["executable_lines"], 2)
            self.assertEqual(info["covered_lines"], 1)
            self.assertEqual(info["missed_lines"], 1)

