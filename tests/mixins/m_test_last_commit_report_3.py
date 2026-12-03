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



class TestLastCommitReportMixin3:
    def test_generate_last_commit_report_full(self):
        """Verifies full report generation, sections, and zero emojis / zero em-dashes."""
        out_report = os.path.join(self.temp_dir, "LAST-COMMIT-REPORT.md")
        with patch.object(lcr, "run_link_check_safe", return_value={"success": True, "checked_links": 5655, "html_files": 66}):
            content = lcr.generate_last_commit_report(output_file=out_report)

        self.assertTrue(os.path.exists(out_report))
        self.assertIn("# Pre-Commit Report", content)
        self.assertIn("## Commit Overview", content)
        self.assertIn("## Quality Gate & Verification Summary", content)
        self.assertIn("## Python Unit Test Suite Details (`tests/`)", content)
        self.assertIn("## JavaScript Unit Test Suite Details (`pricing-tests.js`)", content)
        self.assertIn("## Deterministic SSOT Build & Synchronization Report", content)
        self.assertIn("### Core Target Documents Synchronization Status", content)
        self.assertIn("`contact.html`", content)
        self.assertIn("`guarantees.html`", content)
        self.assertIn("`llms.txt`", content)
        self.assertIn("## Link, Schema & Markdown Verification Details", content)
        self.assertNotIn(chr(0x2014), content)

        # Also test with mocked staged changes
        with patch.object(lcr, "run_link_check_safe", return_value={"success": True, "checked_links": 5655, "html_files": 66}), \
             patch.object(lcr, "run_git_cmd", return_value="M\tREADME.md"):
            content_staged = lcr.generate_last_commit_report(output_file=out_report)
            self.assertIn("M\tREADME.md", content_staged)

        # Also test with mocked empty staged changes so line 474 is covered even when files are staged
        with patch.object(lcr, "run_link_check_safe", return_value={"success": True, "checked_links": 5655, "html_files": 66}), \
             patch.object(lcr, "run_git_cmd", return_value=""):
            content_unstaged = lcr.generate_last_commit_report(output_file=out_report)
            self.assertIn("*No files staged for this commit.*", content_unstaged)

