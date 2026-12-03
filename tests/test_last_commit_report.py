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

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON_DIR = os.path.join(REPO_DIR, "python")
sys.path.insert(0, PYTHON_DIR)

import generate_last_commit_report as lcr


from mixins.m_test_last_commit_report_1 import TestLastCommitReportMixin1
from mixins.m_test_last_commit_report_2 import TestLastCommitReportMixin2
from mixins.m_test_last_commit_report_3 import TestLastCommitReportMixin3
from mixins.m_test_last_commit_report_4 import TestLastCommitReportMixin4


class TestLastCommitReport(TestLastCommitReportMixin1, TestLastCommitReportMixin2, TestLastCommitReportMixin3, TestLastCommitReportMixin4, unittest.TestCase):
    """Combined test suite."""
