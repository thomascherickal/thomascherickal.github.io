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

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON_DIR = os.path.join(REPO_DIR, "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import generate_test_coverage_report as cov_reporter


from mixins.m_test_coverage_report_1 import TestCoverageReportMixin1
from mixins.m_test_coverage_report_2 import TestCoverageReportMixin2
from mixins.m_test_coverage_report_3 import TestCoverageReportMixin3


class TestCoverageReport(TestCoverageReportMixin1, TestCoverageReportMixin2, TestCoverageReportMixin3, unittest.TestCase):
    """Combined test suite."""
