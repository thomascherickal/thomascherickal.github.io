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

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON_DIR = os.path.join(REPO_DIR, "python")
sys.path.insert(0, PYTHON_DIR)

import check_links


from mixins.m_test_check_links_1 import TestCheckLinksMixin1
from mixins.m_test_check_links_2 import TestCheckLinksMixin2


class TestCheckLinks(TestCheckLinksMixin1, TestCheckLinksMixin2, unittest.TestCase):
    """Combined test suite."""
