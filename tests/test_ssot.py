#!/usr/bin/env python3
"""Unit tests for python/ssot (load, format, validate, render idempotency)."""

import os
import tempfile
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from python.ssot.load import SSOTData
from python.ssot.format import (
    money,
    tier_price_list,
    tier_price,
    extra_seat_price_list,
    extra_seat_tier_price,
    installment_amount_list,
    seats_phrase,
    duration_phrase,
    installment_phrase,
    reply_sla_phrase,
    tier_precedence_phrase,
    quarterly_cap_phrase,
    call_formatter,
)
from python.ssot.validate import validate_all
from python.ssot.render import render_file
from jinja2 import Environment, FileSystemLoader


from mixins.m_test_ssot_1 import TestSSOTSystemMixin1
from mixins.m_test_ssot_2 import TestSSOTSystemMixin2
from mixins.m_test_ssot_3 import TestSSOTSystemMixin3


class TestSSOTSystem(TestSSOTSystemMixin1, TestSSOTSystemMixin2, TestSSOTSystemMixin3, unittest.TestCase):
    """Combined test suite."""
