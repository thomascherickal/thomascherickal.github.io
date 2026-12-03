#!/usr/bin/env python3
"""Unit tests for python/ssot (load, format, validate, render idempotency)."""

import os
import tempfile
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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



class TestSSOTSystemMixin1:
    @classmethod
    def setUpClass(cls):
        cls.data = SSOTData()

    def test_load_dotted_paths(self):
        self.assertEqual(self.data.get("offerings.flagship-business-training.cohort_capacity.max_seats"), 20)
        self.assertEqual(self.data.get("offerings.individual-service-business.cohort_capacity.included_seats"), 10)
        self.assertEqual(self.data.get("tiers.1.multiplier"), 1.0)
        with self.assertRaises(KeyError):
            self.data.get("offerings.nonexistent.field")

    def test_format_money(self):
        self.assertEqual(money(1000), "$1,000")
        self.assertEqual(money(100), "$100")
        self.assertEqual(money(250.0), "$250")

    def test_format_tier_price_list(self):
        self.assertEqual(
            tier_price_list(self.data, "flagship-business-training"),
            "$1,000 / $750 / $500 / $500 / $250 / Custom",
        )
        self.assertEqual(
            tier_price_list(self.data, "individual-service-business"),
            "$100 / $75 / $50 / $50 / $25 / Custom",
        )

    def test_format_seats_and_duration_and_installments(self):
        self.assertEqual(
            seats_phrase(self.data, "flagship-business-training"),
            "up to 10 participants (+$100 per extra seat, max 20)",
        )
        self.assertEqual(
            duration_phrase(self.data, "flagship-business-training"),
            "2 calendar months (includes weekends as holidays)",
        )
        self.assertEqual(
            installment_phrase(self.data, "flagship-business-training"),
            "10 equal installments of 10%",
        )
        self.assertEqual(reply_sla_phrase(self.data), "within one week")
        self.assertEqual(quarterly_cap_phrase(self.data), "2 flagship cohorts per quarter")
        self.assertIn("Tier 6", tier_precedence_phrase(self.data))

