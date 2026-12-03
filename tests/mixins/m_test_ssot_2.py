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



class TestSSOTSystemMixin2:
    def test_format_tier_and_extra_seat_and_installment_helpers(self):
        self.assertEqual(tier_price(self.data, "flagship-business-training:1"), "$1,000")
        self.assertEqual(tier_price(self.data, "flagship-business-training:2"), "$750")
        self.assertEqual(tier_price(self.data, "flagship-business-training:3"), "$500")
        self.assertEqual(tier_price(self.data, "flagship-business-training:5"), "$250")
        self.assertEqual(tier_price(self.data, "flagship-business-training:6"), "Custom")
        self.assertEqual(tier_price(self.data, "individual-service-business:1"), "$100")
        self.assertEqual(tier_price(self.data, "individual-service-business:5"), "$25")
        self.assertEqual(
            extra_seat_price_list(self.data, "flagship-business-training"),
            "+$100 / +$75 / +$50 / +$50 / +$25 / Custom",
        )
        self.assertEqual(extra_seat_tier_price(self.data, "flagship-business-training:2"), "$75")
        self.assertEqual(extra_seat_tier_price(self.data, "flagship-business-training:3"), "$50")
        self.assertEqual(extra_seat_tier_price(self.data, "flagship-business-training:5"), "$25")
        self.assertEqual(extra_seat_tier_price(self.data, "flagship-business-training:6"), "Custom")
        self.assertEqual(
            installment_amount_list(self.data, "flagship-business-training"),
            "$100 / $75 / $50 / $50 / $25 / Custom",
        )
        self.assertEqual(
            installment_amount_list(self.data, "individual-service-business"),
            "$10 / $7.50 / $5 / $5 / $2.50 / Custom",
        )

    def test_call_formatter(self):
        self.assertEqual(call_formatter(self.data, "money(1000)"), "$1,000")
        self.assertEqual(call_formatter(self.data, "reply_sla_phrase()"), "within one week")
        with self.assertRaises(KeyError):
            call_formatter(self.data, "unknown_fn()")

    def test_validate_all_passes(self):
        self.assertEqual(validate_all(), [])

    def test_render_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            env = Environment(loader=FileSystemLoader(tpl_dir), autoescape=False)
            html_path = os.path.join(tmp, "sample.html")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(
                    "<p><!--ssot:fmt.tier_price_list(flagship-business-training)-->old<!--/ssot--></p>"
                    "<p><!--ssot:offerings.flagship-business-training.cohort_capacity.max_seats-->0<!--/ssot--></p>"
                )
            self.assertTrue(render_file(html_path, self.data, env, check_only=False))
            self.assertFalse(render_file(html_path, self.data, env, check_only=False))
            self.assertFalse(render_file(html_path, self.data, env, check_only=True))

