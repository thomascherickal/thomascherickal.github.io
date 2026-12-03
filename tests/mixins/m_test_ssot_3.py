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



class TestSSOTSystemMixin3:
    def test_faq_jsonld_sync_strips_ssot_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            env = Environment(loader=FileSystemLoader(tpl_dir), autoescape=False)
            faq_path = os.path.join(tmp, "faqs.html")
            with open(faq_path, "w", encoding="utf-8") as f:
                f.write(
                    '<html><head><script type="application/ld+json">\n'
                    '{"@context":"https://schema.org","@type":"FAQPage","mainEntity":[]}\n'
                    "</script></head><body>"
                    '<article class="faq-card"><h3 class="faq-question">Price?</h3>'
                    '<div class="faq-answer"><p><!--ssot:fmt.tier_price(flagship-business-training:1)-->old<!--/ssot--> USD.</p></div>'
                    "</article></body></html>"
                )
            self.assertTrue(render_file(faq_path, self.data, env, check_only=False))
            with open(faq_path, encoding="utf-8") as f:
                rendered = f.read()
            self.assertIn('"$1,000 USD."', rendered)
            self.assertNotIn("<!--ssot:", rendered.split("</script>")[0])
            self.assertFalse(render_file(faq_path, self.data, env, check_only=True))

    def test_acceptance_invariants(self):
        for oid, off in self.data.offerings.items():
            self.assertEqual(off["cohort_capacity"]["included_seats"], 10, f"{oid}: included_seats must be 10")
            self.assertEqual(off["cohort_capacity"]["max_seats"], 20, f"{oid}: max_seats must be 20")
            self.assertEqual(len(off["payment_rules"]["milestone_schedule"]), 10, f"{oid}: expected 10 milestones")
        tier1 = self.data.tiers["1"]
        self.assertNotIn("China", tier1.get("examples", []))
        self.assertTrue(self.data.raw["tiers"].get("precedence_rule"))

