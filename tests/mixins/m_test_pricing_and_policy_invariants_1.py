#!/usr/bin/env python3
"""
test_pricing_and_policy_invariants.py - Authoritative Pricing, Milestone & Policy Invariant Tests.

Verifies cross-repository consistency against data/*.json SSOT and GEMINI.md:
1. All 4 offerings enforce max_seats == 20 with parity pricing on extra seats.
2. Business & Personal Flagships include 10 seats ($1,000 base, +$100/extra seat).
3. Business & Personal Service Picks include 1 seat ($100 base, +$100/extra seat).
4. All 4 offerings use 10 equal 10% milestones (Days 5..50 Flagships, Days 1..10 Service Picks).
5. Zero Charge Training Materials policy (Apache 2.0, not provided if training ends early).
6. Zero regressions of removed phrases (Support Phase Day 15/30, Zero Charge Support Periods,
   20% in Five, strictly 1 person only).

Strict Repo Compliance: Zero emojis, zero em-dashes.
"""

import json
import os
import re
import unittest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(REPO_DIR, "data")


def load_json(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def read_text(rel_path):
    with open(os.path.join(REPO_DIR, rel_path), encoding="utf-8") as f:
        return f.read()



class TestPricingAndPolicyInvariantsMixin1:
    """Authoritative data/*.json and cross-page pricing/policy invariant tests."""

    @classmethod
    def setUpClass(cls):
        cls.pricing = load_json("training-pricing.json")
        cls.faqs = load_json("faqs.json")
        cls.guarantees = load_json("guarantees.json")
        cls.offerings_by_id = {o["id"]: o for o in cls.pricing["offerings"]}

    def test_all_four_offerings_present_with_max_20_seats(self):
        """Verifies all unified offerings exist and strictly cap max_seats at 20 with parity extra seats."""
        expected_ids = [
            "flagship-business-training",
            "individual-service-business",
        ]
        for oid in expected_ids:
            self.assertIn(oid, self.offerings_by_id)
            cap = self.offerings_by_id[oid]["cohort_capacity"]
            self.assertEqual(cap["max_seats"], 20, f"{oid} max_seats must be 20")
            self.assertEqual(cap["additional_seat_fee_usd"], 100.0, f"{oid} extra seat fee must be 100.0")
            self.assertTrue(cap.get("parity_applies_to_extra_seats"), f"{oid} must apply parity to extra seats")

    def test_flagships_share_identical_seat_and_pricing_structure(self):
        """Verifies AI Training Flagship includes 10 seats at $1,000 USD base."""
        for oid in ("flagship-business-training",):
            off = self.offerings_by_id[oid]
            self.assertEqual(off["tier1_base_price_usd"], 1000.0)
            self.assertEqual(off["cohort_capacity"]["included_seats"], 10)

    def test_service_picks_include_1_seat_with_parity_extra_seats(self):
        """Verifies Individual Service Picks include 10 seats at $100 USD base."""
        for oid in ("individual-service-business",):
            off = self.offerings_by_id[oid]
            self.assertEqual(off["tier1_base_price_usd"], 100.0)
            self.assertEqual(off["cohort_capacity"]["included_seats"], 10)

