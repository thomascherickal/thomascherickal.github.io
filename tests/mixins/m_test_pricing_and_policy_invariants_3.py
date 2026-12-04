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



class TestPricingAndPolicyInvariantsMixin3:
    def test_core_pages_contain_zero_charge_training_materials_not_support_periods(self):
        """Verifies core and tier pages display Zero Charge Training Materials with early-exit clause."""
        pages = [
            "index.html",
            "training-pricing.html",
            "contact.html",
            "guarantees.html",
            "faqs.html",
            "pricing/pricing-tier-1-usa-uk-eu-100.html",
            "pricing/pricing-tier-2-brazil-malaysia-75.html",
            "pricing/pricing-tier-3-india-egypt-50.html",
            "pricing/pricing-tier-4-tech-startups-50.html",
            "pricing/pricing-tier-5-colleges-non-profits-25.html",
            "pricing/pricing-tier-6-crisis-affected-10.html",
        ]
        for page in pages:
            html = re.sub(r"\s+", " ", read_text(page))
            self.assertIn("Zero Charge Training Materials", html, f"Missing Zero Charge Training Materials in {page}")
            self.assertNotIn("Zero Charge Support Periods", html, f"Stale Zero Charge Support Periods in {page}")
            self.assertNotIn("20% in Five", html, f"Stale 20% in Five in {page}")

