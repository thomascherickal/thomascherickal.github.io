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

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_DIR, "data")


def load_json(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def read_text(rel_path):
    with open(os.path.join(REPO_DIR, rel_path), encoding="utf-8") as f:
        return f.read()


from mixins.m_test_pricing_and_policy_invariants_1 import TestPricingAndPolicyInvariantsMixin1
from mixins.m_test_pricing_and_policy_invariants_2 import TestPricingAndPolicyInvariantsMixin2
from mixins.m_test_pricing_and_policy_invariants_3 import TestPricingAndPolicyInvariantsMixin3


class TestPricingAndPolicyInvariants(TestPricingAndPolicyInvariantsMixin1, TestPricingAndPolicyInvariantsMixin2, TestPricingAndPolicyInvariantsMixin3, unittest.TestCase):
    """Combined test suite."""
