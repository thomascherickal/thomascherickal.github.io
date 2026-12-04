#!/usr/bin/env python3
"""
test_python_tools.py - Comprehensive Unit Tests for Python Utility Tools.
Covers build.py, build_components.py, build_md_files.py, md_html_sync.py,
sync_schemas.py, sync_pricing.py, generate_sitemap.py, generate_metrics.py,
generate_favicons.py, generate_og_card.py, sync_og_card.py, delete_page.py,
and run_tests.py.

Strict Repo Compliance:
- Zero emojis.
- Zero em-dashes (spaced hyphens ' - ' or plain hyphens '-' used).
"""

import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from bs4 import BeautifulSoup
from PIL import Image

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON_DIR = os.path.join(REPO_DIR, "python")
EXPERT_DIR = os.path.join(REPO_DIR, "nlp-fuzzy-expert")
import sys
for d in (PYTHON_DIR, EXPERT_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import build
import build_components
import build_md_files
import delete_page
import generate_favicons
import generate_metrics
import generate_og_card
import generate_sitemap
import md_html_sync
import run_tests
import sync_og_card
import sync_schemas



class TestPythonToolsMixin6:
    def test_build_md_files_all_converters_and_main(self):
        """Verifies all converter functions and main() in build_md_files.py."""
        self.assertEqual(build_md_files.clean_text(""), "")
        self.assertEqual(build_md_files.clean_text(" a   b \n\n\n c "), "a b \n\n c")

        # Create synthetic HTML files in temp_dir to exercise all converter branches fast
        sync_out = os.path.join(self.temp_dir, "md-html-sync")
        for sub in ["business-services", "personal-services", "claude-training", "gemini-training"]:
            os.makedirs(os.path.join(self.temp_dir, sub), exist_ok=True)

        with open(os.path.join(self.temp_dir, "articles.html"), "w", encoding="utf-8") as f:
            f.write(
                '<html><body><div class="case-study-card"><h2>Study 1</h2>'
                '<span class="role-chip">AI</span><a class="case-study-cta-left" href="https://example.com">Read</a>'
                '<img class="case-study-cover-img" src="img.png" alt="Alt">'
                '<div class="case-study-meta">2026</div>'
                '<div class="case-study-summary">Executive Summary: Great summary.</div>'
                '<div class="case-study-section-title">The Brief</div><p>Brief text</p>'
                '<div class="case-study-section-title">The Approach</div><ul><li>Step A</li></ul>'
                '<div class="case-study-section-title">What Shipped</div><p>Shipped text</p>'
                '<span class="tech-tag">Python</span></div></body></html>'
            )

        with open(os.path.join(self.temp_dir, "writing.html"), "w", encoding="utf-8") as f:
            f.write(
                '<html><body><div><h3 class="writing-category-title">Cat 1</h3>'
                '<a class="article-card" href="https://example.com"><div class="article-title">Art 1</div>'
                '<span class="meta-pill">5 min</span></a>'
                '<a class="article-card" href="https://example.com/2"><div class="article-title">Art 2</div></a>'
                '</div></body></html>'
            )

        with open(os.path.join(self.temp_dir, "training-pricing.html"), "w", encoding="utf-8") as f:
            f.write(
                '<html><body>'
                '<div class="package-card"><h2>Pkg 1</h2><div>$3000 USD</div>'
                '<div style="border-radius:9999px">Flagship</div><ul><li>Item 1</li></ul>'
                '<a class="btn" href="contact.html">Book</a></div>'
                '<div class="package-card"><h2>Pkg 2</h2></div>'
                '<div class="price-card-faq"><div class="price-card-title">Pick</div>'
                '<div class="price-amount">$300</div><div style="color:var(--text-secondary)">Desc</div></div>'
                '<div class="parity-tier-card"><div class="parity-badge">T1</div>'
                '<div class="parity-title">Tier 1</div><div class="parity-subtitle">Sub</div>'
                '<div class="parity-rate-val">$3000</div><div class="parity-rate-sub">100%</div>'
                '<div class="parity-desc">Desc</div></div>'
                '</body></html>'
            )

        with open(os.path.join(self.temp_dir, "expertise.html"), "w", encoding="utf-8") as f:
            f.write(
                '<html><body><div class="role-card"><h3>Role 1</h3><p class="role-card-desc">Desc</p>'
                '<ul><li>Item</li></ul><span class="tech-tag">Rust</span></div>'
                '<div class="tech-category"><h3>Group 1</h3><span class="tech-tag">PyTorch</span></div>'
                '</body></html>'
            )

        with open(os.path.join(self.temp_dir, "faqs.html"), "w", encoding="utf-8") as f:
            f.write(
                '<html><body><div class="faq-card"><div class="faq-num">01</div>'
                '<span class="faq-category-badge">General</span><h2>Q1?</h2>'
                '<div class="faq-answer"><p>Ans 1</p><ul><li>Point</li></ul></div></div>'
                '<div class="faq-card"><h3>Q2?</h3><p class="faq-answer">Simple ans</p></div>'
                '</body></html>'
            )

        with open(os.path.join(self.temp_dir, "contact.html"), "w", encoding="utf-8") as f:
            f.write("<html><body>Contact</body></html>")
        with open(os.path.join(self.temp_dir, "404.html"), "w", encoding="utf-8") as f:
            f.write("<html><body>404</body></html>")

        with open(os.path.join(self.temp_dir, "all-business-services.html"), "w", encoding="utf-8") as f:
            f.write(
                '<html><body><main><h1>All Business Services</h1>'
                '<p class="eyebrow">Eyebrow</p><p class="hero-sub">Sub</p>'
                '<a class="skip-link">Skip</a><script>ignore</script>'
                '<h2>Sec 2</h2><h3>Sec 3</h3><h4>Sec 4</h4><p>Para</p>'
                '<ul><li>Bullet</li></ul><ol><li>Num</li></ol>'
                '<pre><code>print(1)</code></pre>'
                '<table><tr><th>H</th></tr><tr><td>V</td></tr></table>'
                '<a class="home-nav-card" href="s.html"><h3>Card</h3><p>Desc</p><span class="role-chip">Tag</span></a>'
                '</main></body></html>'
            )

        with open(os.path.join(self.temp_dir, "business-services", "business-service-test.html"), "w", encoding="utf-8") as f:
            f.write(
                '<html><body><main><h1>Service Test</h1>'
                '<p class="service-hero-badge">Badge</p><p class="service-hero-sub">Sub</p>'
                '<h2>Ignore Me</h2><h2>1. Overview</h2><p>Overview text</p>'
                '<ul><li>Top<ul><li>Nested UL</li></ul><ol><li>Nested OL</li></ol></li></ul>'
                '<table class="data-table"><tr><th>Col</th></tr><tr><td>Val</td></tr></table>'
                '<h2>2. Next</h2></main></body></html>'
            )

        with open(os.path.join(self.temp_dir, "claude-training", "claude-test.html"), "w", encoding="utf-8") as f:
            f.write(
                '<html><body><header class="hero"><h1>Claude Test</h1><p class="hero-badge">Badge</p><p>Sub</p></header>'
                '<div class="pricing-hero-card"><span class="pricing-val">$300</span><span>Note</span></div>'
                '<main><article class="content-card"><h2>Deep Dive</h2><h3>Subhead</h3><p>Text</p>'
                '<ul><li>U1</li></ul><ol><li>O1</li></ol>'
                '<div class="code-window"><div class="code-bar"><span>app.py</span></div><code>x = 1</code></div>'
                '<div class="table-container"><table><tr><th>A</th></tr><tr><td>B</td></tr></table></div>'
                '<div class="step-grid"><div class="step-card"><div class="step-num">01</div>'
                '<div class="step-title">T</div><div class="step-desc">D</div></div></div>'
                '<table><tr><th>X</th></tr><tr><td>Y</td></tr></table>'
                '</article></main></body></html>'
            )

        with patch("sys.stdout", new_callable=io.StringIO):
            build_md_files.main(repo_dir=self.temp_dir, sync_dir=sync_out)

        self.assertTrue(os.path.exists(os.path.join(sync_out, "articles.md")))
        self.assertTrue(os.path.exists(os.path.join(sync_out, "writing.md")))
        self.assertTrue(os.path.exists(os.path.join(sync_out, "training-pricing.md")))
        self.assertTrue(os.path.exists(os.path.join(sync_out, "expertise.md")))
        self.assertTrue(os.path.exists(os.path.join(sync_out, "faqs.md")))
        self.assertTrue(os.path.exists(os.path.join(sync_out, "all-business-services.md")))
        self.assertTrue(os.path.exists(os.path.join(sync_out, "business-services", "business-service-test.md")))
        self.assertTrue(os.path.exists(os.path.join(sync_out, "claude-training", "claude-test.md")))

        # Empty table check
        empty_soup = BeautifulSoup("<table></table>", "html.parser")
        self.assertEqual(build_md_files.html_table_to_md(empty_soup.find("table")), "")

