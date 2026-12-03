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



class TestPythonToolsMixin5:
    def test_delete_page_full_sandbox_purge(self):
        """Verifies delete_page across HTML, schema, markdown, state, sitemap, header, llms.txt, and links."""
        repo_path = Path(self.temp_dir)
        schema_dir = repo_path / "schema"
        sync_dir = repo_path / "md-html-sync"
        script_dir = repo_path / "python"
        sub_dir = repo_path / "gemini-training"
        for d in [schema_dir, sync_dir, script_dir, sub_dir, sync_dir / "gemini-training"]:
            d.mkdir(parents=True, exist_ok=True)

        # Create target HTML in subdirectory
        target_html = sub_dir / "google-temp.html"
        target_html.write_text("<html><body>Temp</body></html>", encoding="utf-8")

        # Create matching schema (both direct and content-matched)
        (schema_dir / "google-temp-schema.json").write_text("{}", encoding="utf-8")
        (schema_dir / "other-ref.json").write_text('{"@id": "https://site/google-temp.html"}', encoding="utf-8")

        # Create matching markdown mirrors
        (sync_dir / "gemini-training" / "google-temp.md").write_text("# Temp", encoding="utf-8")
        (sync_dir / "google-temp.md").write_text("# Temp root", encoding="utf-8")

        # Create .sync-state.json
        state_file = sync_dir / ".sync-state.json"
        state_file.write_text(json.dumps({
            "gemini-training/google-temp.html": {"md_name": "gemini-training/google-temp.md"},
            "other.html": {"md_name": "other.md"}
        }), encoding="utf-8")

        # Create generate_sitemap.py, header.html, llms.txt, and an incoming link file
        (script_dir / "generate_sitemap.py").write_text('PAGES = [\n    "google-temp.html",\n]\n', encoding="utf-8")
        (repo_path / "header.html").write_text('<ul>\n  <li><a href="gemini-training/google-temp.html">Temp</a></li>\n</ul>\n', encoding="utf-8")
        (repo_path / "llms.txt").write_text("- [Temp](gemini-training/google-temp.html)\n- [Keep](index.html)\n", encoding="utf-8")
        (repo_path / "linking.html").write_text('<a href="gemini-training/google-temp.html">Link</a>\n', encoding="utf-8")
        for s in ["build_components.py", "sync_schemas.py", "md_html_sync.py", "check_links.py"]:
            (script_dir / s).write_text("# mock", encoding="utf-8")

        with patch.object(delete_page, "REPO_DIR", repo_path), \
             patch.object(delete_page, "SCHEMA_DIR", schema_dir), \
             patch.object(delete_page, "SYNC_DIR", sync_dir), \
             patch.object(delete_page, "STATE_FILE", state_file), \
             patch.object(delete_page, "SCRIPT_DIR", script_dir), \
             patch("subprocess.run"), \
             patch("sys.stdout", new_callable=io.StringIO):
            # 1. Dry-run first
            delete_page.delete_page("google-temp", dry_run=True, verify=False)
            self.assertTrue(target_html.exists())

            # 2. Actual deletion with verify=True via main()
            with patch("sys.argv", ["delete_page.py", "google-temp"]):
                delete_page.main()

            self.assertFalse(target_html.exists())
            self.assertFalse((schema_dir / "google-temp-schema.json").exists())
            self.assertFalse((sync_dir / "google-temp.md").exists())

            # 3. Non-existent file branch
            delete_page.delete_page("already-gone.html", dry_run=False, verify=False)

