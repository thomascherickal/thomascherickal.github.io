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



class TestPythonToolsMixin3:
    def test_sync_schemas_full_lifecycle(self):
        """Verifies sync_schemas filename mapping, extraction, sync, check_only, and main CLI."""
        schema_dir = Path(self.temp_dir) / "schema"
        schema_dir.mkdir(parents=True, exist_ok=True)
        (schema_dir / "service-custom-schema.json").write_text("{}", encoding="utf-8")
        (schema_dir / "custom-doc.json").write_text("{}", encoding="utf-8")

        with patch.object(sync_schemas, "SCHEMA_DIR", schema_dir):
            self.assertEqual(sync_schemas.get_target_schema_filename("index.html"), "home-schema.json")
            self.assertEqual(sync_schemas.get_target_schema_filename("service-custom.html"), "service-custom-schema.json")
            self.assertEqual(sync_schemas.get_target_schema_filename("service-new.html"), "service-new.json")
            self.assertEqual(sync_schemas.get_target_schema_filename("custom-doc.html"), "custom-doc.json")
            self.assertEqual(sync_schemas.get_target_schema_filename("other.html"), "other-schema.json")

        # Create sample HTML pages in temp repo
        repo_path = Path(self.temp_dir)
        valid_html = repo_path / "index.html"
        valid_html.write_text(
            '<html><head><script type="application/ld+json">{"@type": "WebPage", "name": "Home"}</script></head></html>',
            encoding="utf-8"
        )
        invalid_html = repo_path / "bad.html"
        invalid_html.write_text(
            '<html><head><script type="application/ld+json">{bad json</script></head></html>',
            encoding="utf-8"
        )
        no_schema_html = repo_path / "noschema.html"
        no_schema_html.write_text('<html><body>No schema</body></html>', encoding="utf-8")

        new_schema_dir = repo_path / "new_schema"
        with patch.object(sync_schemas, "REPO_DIR", repo_path), \
             patch.object(sync_schemas, "SCHEMA_DIR", new_schema_dir), \
             patch("sys.stdout", new_callable=io.StringIO):
            # Missing schema_dir in check_only mode
            res_missing = sync_schemas.sync_html_to_schemas(check_only=True)
            self.assertEqual(res_missing["errors"], 1)

            # Create schemas
            res_create = sync_schemas.sync_html_to_schemas(check_only=False, verbose=True)
            self.assertEqual(res_create["created"], 1)

            # Unchanged pass
            res_unchanged = sync_schemas.sync_html_to_schemas(check_only=False, verbose=True)
            self.assertEqual(res_unchanged["unchanged"], 1)

            # Modify schema to trigger drift / update
            (new_schema_dir / "home-schema.json").write_text('{"@type": "Old"}\n', encoding="utf-8")
            res_drift = sync_schemas.sync_html_to_schemas(check_only=True, verbose=True)
            self.assertEqual(res_drift["updated"], 1)

            res_update = sync_schemas.sync_html_to_schemas(check_only=False)
            self.assertEqual(res_update["updated"], 1)

            # Test main() exit codes
            with patch("sys.argv", ["sync_schemas.py", "--check", "-v"]):
                with self.assertRaises(SystemExit) as cm:
                    sync_schemas.main()
                self.assertEqual(cm.exception.code, 0)

