#!/usr/bin/env python3
"""Mermaid diagram syntax and orientation audit across all HTML files."""

import glob
import os
import re
import unittest
from pathlib import Path
from bs4 import BeautifulSoup, builder_registry

HTML_PARSER = "lxml" if builder_registry.lookup("lxml") is not None else "html.parser"
REPO_DIR = Path(__file__).resolve().parent.parent


class TestMermaidAudit(unittest.TestCase):
    def test_all_mermaid_diagrams_valid_and_vertical(self):
        """Verifies every Mermaid diagram across all HTML files is non-empty, vertical, and syntactically balanced."""
        total = 0
        errors = []
        for path_str in sorted(glob.glob(str(REPO_DIR / "**" / "*.html"), recursive=True)):
            rel = os.path.relpath(path_str, REPO_DIR)
            if any(part in rel.split(os.sep) for part in ("node_modules", ".git", "templates")):
                continue
            soup = BeautifulSoup(Path(path_str).read_text(encoding="utf-8"), HTML_PARSER)
            for idx, el in enumerate(soup.select("div.mermaid, pre.mermaid"), 1):
                total += 1
                txt = el.get_text().strip()
                if not txt:
                    errors.append(f"{rel} #{idx}: empty mermaid block")
                    continue
                lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                if re.match(r"^(?:graph|flowchart)\s+(?:LR|RL)\b", lines[0], re.I):
                    errors.append(f"{rel} #{idx}: horizontal orientation ({lines[0]})")
                if txt.count('"') % 2 != 0:
                    errors.append(f"{rel} #{idx}: unbalanced double quotes")
                if not lines[0].lower().startswith("sequencediagram"):
                    subs = sum(1 for ln in lines if ln.lower().startswith("subgraph "))
                    ends = sum(1 for ln in lines if ln.lower() == "end")
                    if subs != ends:
                        errors.append(f"{rel} #{idx}: subgraph/end mismatch ({subs} vs {ends})")
                else:
                    for ln in lines[1:]:
                        if ";" in ln:
                            errors.append(f"{rel} #{idx}: semicolon in sequenceDiagram ({ln[:60]})")
        self.assertGreaterEqual(total, 100, f"Expected >= 100 Mermaid diagrams, found {total}")
        self.assertEqual(errors, [], "Mermaid audit errors:\n" + "\n".join(errors))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
