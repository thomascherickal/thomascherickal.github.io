"""Shared helpers for tests/portfolio/ test suites."""

import glob
import json
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlparse
from bs4 import BeautifulSoup, builder_registry

HTML_PARSER = "lxml" if builder_registry.lookup("lxml") is not None else "html.parser"
REPO_DIR = Path(__file__).resolve().parent.parent.parent
PORTFOLIO_DIR = REPO_DIR / "portfolio"
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001F5FF\U0001F600-\U0001F64F\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF]+"
)
HREF_RE = re.compile(r'href=[\'"]([^\'"]+)[\'"]', re.IGNORECASE)
ID_RE = re.compile(r'\bid=[\'"]([^\'"]+)[\'"]', re.IGNORECASE)
NAME_RE = re.compile(r'\bname=[\'"]([^\'"]+)[\'"]', re.IGNORECASE)


def all_portfolio_html():
    """Returns sorted list of all HTML files under portfolio/ (hub, case studies, demos)."""
    return sorted(Path(p) for p in glob.glob(str(PORTFOLIO_DIR / "**" / "*.html"), recursive=True))


def case_study_html():
    """Returns sorted list of the 7 top-level portfolio case-study HTML pages."""
    return sorted(p for p in PORTFOLIO_DIR.glob("*.html") if p.name != "index.html")


def demo_html():
    """Returns sorted list of all interactive demo HTML pages under portfolio/demos/."""
    return sorted(Path(p) for p in glob.glob(str(PORTFOLIO_DIR / "demos" / "**" / "*.html"), recursive=True))


def parse_soup(path: Path) -> BeautifulSoup:
    return BeautifulSoup(path.read_text(encoding="utf-8"), HTML_PARSER)


def extract_jsonld(path: Path):
    soup = parse_soup(path)
    scripts = soup.find_all("script", type="application/ld+json")
    return [json.loads(s.string) for s in scripts if s.string and s.string.strip()]


def collect_target_ids(filepath: Path) -> set:
    txt = filepath.read_text(encoding="utf-8", errors="ignore")
    ids = set(ID_RE.findall(txt)) | set(NAME_RE.findall(txt))
    if filepath == PORTFOLIO_DIR / "index.html":
        pjs = PORTFOLIO_DIR / "data" / "projects.js"
        if pjs.exists():
            ids.update(re.findall(r'\bid:\s*"([^"]+)"', pjs.read_text(encoding="utf-8")))
    return ids


def check_links_in_file(source: Path, root_dir: Path = REPO_DIR) -> list:
    """Validates all internal hrefs and fragment anchors in one HTML file."""
    errors = []
    txt = source.read_text(encoding="utf-8", errors="ignore")
    for href in HREF_RE.findall(txt):
        clean = href.strip()
        if not clean or clean.startswith(("http://", "https://", "mailto:", "tel:", "javascript:", "data:", "chrome-extension:", "${", "?")):
            continue
        parsed = urlparse(clean)
        path, frag = unquote(parsed.path), unquote(parsed.fragment)
        if "demos" in source.parts and path.startswith("api/"):
            continue
        if not path:
            target = source
        elif path.startswith("/"):
            target = (root_dir / path.lstrip("/")).resolve()
        else:
            target = (source.parent / path).resolve()
        if target.is_dir() and (target / "index.html").is_file():
            target = target / "index.html"
        elif not target.exists():
            errors.append(f"{source.relative_to(root_dir)}: broken link '{href}'")
            continue
        if frag and frag not in collect_target_ids(target):
            errors.append(f"{source.relative_to(root_dir)}: broken anchor '{href}' -> #{frag}")
    return errors
