#!/usr/bin/env python3
"""
Exhaustive Internal Link, Anchor, Picture, Image, and JSON-LD Checker
Parses all HTML files with BeautifulSoup and verifies every internal href,
src, srcset, poster, data-dark-src, data-light-src, inline CSS url(),
meta image/url, JSON-LD URL, and thedigitalfuturist.com URL mapped to local files.
"""

import json
import os
import re
import sys
from urllib.parse import urlparse, unquote
from bs4 import BeautifulSoup

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

URL_ATTRS = (
    "href", "src", "srcset", "poster", "action", "data-src", "data-href",
    "data-dark-src", "data-light-src", "data", "content", "cite", "formaction",
    "manifest", "icon",
)
JSONLD_URL_KEYS = {
    "url", "item", "image", "contentUrl", "logo", "sameAs", "license",
    "codeRepository", "target", "mainEntityOfPage", "downloadUrl",
    "installUrl", "screenshot", "thumbnailUrl",
}
CSS_URL_RE = re.compile(r"url\(\s*['\"]?([^'\")]+)['\"]?\s*\)")
ID_PATTERN = re.compile(r'\bid=[\'"]([^\'"]+)[\'"]', re.IGNORECASE)
NAME_PATTERN = re.compile(r'\bname=[\'"]([^\'"]+)[\'"]', re.IGNORECASE)
SKIP_PREFIXES = (
    "mailto:", "tel:", "javascript:", "data:", "blob:",
    "chrome-extension:", "${",
)


def get_html_files():
    html_files = []
    for root, dirs, files in os.walk(REPO_DIR):
        dirs[:] = [
            d for d in dirs
            if d not in (".git", "node_modules", ".agents", "templates", "failed-tests")
        ]
        for f in files:
            if f.endswith(".html"):
                html_files.append(os.path.join(root, f))
    return sorted(html_files)


def collect_file_targets(filepath):
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception:
        return set()
    ids = set(ID_PATTERN.findall(content))
    ids.update(NAME_PATTERN.findall(content))
    if filepath.endswith(os.path.join("portfolio", "index.html")):
        projects_js = os.path.join(os.path.dirname(filepath), "data", "projects.js")
        if os.path.exists(projects_js):
            with open(projects_js, "r", encoding="utf-8", errors="ignore") as pf:
                ids.update(re.findall(r'\bid:\s*"([^"]+)"', pf.read()))
    return ids


def _walk_jsonld(node, found):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in JSONLD_URL_KEYS:
                vals = v if isinstance(v, list) else [v]
                for x in vals:
                    if isinstance(x, str) and x.startswith(("http://", "https://", "/")):
                        found.append((f"jsonld[{k}]", x))
                    elif isinstance(x, dict):
                        _walk_jsonld(x, found)
            else:
                _walk_jsonld(v, found)
    elif isinstance(node, list):
        for x in node:
            _walk_jsonld(x, found)


def _collect_refs(content):
    refs = []
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup.find_all(True):
        for attr in URL_ATTRS:
            v = tag.get(attr)
            if not v:
                continue
            if attr == "content":
                prop = tag.get("property", "")
                name = tag.get("name", "")
                if tag.name == "meta" and (
                    prop in ("og:image", "og:url", "twitter:image")
                    or name in ("twitter:image",)
                ):
                    refs.append((f"meta[{prop or name}]", v))
                continue
            if attr == "srcset":
                for cand in v.split(","):
                    part = cand.strip().split()
                    if part:
                        refs.append(("srcset", part[0]))
                continue
            if attr == "data" and tag.name != "object":
                continue
            if attr == "icon" and tag.name != "menuitem":
                continue
            refs.append((f"{tag.name}[{attr}]", v if isinstance(v, str) else " ".join(v)))
        style = tag.get("style")
        if style:
            for m in CSS_URL_RE.findall(style):
                refs.append(("style-url", m))
    for st in soup.find_all("style"):
        for m in CSS_URL_RE.findall(st.string or ""):
            refs.append(("style-url", m))
    for sc in soup.find_all("script", type="application/ld+json"):
        try:
            _walk_jsonld(json.loads(sc.string or "{}"), refs)
        except Exception as e:
            refs.append(("jsonld-parse-error", str(e)))
    return refs


def check_links():
    html_files = get_html_files()
    file_ids_cache = {f: collect_file_targets(f) for f in html_files}
    errors = []
    checked_count = 0

    for source_file in html_files:
        try:
            with open(source_file, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:  # pragma: no cover
            continue

        rel_src = os.path.relpath(source_file, REPO_DIR)
        for kind, raw in _collect_refs(content):
            u = raw.strip()
            if not u or u.startswith(SKIP_PREFIXES) or u.startswith("?"):
                continue
            if kind == "jsonld-parse-error":
                errors.append(f"Invalid JSON-LD in {rel_src}: {u}")
                continue
            if any(c in u for c in ("{{", "}}", "' +", "+ '", "`", "+")):
                continue

            parsed = urlparse(u)
            if parsed.scheme in ("http", "https"):
                if parsed.netloc not in ("thedigitalfuturist.com", "www.thedigitalfuturist.com"):
                    continue
                checked_count += 1
                path = unquote(parsed.path) or "/"
                fragment = unquote(parsed.fragment)
                target_file = os.path.normpath(os.path.join(REPO_DIR, path.lstrip("/")))
            elif parsed.scheme:
                continue
            else:
                checked_count += 1
                path = unquote(parsed.path)
                fragment = unquote(parsed.fragment)
                if not path:
                    target_file = source_file
                elif path.startswith("/"):
                    target_file = os.path.normpath(os.path.join(REPO_DIR, path.lstrip("/")))
                else:
                    target_file = os.path.normpath(os.path.join(os.path.dirname(source_file), path))

            if os.path.isdir(target_file) and os.path.exists(os.path.join(target_file, "index.html")):
                target_file = os.path.join(target_file, "index.html")
            elif not os.path.exists(target_file):
                errors.append(
                    f"Broken {kind} in {rel_src}: '{u}' -> Target file {os.path.relpath(target_file, REPO_DIR)} not found"
                )
                continue

            if fragment and target_file.endswith(".html"):
                target_ids = file_ids_cache.get(target_file) or collect_file_targets(target_file)
                if fragment not in target_ids:
                    errors.append(
                        f"Broken anchor in {rel_src}: '{u}' -> ID '#{fragment}' not found in {os.path.relpath(target_file, REPO_DIR)}"
                    )

    print(f"Checked {checked_count} internal links, image/picture refs & site URLs across {len(html_files)} HTML files.")
    if errors:
        print(f"FOUND {len(errors)} BROKEN LINKS/ANCHORS:")
        for err in errors:
            print("  -", err)
        return False
    print("ZERO broken internal links, images, or fragments found! All links verified.")
    return True


if __name__ == "__main__":  # pragma: no cover
    if not check_links():
        sys.exit(1)
