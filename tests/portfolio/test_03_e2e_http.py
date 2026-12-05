#!/usr/bin/env python3
"""Type 3 - End-to-End (E2E) Live HTTP Tests: Serve repo locally and verify HTTP 200 across all portfolio routes & assets."""

import functools
import http.server
import re
import threading
import unittest
import urllib.request
from urllib.parse import quote, urljoin
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from helpers import REPO_DIR, PORTFOLIO_DIR, all_portfolio_html, parse_soup


class QuietHTTPHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # pragma: no cover
        pass


class TestPortfolioE2EHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        handler = functools.partial(QuietHTTPHandler, directory=str(REPO_DIR))
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _status(self, path: str) -> int:
        url = urljoin(self.base, quote(path, safe="/:?=&#"))
        req = urllib.request.Request(url, method="HEAD")
        with self.opener.open(req) as resp:
            return resp.status

    def test_all_18_portfolio_html_routes_and_home_return_200(self):
        """Verifies /, /portfolio/, all 7 case studies, and all 10 interactive demo routes return HTTP 200."""
        self.assertEqual(self._status("/"), 200)
        self.assertEqual(self._status("/portfolio/"), 200)
        for p in all_portfolio_html():
            rel = "/" + p.relative_to(REPO_DIR).as_posix()
            self.assertEqual(self._status(rel), 200, f"Non-200 HTTP status on {rel}")

    def test_all_portfolio_css_js_images_license_and_demos_return_200(self):
        """Verifies every local CSS, JS, image, icon, download, license, and demo URL returns HTTP 200 (0 404s)."""
        urls = {"/portfolio/LICENSE"}
        pf_soup = parse_soup(PORTFOLIO_DIR / "index.html")
        for tag in pf_soup.find_all(["link", "script", "img", "a"]):
            for attr in ("href", "src", "data-dark-src", "data-light-src"):
                v = tag.get(attr)
                if v and not v.startswith(("http://", "https://", "mailto:", "#", "data:")):
                    urls.add(urljoin("/portfolio/", v.split("#")[0]))
        pjs = re.sub(r"/\*[\s\S]*?\*/", "", (PORTFOLIO_DIR / "data" / "projects.js").read_text(encoding="utf-8"))
        for m in re.findall(r'(?:src|lightSrc|icon|download):\s*"([^"]+)"', pjs):
            if not m.startswith(("http://", "https://")):
                urls.add(urljoin("/portfolio/", m))
        failures = [u for u in sorted(urls) if self._status(u) != 200]
        self.assertEqual(failures, [], f"HTTP 404/non-200 assets: {failures}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
