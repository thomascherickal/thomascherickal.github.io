from mixins._common import *

class TestHTMLUISuiteMixin53:
    def test_52_unique_canonical_urls_match_file_paths_all_pages(self):
        """Verifies every HTML page has a unique https://thedigitalfuturist.com/ canonical URL matching its path."""
        seen = {}
        failures = []
        for rel, soup in self.soups.items():
            canon = soup.find("link", attrs={"rel": "canonical"})
            href = (canon.get("href") or "").strip() if canon else ""
            if not href.startswith("https://thedigitalfuturist.com/"):
                failures.append(f"{rel}: non-canonical domain '{href}'")
            elif rel != "index.html" and not href.endswith(rel):
                failures.append(f"{rel}: canonical mismatch '{href}'")
            if href in seen:
                failures.append(f"{rel}: duplicate canonical '{href}' also used by {seen[href]}")
            seen[href] = rel
        self.assertEqual(failures, [], "Canonical URL failures:\n" + "\n".join(failures[:15]))

