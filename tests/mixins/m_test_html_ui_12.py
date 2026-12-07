from mixins._common import *

class TestHTMLUISuiteMixin12:
    def test_10_single_h1_and_image_alt_accessibility(self):
        """Verifies every page has exactly one <h1> and every <img> has a non-empty src and alt attribute."""
        failures = []
        for rel, soup in self.soups.items():
            h1s = soup.find_all("h1")
            if len(h1s) != 1:
                failures.append(f"{rel}: expected 1 <h1>, found {len(h1s)}")
            for img in soup.find_all("img"):
                src = (img.get("src") or "").strip()
                if not src:
                    failures.append(f"{rel}: <img> missing src")
                if img.get("alt") is None:
                    failures.append(f"{rel}: <img> missing alt attribute (src={src})")
        self.assertEqual(failures, [], "Accessibility/Media failures:\n" + "\n".join(failures[:15]))

