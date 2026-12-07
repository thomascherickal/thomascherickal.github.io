from mixins._common import *

class TestHTMLUISuiteMixin106:
    def test_106_images_have_dimensions_and_loading_policy(self):
        """CWV/CLS: verifies every <img> tag declares explicit width, height, and loading attributes."""
        issues = []
        for rel, soup in self.soups.items():
            if rel in ("404.html", "mermaid.html"):
                continue
            for img in soup.find_all("img"):
                src = img.get("src") or ""
                if not img.get("width") or not img.get("height"):
                    issues.append(f"{rel}: img missing width/height ({src})")
                if not img.get("loading"):
                    issues.append(f"{rel}: img missing loading attr ({src})")
        self.assertEqual(issues, [], "Image CWV issues:\n" + "\n".join(issues[:20]))

