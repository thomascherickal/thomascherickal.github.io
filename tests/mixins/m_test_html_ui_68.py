from mixins._common import *

class TestHTMLUISuiteMixin68:
    def test_67_all_local_image_assets_exist_on_disk(self):
        """Verifies every local <img src=...> across all 85+ HTML pages resolves to an existing image file."""
        failures = []
        for rel, soup in self.soups.items():
            page_dir = os.path.dirname(os.path.join(REPO_DIR, rel))
            for img in soup.find_all("img", src=True):
                src = img["src"].strip()
                if not src.startswith(("http://", "https://", "//", "data:")):
                    clean = src.split("?")[0].split("#")[0]
                    if not os.path.exists(os.path.normpath(os.path.join(page_dir, clean))):
                        failures.append(f"{rel}: missing local image '{src}'")
        self.assertEqual(failures, [], "Missing local image assets:\n" + "\n".join(failures[:15]))

