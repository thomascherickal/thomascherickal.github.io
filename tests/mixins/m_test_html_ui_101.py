from mixins._common import *

class TestHTMLUISuiteMixin101:
    def test_101_back_to_top_button_and_target_on_every_page(self):
        """Verifies every single HTML page has id='top', a valid <a id='backTop' class='back-top' href='#top'>, and components.js."""
        failures = []
        for rel, soup in self.soups.items():
            if not soup.find(id="top"):
                failures.append(f"{rel}: missing id='top' target")
            btns = soup.select("a.back-top, a#backTop")
            if len(btns) != 1:
                failures.append(f"{rel}: expected exactly 1 back-to-top button, found {len(btns)}")
            else:
                btn = btns[0]
                if btn.get("href") != "#top":
                    failures.append(f"{rel}: back-to-top href must be '#top', got {btn.get('href')!r}")
                if not (btn.get("aria-label") or "").strip():
                    failures.append(f"{rel}: back-to-top button missing aria-label")
            if not any("components.js" in (s.get("src") or "") for s in soup.find_all("script", src=True)):
                failures.append(f"{rel}: missing components.js for back-to-top scroll behavior")
        with open(os.path.join(REPO_DIR, "components.js"), encoding="utf-8") as f:
            comp_js = f.read()
        self.assertIn("initBackToTop", comp_js, "components.js missing initBackToTop()")
        self.assertEqual(failures, [], "Back-to-top failures:\n" + "\n".join(failures[:20]))

