from mixins._common import *

class TestHTMLUISuiteMixin13:
    def test_11_buttons_never_underlined_and_accessible(self):
        """Verifies no .btn element has inline text-decoration:underline and all buttons have accessible labels."""
        failures = []
        for rel, soup in self.soups.items():
            for btn in soup.select("button, a.btn"):
                style = (btn.get("style") or "").lower().replace(" ", "")
                if "text-decoration:underline" in style:
                    failures.append(f"{rel}: button has inline underline style")
                label = btn.get_text(strip=True) or btn.get("aria-label") or btn.get("title")
                if not label:
                    failures.append(f"{rel}: button missing accessible label ({str(btn)[:80]})")
        self.assertEqual(failures, [], "Button UI failures:\n" + "\n".join(failures[:15]))

