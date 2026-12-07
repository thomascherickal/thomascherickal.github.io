from mixins._common import *

class TestHTMLUISuiteMixin64:
    def test_63_zero_positive_tabindex_keyboard_traps_sitewide(self):
        """Verifies no element across any HTML page sets tabindex > 0 (which disrupts keyboard tab order)."""
        failures = []
        for rel, soup in self.soups.items():
            for el in soup.find_all(attrs={"tabindex": True}):
                try:
                    if int(el["tabindex"]) > 0:
                        failures.append(f"{rel}: positive tabindex={el['tabindex']} on <{el.name}>")
                except ValueError:
                    failures.append(f"{rel}: non-integer tabindex='{el['tabindex']}' on <{el.name}>")
        self.assertEqual(failures, [], "Keyboard tabindex violations:\n" + "\n".join(failures[:15]))

