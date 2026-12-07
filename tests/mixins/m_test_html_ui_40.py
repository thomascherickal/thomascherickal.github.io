from mixins._common import *

class TestHTMLUISuiteMixin40:
    def test_39_zero_invalid_nested_interactive_elements(self):
        """Catches illegal interactive nesting (<a> inside <a>, or <button> inside <a>) that breaks clicks."""
        failures = []
        for rel, soup in self.soups.items():
            for a in soup.find_all("a"):
                if a.find("a") is not None:
                    failures.append(f"{rel}: illegal nested <a> inside <a>")
                if a.find("button") is not None:
                    failures.append(f"{rel}: illegal nested <button> inside <a>")
        self.assertEqual(failures, [], "Invalid interactive element nesting:\n" + "\n".join(failures[:15]))

