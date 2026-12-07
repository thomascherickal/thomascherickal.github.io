from mixins._common import *

class TestHTMLUISuiteMixin52:
    def test_51_no_duplicate_dom_ids_across_all_pages(self):
        """Verifies zero duplicate DOM element IDs exist across all 85+ standalone HTML pages."""
        failures = []
        for rel, soup in self.soups.items():
            ids = [el.get("id") for el in soup.find_all(id=True) if el.get("id")]
            dups = [k for k, v in Counter(ids).items() if v > 1]
            if dups:
                failures.append(f"{rel}: duplicate IDs {dups}")
        self.assertEqual(failures, [], "Site-wide duplicate DOM IDs:\n" + "\n".join(failures[:15]))

