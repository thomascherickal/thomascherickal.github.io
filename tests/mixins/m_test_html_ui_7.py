from mixins._common import *

class TestHTMLUISuiteMixin7:
    def test_05_no_duplicate_dom_ids_on_core_interactive_pages(self):
        """Verifies interactive core pages have zero duplicate DOM element IDs."""
        interactive = [
            "index.html",
            "training-pricing.html",
            "guarantees.html",
            "faqs.html",
            "contact.html",
            "all-business-services.html",
        ]
        failures = []
        for rel in interactive:
            soup = self.soups[rel]
            ids = [el.get("id") for el in soup.find_all(id=True) if el.get("id")]
            dups = [k for k, v in Counter(ids).items() if v > 1]
            if dups:
                failures.append(f"{rel}: duplicate IDs {dups}")
        self.assertEqual(failures, [], "Duplicate DOM IDs:\n" + "\n".join(failures))

