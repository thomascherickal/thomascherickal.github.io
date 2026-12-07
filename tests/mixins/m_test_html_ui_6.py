from mixins._common import *

class TestHTMLUISuiteMixin6:
    def test_04_open_graph_meta_cards_on_core_pages(self):
        """Verifies core pages include Open Graph og:title, og:description, and og:url metadata."""
        core = ["index.html", "training-pricing.html", "guarantees.html", "faqs.html", "contact.html"]
        failures = []
        for rel in core:
            soup = self.soups[rel]
            for prop in ("og:title", "og:description", "og:url"):
                tag = soup.find("meta", attrs={"property": prop})
                if not tag or not (tag.get("content") or "").strip():
                    failures.append(f"{rel}: missing {prop}")
        self.assertEqual(failures, [], "Open Graph failures:\n" + "\n".join(failures))

