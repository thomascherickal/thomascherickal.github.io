from mixins._common import *

class TestHTMLUISuiteMixin25:
    def test_24_guarantees_mermaid_ui_and_trust_table(self):
        """Verifies guarantees.html trust comparison table and updated Mermaid diagrams."""
        soup = self.soups["guarantees.html"]
        tables = soup.select("table.data-table")
        self.assertGreaterEqual(len(tables), 1, "guarantees.html must render the agency comparison table")

        diagrams = soup.select("div.mermaid")
        self.assertGreaterEqual(len(diagrams), 2, "guarantees.html must have at least 2 Mermaid diagrams")
        combined = "\n".join(d.get_text() for d in diagrams)
        self.assertIn("10%", combined)
        self.assertNotIn("Paid after 15 & 30 Days", combined)

