from mixins._common import *

class TestHTMLUISuiteMixin16:
    def test_14_data_tables_have_headers_and_body_rows(self):
        """Verifies pricing and guarantees data tables have valid <thead> and <tbody> structure."""
        for rel in ("training-pricing.html", "guarantees.html"):
            tables = self.soups[rel].find_all("table")
            self.assertGreaterEqual(len(tables), 1, f"{rel}: expected at least 1 table")
            for idx, tbl in enumerate(tables):
                self.assertIsNotNone(tbl.find("thead"), f"{rel}: table #{idx+1} missing <thead>")
                self.assertIsNotNone(tbl.find("tbody"), f"{rel}: table #{idx+1} missing <tbody>")

