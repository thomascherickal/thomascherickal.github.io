from mixins._common import *

class TestHTMLUISuiteMixin66:
    def test_65_all_html_tables_have_valid_row_and_cell_structure(self):
        """Verifies every <table> across all 85+ pages contains rows (<tr>) and data/header cells."""
        failures = []
        for rel, soup in self.soups.items():
            for idx, tbl in enumerate(soup.find_all("table")):
                rows = tbl.find_all("tr")
                cells = tbl.find_all(["th", "td"])
                if not rows or not cells:
                    failures.append(f"{rel}: table #{idx+1} missing rows or cells")
        self.assertEqual(failures, [], "Table DOM structure failures:\n" + "\n".join(failures[:15]))

