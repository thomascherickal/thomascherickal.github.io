from mixins._common import *

class TestHTMLUISuiteMixin48:
    def test_47_error_scenario_duplicate_dom_ids_and_missing_h1_detected(self):
        """Negative fault-injection: verifies duplicate DOM IDs and missing <h1> are reliably flagged."""
        bad_html = '<html><body><div id="calc-display-price">$1,000</div><div id="calc-display-price">$500</div></body></html>'
        soup = BeautifulSoup(bad_html, HTML_PARSER)
        ids = [el.get("id") for el in soup.find_all(id=True)]
        dups = [k for k, v in Counter(ids).items() if v > 1]
        self.assertEqual(dups, ["calc-display-price"])
        self.assertEqual(len(soup.find_all("h1")), 0)

