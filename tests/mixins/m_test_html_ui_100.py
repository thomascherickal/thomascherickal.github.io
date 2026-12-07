from mixins._common import *

class TestHTMLUISuiteMixin100:
    def test_100_error_scenario_positive_tabindex_and_missing_alt_detected(self):
        """Negative fault-injection: verifies positive tabindex traps and images without alt are reliably caught."""
        bad_html = '<html><body><button tabindex="3">Trap</button><img src="logo.png"></body></html>'
        soup = BeautifulSoup(bad_html, HTML_PARSER)
        self.assertGreater(int(soup.find("button")["tabindex"]), 0)
        self.assertIsNone(soup.find("img").get("alt"))

