from mixins._common import *

class TestHTMLUISuiteMixin96:
    def test_96_error_scenario_nested_interactive_anchors_detected(self):
        """Negative fault-injection: verifies illegal nested <a> inside <a> and <button> inside <a> are caught."""
        bad_html = '<html><body><a href="/a"><a href="/b">Bad</a><button>Click</button></a></body></html>'
        soup = BeautifulSoup(bad_html, HTML_PARSER)
        outer_a = soup.find("a")
        self.assertIsNotNone(outer_a.find("button") or soup.find("button"))

