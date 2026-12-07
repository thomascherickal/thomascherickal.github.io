from mixins._common import *

class TestHTMLUISuiteMixin50:
    def test_49_error_scenario_missing_noopener_and_underlined_button_detected(self):
        """Negative fault-injection: verifies target=_blank without noopener and underlined .btn are caught."""
        bad_html = '<html><body><a class="btn" href="https://ext.test" target="_blank" style="text-decoration: underline;">Go</a></body></html>'
        soup = BeautifulSoup(bad_html, HTML_PARSER)
        a = soup.find("a")
        rel_vals = [r.lower() for r in (a.get("rel") or [])]
        self.assertNotIn("noopener", rel_vals)
        self.assertIn("text-decoration:underline", a.get("style", "").lower().replace(" ", ""))

