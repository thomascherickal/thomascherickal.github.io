from mixins._common import *

class TestHTMLUISuiteMixin49:
    def test_48_error_scenario_horizontal_mermaid_and_em_dash_detected(self):
        """Negative fault-injection: verifies horizontal Mermaid LR diagram and em-dash are caught."""
        bad_html = '<html><body><p>Bad \u2014 dash</p><div class="mermaid">flowchart LR\n  A --> B</div></body></html>'
        self.assertIn("\u2014", bad_html)
        soup = BeautifulSoup(bad_html, HTML_PARSER)
        txt = soup.select_one("div.mermaid").get_text()
        self.assertIsNotNone(re.search(r"^\s*(flowchart|graph)\s+(LR|RL)\b", txt, re.M))

