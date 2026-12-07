from mixins._common import *

class TestHTMLUISuiteMixin98:
    def test_98_error_scenario_numbered_guide_heading_detected(self):
        """Negative fault-injection: verifies numbered <h2> headings like '1. Overview' are reliably flagged."""
        bad_html = '<html><body><h2>1. Architecture Overview</h2><h3>02) Deployment</h3></body></html>'
        soup = BeautifulSoup(bad_html, HTML_PARSER)
        numbered = [h.get_text(strip=True) for h in soup.find_all(["h2", "h3"]) if re.match(r"^\d+[\.\)]\s+", h.get_text(strip=True))]
        self.assertEqual(len(numbered), 2)

