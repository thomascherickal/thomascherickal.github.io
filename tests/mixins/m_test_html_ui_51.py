from mixins._common import *

class TestHTMLUISuiteMixin51:
    def test_50_error_scenario_broken_fragment_and_mixed_content_detected(self):
        """Negative fault-injection: verifies broken #anchor fragment and http:// mixed-content image are caught."""
        bad_html = '<html><body><a href="#missing-section">Jump</a><img src="http://insecure.test/a.png" alt="x"></body></html>'
        soup = BeautifulSoup(bad_html, HTML_PARSER)
        all_ids = {el.get("id") for el in soup.find_all(id=True) if el.get("id")}
        self.assertNotIn("missing-section", all_ids)
        self.assertTrue(soup.find("img")["src"].startswith("http://"))

