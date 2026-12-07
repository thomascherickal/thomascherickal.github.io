from mixins._common import *

class TestHTMLUISuiteMixin47:
    def test_46_error_scenario_malformed_json_ld_is_detected(self):
        """Negative fault-injection: verifies malformed JSON-LD raises JSONDecodeError as expected."""
        bad_html = '<html><head><script type="application/ld+json">{"@context": "https://schema.org", bad}</script></head></html>'
        soup = BeautifulSoup(bad_html, HTML_PARSER)
        sc = soup.find("script", attrs={"type": "application/ld+json"})
        with self.assertRaises(json.JSONDecodeError):
            json.loads(sc.string)

