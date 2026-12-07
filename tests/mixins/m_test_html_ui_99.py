from mixins._common import *

class TestHTMLUISuiteMixin99:
    def test_99_error_scenario_corrupted_template_placeholder_detected(self):
        """Negative fault-injection: verifies unexpanded {{token}} and '$00 upfront' corruptions are caught."""
        bad_html = '<html><body><p>Pay $00 upfront for {{package_name}}</p></body></html>'
        token_re = re.compile(r"(\{\{[^}]+\}\}|\{%[^%]+%\}|\$00\s+upfront)")
        matches = token_re.findall(bad_html)
        self.assertEqual(len(matches), 2)

