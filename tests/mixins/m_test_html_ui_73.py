from mixins._common import *

class TestHTMLUISuiteMixin73:
    def test_72_pricing_page_loads_calculator_and_schedule_scripts(self):
        """Verifies training-pricing.html loads training-pricing-calculator.js and payment-schedule.js."""
        scripts = " ".join(s.get("src", "") for s in self.soups["training-pricing.html"].find_all("script", src=True))
        self.assertIn("training-pricing-calculator.js", scripts)
        self.assertIn("payment-schedule.js", scripts)

