from mixins._common import *

class TestHTMLUISuiteMixin22:
    def test_21_pricing_calculator_dom_contract(self):
        """Verifies training-pricing.html contains all required interactive pricing calculator and payment schedule DOM IDs."""
        soup = self.soups["training-pricing.html"]
        required_ids = [
            "calc-package",
            "calc-tier-badge",
            "calc-participants",
            "calc-display-price",
            "calc-base-value",
            "calc-scope-val",
            "calc-cohort-val",
            "calc-applied-tier",
            "calc-adjustment-val",
            "calc-cta-btn",
            "services-checkbox-grid",
            "payment-schedule-widget",
            "sched-tier-select",
            "sched-eng-select",
            "sched-milestones-body",
            "sched-total-display",
            "sched-upfront-display",
        ]
        missing = [el_id for el_id in required_ids if not soup.find(id=el_id)]
        self.assertEqual(missing, [], f"training-pricing.html missing calculator/schedule DOM IDs: {missing}")

