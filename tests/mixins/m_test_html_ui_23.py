from mixins._common import *

class TestHTMLUISuiteMixin23:
    def test_22_pricing_calculator_participants_input_is_numeric(self):
        """Verifies #calc-participants input on training-pricing.html is a numeric input with min >= 1."""
        inp = self.soups["training-pricing.html"].find(id="calc-participants")
        self.assertIsNotNone(inp)
        self.assertEqual(inp.name, "input")
        self.assertEqual(inp.get("type"), "number")
        self.assertEqual(inp.get("min"), "1")

