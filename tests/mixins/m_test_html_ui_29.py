from mixins._common import *

class TestHTMLUISuiteMixin29:
    def test_28_contact_form_ui_controls(self):
        """Verifies contact.html contains interactive inquiry form inputs and submit control."""
        soup = self.soups["contact.html"]
        form = soup.find("form")
        self.assertIsNotNone(form, "contact.html missing <form>")
        inputs = form.find_all(["input", "textarea", "select"])
        self.assertGreaterEqual(len(inputs), 3, "contact.html form should have >= 3 fields")
        submit = form.find("button", attrs={"type": "submit"}) or form.find("input", attrs={"type": "submit"})
        self.assertIsNotNone(submit, "contact.html form missing submit button")

