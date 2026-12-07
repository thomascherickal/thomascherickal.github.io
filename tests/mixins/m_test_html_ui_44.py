from mixins._common import *

class TestHTMLUISuiteMixin44:
    def test_43_contact_form_inputs_have_accessible_names(self):
        """Catches unlabeled form inputs on contact.html that break screen readers and accessibility."""
        soup = self.soups["contact.html"]
        form = soup.find("form")
        self.assertIsNotNone(form)
        labels_for = {lbl.get("for") for lbl in form.find_all("label") if lbl.get("for")}
        failures = []
        for inp in form.find_all(["input", "textarea", "select"]):
            if inp.get("type") in ("hidden", "submit", "button"):
                continue
            style = (inp.get("style") or "").lower().replace(" ", "")
            if "display:none" in style or inp.get("tabindex") == "-1":
                continue
            has_name = bool(
                inp.get("aria-label")
                or inp.get("placeholder")
                or (inp.get("id") and inp.get("id") in labels_for)
                or inp.find_parent("label") is not None
            )
            if not has_name:
                failures.append(f"contact.html: unlabeled form control <{inp.name} id='{inp.get('id')}'>")
        self.assertEqual(failures, [], "Contact form accessibility failures:\n" + "\n".join(failures))

