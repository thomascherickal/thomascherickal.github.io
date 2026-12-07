from mixins._common import *

class TestHTMLUISuiteMixin10:
    def test_08_footer_integrity_and_canonical_contact(self):
        """Verifies every page renders a <footer> containing canonical email, LinkedIn, and GitHub links."""
        failures = []
        for rel, soup in self.soups.items():
            footer = soup.find("footer")
            if not footer:
                failures.append(f"{rel}: missing <footer>")
                continue
            footer_html = str(footer)
            if "thomascherickal@gmail.com" not in footer_html:
                failures.append(f"{rel}: footer missing canonical email thomascherickal@gmail.com")
            if "linkedin.com/in/thomascherickal" not in footer_html:
                failures.append(f"{rel}: footer missing LinkedIn link")
            if "github.com/thomascherickal" not in footer_html:
                failures.append(f"{rel}: footer missing GitHub link")
        self.assertEqual(failures, [], "Footer integrity failures:\n" + "\n".join(failures[:15]))

