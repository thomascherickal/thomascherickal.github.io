from mixins._common import *

class TestHTMLUISuiteMixin37:
    def test_36_zero_corrupted_template_placeholders_in_rendered_text(self):
        """Catches unexpanded template tokens ({{...}}, {%...%}) or corrupted '$00 upfront' in visible prose."""
        failures = []
        token_re = re.compile(r"(\{\{[^}]+\}\}|\{%[^%]+%\}|\$00\s+upfront)")
        for rel, raw in self.raw_html.items():
            clone = BeautifulSoup(raw, HTML_PARSER)
            for code_el in clone.find_all(["pre", "code", "script", "style"]):
                code_el.decompose()
            visible = clone.get_text(" ", strip=True)
            m = token_re.search(visible)
            if m:
                failures.append(f"{rel}: corrupted placeholder/token '{m.group(0)}'")
        self.assertEqual(failures, [], "Template/placeholder leakages:\n" + "\n".join(failures[:15]))

