from mixins._common import *

class TestHTMLUISuiteMixin41:
    def test_40_zero_empty_inline_event_handlers_or_document_write(self):
        """Catches empty onclick='' handlers or unsafe document.write() calls in HTML pages."""
        failures = []
        for rel, soup in self.soups.items():
            for el in soup.find_all(attrs={"onclick": True}):
                if not (el.get("onclick") or "").strip():
                    failures.append(f"{rel}: empty onclick handler on <{el.name}>")
            for sc in soup.find_all("script"):
                body = sc.string or ""
                if "document.write(" in body:
                    failures.append(f"{rel}: unsafe document.write() in inline <script>")
        self.assertEqual(failures, [], "Inline script/handler errors:\n" + "\n".join(failures[:15]))

