from mixins._common import *

class TestHTMLUISuiteMixin69:
    def test_68_mermaid_pages_load_mermaid_runtime_script(self):
        """Verifies every page rendering a div.mermaid diagram also loads a Mermaid renderer script."""
        failures = []
        for rel, soup in self.soups.items():
            if soup.select("div.mermaid"):
                scripts_blob = " ".join(
                    (sc.get("src", "") + " " + (sc.string or "")) for sc in soup.find_all("script")
                ).lower()
                if "mermaid" not in scripts_blob:
                    failures.append(f"{rel}: renders div.mermaid without loading Mermaid script")
        self.assertEqual(failures, [], "Missing Mermaid scripts:\n" + "\n".join(failures[:15]))

