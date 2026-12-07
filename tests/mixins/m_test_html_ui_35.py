from mixins._common import *

class TestHTMLUISuiteMixin35:
    def test_34_mermaid_vertical_orientation_and_typography_hygiene(self):
        """Verifies zero horizontal Mermaid LR/RL diagrams, zero em-dashes, and zero superscript citations."""
        failures = []
        sup_cite_re = re.compile(r"<sup>\s*(?:<a[^>]*>)?\s*\[\d+\]\s*(?:</a>)?\s*</sup>", re.I)
        for rel, raw in self.raw_html.items():
            if "\u2014" in raw or "&mdash;" in raw or "&#8212;" in raw:
                failures.append(f"{rel}: contains forbidden em-dash")
            if sup_cite_re.search(raw):
                failures.append(f"{rel}: contains forbidden superscript numbered citation")
            soup = self.soups[rel]
            for d in soup.select("div.mermaid"):
                txt = d.get_text()
                if re.search(r"^\s*(flowchart|graph)\s+(LR|RL)\b", txt, re.M):
                    failures.append(f"{rel}: horizontal Mermaid diagram (LR/RL) detected")
        self.assertEqual(failures, [], "Typography/Mermaid violations:\n" + "\n".join(failures[:15]))

