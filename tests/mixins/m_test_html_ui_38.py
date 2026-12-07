from mixins._common import *

class TestHTMLUISuiteMixin38:
    def test_37_zero_broken_same_page_anchor_fragments(self):
        """Catches broken same-page jump links (<a href='#id'>) where target id does not exist on the page."""
        failures = []
        for rel, soup in self.soups.items():
            all_ids = {el.get("id") for el in soup.find_all(id=True) if el.get("id")}
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                if href.startswith("#") and len(href) > 1:
                    frag = href[1:]
                    if frag not in all_ids:
                        failures.append(f"{rel}: broken anchor fragment '{href}'")
        self.assertEqual(failures, [], "Broken same-page anchor fragments:\n" + "\n".join(failures[:15]))

