from mixins._common import *

class TestHTMLUISuiteMixin14:
    def test_12_external_target_blank_links_have_noopener(self):
        """Verifies external links opening in a new tab include rel='noopener' or 'noreferrer'."""
        failures = []
        for rel, soup in self.soups.items():
            for a in soup.find_all("a", attrs={"target": "_blank"}):
                rel_vals = [r.lower() for r in (a.get("rel") or [])]
                if "noopener" not in rel_vals and "noreferrer" not in rel_vals:
                    failures.append(f"{rel}: target=_blank missing noopener ({a.get('href', '')[:60]})")
        self.assertEqual(failures, [], "Security rel=noopener failures:\n" + "\n".join(failures[:15]))

