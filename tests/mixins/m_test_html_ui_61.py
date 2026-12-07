from mixins._common import *

class TestHTMLUISuiteMixin61:
    def test_60_footer_includes_newsletter_whatsapp_and_mastodon_all_pages(self):
        """Verifies every page footer includes the newsletter, verified WhatsApp, and Mastodon links."""
        failures = []
        for rel, soup in self.soups.items():
            fhtml = str(soup.find("footer") or "")
            for tok in ("thomascherickal.kit.com", "wa.me/919884452724", "mastodon.social"):
                if tok not in fhtml:
                    failures.append(f"{rel}: footer missing {tok}")
        self.assertEqual(failures, [], "Footer link completeness failures:\n" + "\n".join(failures[:15]))

