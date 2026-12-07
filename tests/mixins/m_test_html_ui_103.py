from mixins._common import *

class TestHTMLUISuiteMixin103:
    def test_103_zero_render_blocking_head_scripts(self):
        """CWV/SEO: verifies zero synchronous render-blocking external <script> tags inside <head>."""
        blocking = []
        for rel, soup in self.soups.items():
            head = soup.find("head")
            if not head:
                continue
            for sc in head.find_all("script", src=True):
                if not sc.has_attr("defer") and not sc.has_attr("async") and sc.get("type") != "module":
                    blocking.append(f"{rel}: {sc.get('src')}")
        self.assertEqual(blocking, [], "Render-blocking <head> scripts:\n" + "\n".join(blocking))

