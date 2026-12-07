from mixins._common import *

class TestHTMLUISuiteMixin56:
    def test_55_all_pages_have_header_and_footer_sync_markers(self):
        """Verifies every page preserves START/END HEADER and FOOTER component inlining markers."""
        failures = []
        for rel, raw in self.raw_html.items():
            for marker in ("<!-- START:HEADER -->", "<!-- END:HEADER -->", "<!-- START:FOOTER -->", "<!-- END:FOOTER -->"):
                if marker not in raw:
                    failures.append(f"{rel}: missing component marker {marker}")
        self.assertEqual(failures, [], "Component marker failures:\n" + "\n".join(failures[:15]))

