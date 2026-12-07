from mixins._common import *

class TestHTMLUISuiteMixin63:
    def test_62_all_pages_render_main_landmark_with_id_main(self):
        """Verifies every standalone page provides a <main id='main'> landmark for skip-link navigation."""
        failures = [rel for rel, soup in self.soups.items() if not soup.find("main", id="main")]
        self.assertEqual(failures, [], "Pages missing <main id='main'>:\n" + "\n".join(failures[:15]))

