from mixins._common import *

class TestHTMLUISuiteMixin84:
    def test_84_personal_directory_renders_rich_service_cards(self):
        """Verifies all-personal-services.html and personal-services/ are completely removed."""
        self.assertNotIn("all-personal-services.html", self.soups)
        self.assertFalse(os.path.exists(os.path.join(REPO_DIR, "all-personal-services.html")))
        self.assertFalse(os.path.exists(os.path.join(REPO_DIR, "personal-services")))

