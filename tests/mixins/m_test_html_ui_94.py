from mixins._common import *

class TestHTMLUISuiteMixin94:
    def test_94_deleted_claude_skills_and_connectors_pages_absent(self):
        """Verifies merged legacy pages claude-skills.html and claude-connectors.html do not exist on disk."""
        for obsolete in ("claude-training/claude-skills.html", "claude-training/claude-connectors.html"):
            self.assertFalse(os.path.exists(os.path.join(REPO_DIR, obsolete)), f"Obsolete page still exists: {obsolete}")

