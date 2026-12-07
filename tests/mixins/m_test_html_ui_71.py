from mixins._common import *

class TestHTMLUISuiteMixin71:
    def test_70_training_guides_load_article_stylesheet(self):
        """Verifies all 36 Claude and Gemini training guides load article.css for uniform typography."""
        guides = [p for p in self.pages if p.startswith(("claude-training/", "gemini-training/"))]
        failures = []
        for rel in guides:
            hrefs = " ".join(l.get("href", "") for l in self.soups[rel].find_all("link", rel="stylesheet"))
            if "article.css" not in hrefs:
                failures.append(f"{rel}: missing article.css")
        self.assertEqual(failures, [], "Training guide stylesheet failures:\n" + "\n".join(failures[:15]))

