from mixins._common import *

class TestHTMLUISuiteMixin26:
    def test_25_faqs_interactive_cards_and_controls(self):
        """Verifies faqs.html renders structured FAQ cards with questions, answers, and copy-link buttons."""
        soup = self.soups["faqs.html"]
        cards = soup.select("article.faq-card")
        self.assertGreaterEqual(len(cards), 30, f"Expected >= 30 FAQ cards, found {len(cards)}")
        for card in cards:
            self.assertIsNotNone(card.select_one(".faq-question"), "FAQ card missing .faq-question")
            self.assertIsNotNone(card.select_one(".faq-answer"), "FAQ card missing .faq-answer")
            self.assertIsNotNone(card.select_one(".copy-link-btn"), "FAQ card missing .copy-link-btn")

