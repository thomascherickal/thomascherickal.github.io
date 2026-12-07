from mixins._common import *

class TestHTMLUISuiteMixin27:
    def test_26_faqs_schedule_and_materials_cards_present(self):
        """Verifies FAQ #50 (10 installments) and FAQ #65 (Zero Charge Training Materials) exist in faqs.html."""
        soup = self.soups["faqs.html"]
        faq50 = soup.find(id="faq-50")
        faq65 = soup.find(id="faq-65")
        self.assertIsNotNone(faq50, "faqs.html missing #faq-50")
        self.assertIsNotNone(faq65, "faqs.html missing #faq-65")
        self.assertIn("ten", faq50.get_text(" ", strip=True).lower())
        self.assertIn("10%", faq50.get_text(" ", strip=True))
        self.assertIn("Zero Charge Training Materials", faq65.get_text(" ", strip=True))
        self.assertIn("ends early", faq65.get_text(" ", strip=True))

