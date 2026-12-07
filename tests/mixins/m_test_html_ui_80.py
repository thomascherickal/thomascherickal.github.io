from mixins._common import *

class TestHTMLUISuiteMixin80:
    def test_80_business_and_personal_services_have_16_pages_each(self):
        """Verifies exactly 16 unified service pages exist and personal-services/ is removed."""
        biz = sorted(p.replace("business-services/business-service-", "") for p in self.pages if p.startswith("business-services/"))
        pers = [p for p in self.pages if p.startswith("personal-services/")]
        self.assertEqual(len(biz), 16)
        self.assertEqual(len(pers), 0, "personal-services/ must be completely removed")

