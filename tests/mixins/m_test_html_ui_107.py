from mixins._common import *

class TestHTMLUISuiteMixin107:
    def test_107_llms_txt_and_llms_full_synced_with_zero_broken_urls(self):
        """GEO/AEO: verifies llms.txt uses SSOT markers, has zero stale prices, zero broken URLs, and llms-full.txt exists."""
        with open(os.path.join(REPO_DIR, "llms.txt"), encoding="utf-8") as f:
            llms = f.read()
        self.assertIn("<!--ssot:", llms, "llms.txt must use SSOT markers")
        flagship_lines = [ln for ln in llms.splitlines() if "Flagship" in ln]
        self.assertTrue(flagship_lines, "llms.txt must document Flagship pricing")
        for ln in flagship_lines:
            self.assertNotIn("$2,500", ln, "llms.txt contains stale $2,500 flagship price")
        self.assertNotIn("Tier 1: $250", llms, "llms.txt contains stale $250 pick price")
        self.assertTrue(os.path.exists(os.path.join(REPO_DIR, "llms-full.txt")), "Missing llms-full.txt")
        broken = []
        for m in re.finditer(r"https://thedigitalfuturist\.com/([A-Za-z0-9_./-]+\.(?:html|md|txt|xml))", llms):
            rel = m.group(1)
            if not os.path.exists(os.path.join(REPO_DIR, rel)):
                broken.append(rel)
        self.assertEqual(broken, [], f"Broken URLs in llms.txt: {broken}")

