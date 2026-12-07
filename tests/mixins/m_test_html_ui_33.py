from mixins._common import *

class TestHTMLUISuiteMixin33:
    def test_32_json_ld_structured_data_valid_on_all_pages(self):
        """Verifies every embedded JSON-LD script block parses cleanly as JSON with @context."""
        failures = []
        total_blocks = 0
        for rel, soup in self.soups.items():
            scripts = soup.find_all("script", attrs={"type": "application/ld+json"})
            for idx, sc in enumerate(scripts):
                total_blocks += 1
                raw_json = (sc.string or sc.get_text() or "").strip()
                try:
                    data = json.loads(raw_json)
                    if isinstance(data, dict) and "@context" not in data:
                        failures.append(f"{rel}: JSON-LD #{idx+1} missing @context")
                except json.JSONDecodeError as exc:
                    failures.append(f"{rel}: JSON-LD #{idx+1} invalid JSON ({exc})")
        self.assertGreater(total_blocks, 60)
        self.assertEqual(failures, [], "JSON-LD parse errors:\n" + "\n".join(failures[:15]))

