# Failed Python Unit Tests Report

- **Timestamp**: 2026-11-29 21:48:54 UTC
- **Tests Run**: 151
- **Failures**: 2
- **Errors**: 0
- **Total Failed**: 2

## Failure Details

```text
FAIL: test_42_zero_broken_relative_html_links_across_all_pages (test_html_ui.TestHTMLUISuite.test_42_zero_broken_relative_html_links_across_all_pages)
Traceback (most recent call last):
  File "/home/thomas/GitHub.io/thomascherickal.github.io/tests/test_html_ui.py", line 762, in test_42_zero_broken_relative_html_links_across_all_pages
    self.assertEqual(failures, [], "Broken internal HTML links:\n" + "\n".join(failures[:15]))
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Lists differ: ["all-business-services.html: broken inter[9490 chars]ml'"] != []

First list contains 85 additional elements.
First extra element 0:
"all-business-services.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'"

Diff is 10259 characters long. Set self.maxDiff to None to see it. : Broken internal HTML links:
all-business-services.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
all-personal-services.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
articles.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
contact.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
expertise.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
faqs.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
guarantees.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
index.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
parity-pricing.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
pricing.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
writing.html: broken internal HTML link 'portfolio/AI-ROI-simulator.html'
pricing/pricing-tier-1-usa-uk-eu-100.html: broken internal HTML link '../portfolio/AI-ROI-simulator.html'
pricing/pricing-tier-2-brazil-malaysia-75.html: broken internal HTML link '../portfolio/AI-ROI-simulator.html'
pricing/pricing-tier-3-india-egypt-50.html: broken internal HTML link '../portfolio/AI-ROI-simulator.html'
pricing/pricing-tier-4-tech-startups-50.html: broken internal HTML link '../portfolio/AI-ROI-simulator.html'

FAIL: test_57_all_navbar_dropdown_links_resolve_to_existing_files (test_html_ui.TestHTMLUISuite.test_57_all_navbar_dropdown_links_resolve_to_existing_files)
Traceback (most recent call last):
  File "/home/thomas/GitHub.io/thomascherickal.github.io/tests/test_html_ui.py", line 946, in test_57_all_navbar_dropdown_links_resolve_to_existing_files
    self.assertEqual(failures, [], "Broken navbar dropdown links:\n" + "\n".join(failures))
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Lists differ: ['Navbar broken target: portfolio/AI-ROI-simulator.html'] != []

First list contains 1 additional elements.
First extra element 0:
'Navbar broken target: portfolio/AI-ROI-simulator.html'

- ['Navbar broken target: portfolio/AI-ROI-simulator.html']
+ [] : Broken navbar dropdown links:
Navbar broken target: portfolio/AI-ROI-simulator.html

```
