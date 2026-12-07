#!/usr/bin/env python3
"""
test_html_ui.py - Comprehensive HTML UI & DOM Structural Test Suite (BeautifulSoup4 + lxml).

Parses and validates the live HTML UI across all 85+ repository pages using BeautifulSoup4 + lxml:
- Document Shell, Charset, Open Graph, and SEO Meta Tags
- DOM ID Uniqueness & Asset Integrity (local CSS/JS files exist on disk)
- Centralized Navigation Architecture & Footer Social Grid Completeness
- Accessibility, Single H1, Image Alt, Button Styling, and rel=noopener Security
- CTA Banners, Brand Tagline, Parity Pricing, 10x10% Milestones, and Zero Charge Training Materials
- Interactive Widget DOM Contracts (Pricing Calculator, Tier Calculators, Payment Schedule,
  FAQs Search/Filter/Cards, Contact Form, Services Directories, Training Guides)
- JSON-LD Structured Data Validity, Vertical Mermaid Diagrams, Zero Emojis, Zero Em-Dashes,
  and Zero Superscript Citations

Strict Repo Compliance: Zero emojis, zero em-dashes.
"""

import json
import os
import re
import unittest
from collections import Counter
from bs4 import BeautifulSoup, builder_registry

HTML_PARSER = "lxml" if builder_registry.lookup("lxml") is not None else "html.parser"

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HTML_DIRS = [
    ".",
    "pricing",
    "business-services",
    "personal-services",
    "gemini-training",
    "claude-training",
]

EXCLUDED_HTML = {
    "header.html",
    "footer.html",
    "article-footer_dark.html",
    "404.html",
    "google43d90cf6a204dc6d.html",
    "mermaid.html",
}

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "]+",
    flags=re.UNICODE,
)


HTML_TEST_CATEGORY_ORDER = [
    "Document Shell & SEO Meta",
    "Navigation, Header & Footer",
    "Accessibility, Landmarks & Security",
    "CSS, Scripts & Media Assets",
    "CTA, Branding & Pricing Policy",
    "Interactive Widgets & Core Pages",
    "Service Pages & Directories",
    "Claude & Gemini Training Guides",
    "Structured Data & Production Hygiene",
    "SEO, AEO & GEO Verification",
    "Negative Fault-Injection Scenarios",
]

HTML_TEST_CATEGORY_MAP = {
    # SEO, AEO & GEO Verification (6)
    "test_102_unique_titles_and_meta_descriptions": "SEO, AEO & GEO Verification",
    "test_103_zero_render_blocking_head_scripts": "SEO, AEO & GEO Verification",
    "test_104_complete_twitter_and_og_cards": "SEO, AEO & GEO Verification",
    "test_105_sitemap_and_rss_and_robots_integrity": "SEO, AEO & GEO Verification",
    "test_106_images_have_dimensions_and_loading_policy": "SEO, AEO & GEO Verification",
    "test_107_llms_txt_and_llms_full_synced_with_zero_broken_urls": "SEO, AEO & GEO Verification",
    # 1. Document Shell & SEO Meta (10)
    "test_01_all_html_pages_discovered": "Document Shell & SEO Meta",
    "test_02_document_shell_and_seo_meta_tags": "Document Shell & SEO Meta",
    "test_03_charset_utf8_declared_on_all_pages": "Document Shell & SEO Meta",
    "test_04_open_graph_meta_cards_on_core_pages": "Document Shell & SEO Meta",
    "test_05_no_duplicate_dom_ids_on_core_interactive_pages": "Document Shell & SEO Meta",
    "test_51_no_duplicate_dom_ids_across_all_pages": "Document Shell & SEO Meta",
    "test_52_unique_canonical_urls_match_file_paths_all_pages": "Document Shell & SEO Meta",
    "test_53_html_lang_en_and_responsive_viewport_all_pages": "Document Shell & SEO Meta",
    "test_54_meaningful_titles_and_zero_malformed_meta_tags": "Document Shell & SEO Meta",
    "test_55_all_pages_have_header_and_footer_sync_markers": "Document Shell & SEO Meta",
    # 2. Navigation, Header & Footer (10)
    "test_06_centralized_single_navbar_architecture": "Navigation, Header & Footer",
    "test_07_navbar_contains_essential_navigation_links": "Navigation, Header & Footer",
    "test_08_footer_integrity_and_canonical_contact": "Navigation, Header & Footer",
    "test_09_footer_social_links_grid_has_24_links_on_index": "Navigation, Header & Footer",
    "test_56_navbar_has_aria_label_and_brand_logo_all_pages": "Navigation, Header & Footer",
    "test_57_all_navbar_dropdown_links_resolve_to_existing_files": "Navigation, Header & Footer",
    "test_58_navbar_includes_claude_plugins_apps_and_code_mode": "Navigation, Header & Footer",
    "test_59_navbar_lists_claude_before_gemini_consistently": "Navigation, Header & Footer",
    "test_60_footer_includes_newsletter_whatsapp_and_mastodon_all_pages": "Navigation, Header & Footer",
    "test_61_zero_typo_whatsapp_number_across_all_pages": "Navigation, Header & Footer",
    "test_101_back_to_top_button_and_target_on_every_page": "Navigation, Header & Footer",
    # 3. Accessibility, Landmarks & Security (10)
    "test_10_single_h1_and_image_alt_accessibility": "Accessibility, Landmarks & Security",
    "test_11_buttons_never_underlined_and_accessible": "Accessibility, Landmarks & Security",
    "test_12_external_target_blank_links_have_noopener": "Accessibility, Landmarks & Security",
    "test_13_no_empty_or_javascript_void_hrefs": "Accessibility, Landmarks & Security",
    "test_14_data_tables_have_headers_and_body_rows": "Accessibility, Landmarks & Security",
    "test_43_contact_form_inputs_have_accessible_names": "Accessibility, Landmarks & Security",
    "test_62_all_pages_render_main_landmark_with_id_main": "Accessibility, Landmarks & Security",
    "test_63_zero_positive_tabindex_keyboard_traps_sitewide": "Accessibility, Landmarks & Security",
    "test_64_all_iframes_if_present_have_accessible_titles": "Accessibility, Landmarks & Security",
    "test_65_all_html_tables_have_valid_row_and_cell_structure": "Accessibility, Landmarks & Security",
    # 4. CSS, Scripts & Media Assets (8)
    "test_33_local_stylesheets_and_scripts_exist_on_disk": "CSS, Scripts & Media Assets",
    "test_66_core_design_system_stylesheets_loaded_on_all_pages": "CSS, Scripts & Media Assets",
    "test_67_all_local_image_assets_exist_on_disk": "CSS, Scripts & Media Assets",
    "test_68_mermaid_pages_load_mermaid_runtime_script": "CSS, Scripts & Media Assets",
    "test_69_shared_components_js_loaded_across_site_pages": "CSS, Scripts & Media Assets",
    "test_70_training_guides_load_article_stylesheet": "CSS, Scripts & Media Assets",
    "test_71_service_pages_load_shared_cta_and_button_css": "CSS, Scripts & Media Assets",
    "test_72_pricing_page_loads_calculator_and_schedule_scripts": "CSS, Scripts & Media Assets",
    # 5. CTA, Branding & Pricing Policy (10)
    "test_15_cta_banners_include_free_linkedin_consultation": "CTA, Branding & Pricing Policy",
    "test_16_index_brand_tagline_and_business_website": "CTA, Branding & Pricing Policy",
    "test_17_zero_charge_training_materials_card_rendered": "CTA, Branding & Pricing Policy",
    "test_18_ten_installments_structure_rendered_on_pricing_pages": "CTA, Branding & Pricing Policy",
    "test_44_zero_deprecated_pricing_or_support_regressions_sitewide": "CTA, Branding & Pricing Policy",
    "test_73_all_six_pricing_tier_pages_linked_from_pricing_hubs": "CTA, Branding & Pricing Policy",
    "test_74_zero_upfront_guarantee_copy_rendered_on_pricing_and_guarantees": "CTA, Branding & Pricing Policy",
    "test_75_zero_forbidden_legacy_entity_mentions_sitewide": "CTA, Branding & Pricing Policy",
    "test_76_cta_banners_use_standardized_btn_classes": "CTA, Branding & Pricing Policy",
    # 6. Interactive Widgets & Core Pages (12)
    "test_20_index_hero_and_work_with_me_grid_ui": "Interactive Widgets & Core Pages",
    "test_21_pricing_calculator_dom_contract": "Interactive Widgets & Core Pages",
    "test_22_pricing_calculator_participants_input_is_numeric": "Interactive Widgets & Core Pages",
    "test_23_tier_pages_calculator_dom_contract": "Interactive Widgets & Core Pages",
    "test_24_guarantees_mermaid_ui_and_trust_table": "Interactive Widgets & Core Pages",
    "test_25_faqs_interactive_cards_and_controls": "Interactive Widgets & Core Pages",
    "test_26_faqs_schedule_and_materials_cards_present": "Interactive Widgets & Core Pages",
    "test_27_faqs_search_and_category_filter_ui": "Interactive Widgets & Core Pages",
    "test_28_contact_form_ui_controls": "Interactive Widgets & Core Pages",
    "test_77_articles_and_writing_pages_exist_and_cross_link": "Interactive Widgets & Core Pages",
    "test_78_expertise_page_renders_core_sections_and_cta": "Interactive Widgets & Core Pages",
    # 7. Service Pages & Directories (8)
    "test_29_service_directory_pages_list_all_services": "Service Pages & Directories",
    "test_30_all_service_pages_include_pricing_and_linkedin_links": "Service Pages & Directories",
    "test_80_business_and_personal_services_have_16_pages_each": "Service Pages & Directories",
    "test_81_all_32_service_pages_render_hero_h1_and_cta_banner": "Service Pages & Directories",
    "test_82_all_32_service_pages_link_to_contact_page": "Service Pages & Directories",
    "test_83_business_directory_renders_rich_service_cards": "Service Pages & Directories",
    "test_84_personal_directory_renders_rich_service_cards": "Service Pages & Directories",
    "test_85_all_32_service_pages_embed_json_ld_schema": "Service Pages & Directories",
    # 8. Claude & Gemini Training Guides (10)
    "test_31_all_training_guides_have_structured_headings": "Claude & Gemini Training Guides",
    "test_86_exactly_18_claude_and_18_gemini_training_guides": "Claude & Gemini Training Guides",
    "test_87_all_36_training_guides_have_toc_and_references": "Claude & Gemini Training Guides",
    "test_88_all_36_training_guides_use_unnumbered_content_headings": "Claude & Gemini Training Guides",
    "test_89_all_36_training_guides_include_standard_cta_banner": "Claude & Gemini Training Guides",
    "test_90_claude_guides_never_include_article_footer": "Claude & Gemini Training Guides",
    "test_91_claude_plugins_covers_unified_skills_and_connectors": "Claude & Gemini Training Guides",
    "test_92_claude_apps_covers_mcp_apps_sdk_and_sandboxing": "Claude & Gemini Training Guides",
    "test_93_claude_code_mode_covers_sandbox_hooks_and_activation": "Claude & Gemini Training Guides",
    "test_94_deleted_claude_skills_and_connectors_pages_absent": "Claude & Gemini Training Guides",
    # 9. Structured Data & Production Hygiene (12)
    "test_32_json_ld_structured_data_valid_on_all_pages": "Structured Data & Production Hygiene",
    "test_34_mermaid_vertical_orientation_and_typography_hygiene": "Structured Data & Production Hygiene",
    "test_35_zero_emojis_across_all_html_pages": "Structured Data & Production Hygiene",
    "test_36_zero_corrupted_template_placeholders_in_rendered_text": "Structured Data & Production Hygiene",
    "test_37_zero_broken_same_page_anchor_fragments": "Structured Data & Production Hygiene",
    "test_38_zero_mixed_content_http_subresources": "Structured Data & Production Hygiene",
    "test_39_zero_invalid_nested_interactive_elements": "Structured Data & Production Hygiene",
    "test_40_zero_empty_inline_event_handlers_or_document_write": "Structured Data & Production Hygiene",
    "test_41_404_error_page_provides_recovery_navigation": "Structured Data & Production Hygiene",
    "test_42_zero_broken_relative_html_links_across_all_pages": "Structured Data & Production Hygiene",
    "test_45_zero_localhost_or_example_urls_in_json_ld": "Structured Data & Production Hygiene",
    "test_95_canonical_author_description_present_in_json_ld": "Structured Data & Production Hygiene",
    # 10. Negative Fault-Injection Scenarios (10)
    "test_46_error_scenario_malformed_json_ld_is_detected": "Negative Fault-Injection Scenarios",
    "test_47_error_scenario_duplicate_dom_ids_and_missing_h1_detected": "Negative Fault-Injection Scenarios",
    "test_48_error_scenario_horizontal_mermaid_and_em_dash_detected": "Negative Fault-Injection Scenarios",
    "test_49_error_scenario_missing_noopener_and_underlined_button_detected": "Negative Fault-Injection Scenarios",
    "test_50_error_scenario_broken_fragment_and_mixed_content_detected": "Negative Fault-Injection Scenarios",
    "test_96_error_scenario_nested_interactive_anchors_detected": "Negative Fault-Injection Scenarios",
    "test_97_error_scenario_emoji_and_superscript_citation_detected": "Negative Fault-Injection Scenarios",
    "test_98_error_scenario_numbered_guide_heading_detected": "Negative Fault-Injection Scenarios",
    "test_99_error_scenario_corrupted_template_placeholder_detected": "Negative Fault-Injection Scenarios",
    "test_100_error_scenario_positive_tabindex_and_missing_alt_detected": "Negative Fault-Injection Scenarios",
}


def get_html_test_category(method_name):
    """Returns the logical category for a TestHTMLUISuite test method."""
    return HTML_TEST_CATEGORY_MAP.get(method_name, "Other HTML UI Tests")


def discover_html_pages():
    pages = []
    for d in HTML_DIRS:
        full_dir = os.path.join(REPO_DIR, d)
        if not os.path.isdir(full_dir):
            continue
        for fname in sorted(os.listdir(full_dir)):
            if not fname.endswith(".html"):
                continue
            if d == "." and fname in EXCLUDED_HTML:
                continue
            if os.path.getsize(os.path.join(full_dir, fname)) == 0:
                continue
            rel = fname if d == "." else os.path.join(d, fname)
            pages.append(rel)
    return pages



class TestHTMLUISuiteMixin101:
    def test_101_back_to_top_button_and_target_on_every_page(self):
        """Verifies every single HTML page has id='top', a valid <a id='backTop' class='back-top' href='#top'>, and components.js."""
        failures = []
        for rel, soup in self.soups.items():
            if not soup.find(id="top"):
                failures.append(f"{rel}: missing id='top' target")
            btns = soup.select("a.back-top, a#backTop")
            if len(btns) != 1:
                failures.append(f"{rel}: expected exactly 1 back-to-top button, found {len(btns)}")
            else:
                btn = btns[0]
                if btn.get("href") != "#top":
                    failures.append(f"{rel}: back-to-top href must be '#top', got {btn.get('href')!r}")
                if not (btn.get("aria-label") or "").strip():
                    failures.append(f"{rel}: back-to-top button missing aria-label")
            if not any("components.js" in (s.get("src") or "") for s in soup.find_all("script", src=True)):
                failures.append(f"{rel}: missing components.js for back-to-top scroll behavior")
        with open(os.path.join(REPO_DIR, "components.js"), encoding="utf-8") as f:
            comp_js = f.read()
        self.assertIn("initBackToTop", comp_js, "components.js missing initBackToTop()")
        self.assertEqual(failures, [], "Back-to-top failures:\n" + "\n".join(failures[:20]))

