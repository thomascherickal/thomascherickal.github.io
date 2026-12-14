---
type: module
title: "Repository Root & Web Portal Hub"
description: "Static site root housing core portal HTML pages, master header/footer component templates, client-side pricing calculators, and repository governance documents."
tags: [root, portal, entry-points, architecture, ssot]
timestamp: 2026-12-14T05:53:15Z
---

# Repository Root & Web Portal Hub

Static site root housing core portal HTML pages, master header/footer component templates, client-side pricing calculators, and repository governance documents.

## Live Directory Telemetry

- **Path**: `/` (Repository Root)
- **Direct Files**: 47 (19 HTML, 11 Markdown, 6 JavaScript, 3 Text, 2 TXT, 2 XML, 1 Config, 1 ICO, 1 Python, 1 WEBMANIFEST)
- **Subdirectories**: 21
- **Total Size**: 2.62 MB | **Text/Code Lines**: 36,143
- **Primary Workflow**: Edit facts in `data/*.json` -> run `python3 python/ssot/validate.py && python3 python/ssot/render.py && python3 python/ssot/export_site_data.py`. After editing `header.html` or `footer.html`, immediately run `python3 python/build_components.py`.

## Directory Role & Agent Invariants

- `AGENTS.md` is the canonical project specification (`CLAUDE.md` and `GEMINI.md` are symlinks to `AGENTS.md`).
- `header.html` and `footer.html` are the single centralized navigation and footer sources inlined across all HTML pages via `python3 python/build_components.py`.
- Never type protected commercial facts outside `<!--ssot:...-->` markers; source them from `data/*.json`.
- Flagship offerings: $1,000 / $750 / $500 / $500 / $250 / Custom USD (2 calendar months (includes weekends as holidays), up to 10 participants (+$100 per extra seat, max 20), 10 equal installments of 10%, $0 upfront, 2 flagship cohorts per quarter).
- Individual service picks: $100 / $75 / $50 / $50 / $25 / Custom USD (10 calendar days (includes weekends as holidays), up to 10 participants (+$100 per extra seat, max 20)). Canonical contact reply SLA: within one week.
- Maintain zero emojis, zero em-dashes, gold default hyperlinks, and non-underlined buttons across all files.

## Subdirectories

| Subdirectory | Files | Role & Scope |
| :--- | :---: | :--- |
| [`article-footers/`](article-footers/OKF.md) | 3 | Reusable syndication footer templates (dark HTML, Markdown, and Word `.docx`) appended to external articles on Dev.to, Medium, Hashnode, Substack,... |
| [`assets/`](assets/OKF.md) | 16 | Site-wide branding assets (logos, favicons, OG cards, profile portraits), generated client-side JSON (`assets/data/`), self-hosted Mermaid JS (`ass... |
| [`business-services/`](business-services/OKF.md) | 16 | Dedicated specification pages for all 16 enterprise AI training services, including architecture blueprints, hands-on curricula, deliverables, and... |
| [`claude-training/`](claude-training/OKF.md) | 18 | In-depth technical engineering guides covering the Anthropic Claude ecosystem: Claude Code, Code Mode, Plugins, Apps (MCP Apps), Desktop, MCP, Proj... |
| [`css/`](css/OKF.md) | 17 | Shared design-system stylesheets defining color tokens (`--gold`, `--cyan`), uniform button components (`buttons.css`), responsive tables, code win... |
| [`data/`](data/OKF.md) | 12 | The sole authoritative JSON data store (`data/*.json`) mastering pricing, parity tiers, business/personal services, site config, contact SLA, guara... |
| [`docs/`](docs/OKF.md) | 6 | Reference playbooks for delivery economics, 195-country World Bank PPP tiers, service catalog summaries, historical fixes, and the generated `ssot-... |
| [`failed-tests/`](failed-tests/OKF.md) | 1 | Centralized holding directory where Python (`run_tests.py`), HTML UI (`run_html_tests.py`), and JavaScript (`pricing-tests.js`) runners write Markd... |
| [`gemini-training/`](gemini-training/OKF.md) | 18 | Technical architecture guides covering Google AI Studio, Google Antigravity IDE & Chat, Gemini Deep Research, DeepMind, NotebookLM, Skills, Spark,... |
| [`icons/`](icons/OKF.md) | 45 | Scalable SVG icons for publishing platforms, coding profiles, social channels, and UI badges referenced across the site and syndicated article foot... |
| [`images/`](images/OKF.md) | 14 | Standalone WebP technical illustrations featured on `articles.html` and publication listings. |
| [`internal-use/`](internal-use/OKF.md) | 2 | Private internal trainer documentation, delivery sprint protocols, and full-catalog teaching preparation materials (excluded from public navigation... |
| [`js/`](js/OKF.md) | 3 | Contains 3 files. |
| [`md-html-sync/`](md-html-sync/OKF.md) | 15 | Synchronized Markdown mirrors of live HTML pages (plus `.sync-state.json` hash cache) optimized for coding agents, LLM ingestion, and clean text di... |
| [`portfolio/`](portfolio/OKF.md) | 9 | Contains 9 files. |
| [`pricing/`](pricing/OKF.md) | 6 | Six dedicated regional landing pages implementing the 195-country World Bank FY2027 Purchasing Power Parity pricing model (Tiers 1 through 6). |
| [`pricing-calculator/`](pricing-calculator/OKF.md) | 12 | Modular JavaScript calculator implementations (`pricing-calculator-tier-1.js` through `pricing-calculator-tier-6.js`) powering the 6 PPP tier landi... |
| [`python/`](python/OKF.md) | 23 | Core Python 3 automation suite for header/footer component inlining, SSOT validation/rendering (`python/ssot/`), link checking, JSON-LD schema extr... |
| [`schema/`](schema/OKF.md) | 91 | Standalone JSON-LD Schema.org graphs extracted from live HTML pages to support search engines, rich snippets, and Generative Engine Optimization (G... |
| [`templates/`](templates/OKF.md) | 0 | Root directory for reusable Jinja2 HTML templates rendered into `<!--ssot:block.<name>-->` markers by `python/ssot/render.py`. |
| [`tests/`](tests/OKF.md) | 14 | Python unittest modules covering the SSOT build pipeline, pricing/policy invariants, 101 HTML UI checks across all 85+ pages, internal link integri... |

## Detailed File Inventory

| File | Type | Size / Lines | In-Context Details & Cross-References |
| :--- | :---: | :---: | :--- |
| [`404.html`](404.html) | HTML | 66.6 KB / 751L | Title: "Page Not Found / Thomas Cherickal"; JSON-LD: WebPage, BreadcrumbList, ListItem |
| [`AGENTS.md`](AGENTS.md) | Markdown | 31.0 KB / 245L | Heading: "Project Automation & Agent Rules"; 34 H2 section(s), 4,273 words |
| [`CLAUDE.md`](CLAUDE.md) | Markdown | 31.0 KB / 245L | Heading: "Project Automation & Agent Rules"; 34 H2 section(s), 4,273 words; Symlink -> `AGENTS.md` |
| [`CNAME`](CNAME) | Config | 22 B / 1L | GitHub Pages custom domain: `thedigitalfuturist.com` |
| [`GEMINI.md`](GEMINI.md) | Markdown | 31.0 KB / 245L | Heading: "Project Automation & Agent Rules"; 34 H2 section(s), 4,273 words; Symlink -> `AGENTS.md` |
| [`LAST-COMMIT-REPORT.md`](LAST-COMMIT-REPORT.md) | Markdown | 107.4 KB / 1020L | Heading: "Pre-Commit Report"; 10 H2 section(s), 14,270 words |
| [`LICENSE`](LICENSE) | Text | 2.0 KB / 38L | Text file (38 lines) |
| [`METRICS.md`](METRICS.md) | Markdown | 12.2 KB / 167L | Heading: "Repository Code & Engineering Metrics"; 9 H2 section(s), 1,826 words |
| [`Private-Repo-Instructions.md`](Private-Repo-Instructions.md) | Markdown | 5.7 KB / 66L | Heading: "Private GitHub Repository & Cloudflare Pages Cutover Instructions"; 2 H2 section(s), 747 words |
| [`README.md`](README.md) | Markdown | 30.4 KB / 269L | Heading: "The Digital Futurist - Thomas Cherickal"; 9 H2 section(s), 2,595 words |
| [`TECH-STACK.md`](TECH-STACK.md) | Markdown | 20.8 KB / 379L | Heading: "Technical Architecture & Systems Engineering"; 8 H2 section(s), 2,438 words |
| [`all-business-services.html`](all-business-services.html) | HTML | 100.4 KB / 1276L | Title: "Business AI Services Catalog (16) / Thomas Cherickal"; 1 SSOT marker(s); JSON-LD: ImageObject, SpeakableSpecification, BreadcrumbList, ListItem |
| [`articles.html`](articles.html) | HTML | 144.4 KB / 1960L | Title: "AI Engineering Articles &amp; Case Studies / Thomas Cherickal"; JSON-LD: CollectionPage, BreadcrumbList, ListItem, ItemList |
| [`cad4e3258c718df32d1a001ba905b7cc.txt`](cad4e3258c718df32d1a001ba905b7cc.txt) | TXT | 32 B / 1L | Text file (1 lines) |
| [`components.js`](components.js) | JavaScript | 24.1 KB / 706L | (function () {; Functions: `syncActiveNav`, `bindNavEvents`, `closeAllDropdowns`, `initArticlesCarousel`, `getCardsPerView` (+18); Used by: `404.html`, `all-business-services.html` (+79 more) |
| [`contact.html`](contact.html) | HTML | 103.6 KB / 1435L | Title: "Contact &amp; AI Consulting Intake / Thomas Cherickal"; 4 SSOT marker(s); JSON-LD: ContactPage, BreadcrumbList, ListItem, ProfessionalService |
| [`development-pricing-calculator.js`](development-pricing-calculator.js) | JavaScript | 12.8 KB / 278L | development-pricing-calculator.js - Standalone 6-Tier Parity Calculator for; Functions: `formatUsd`, `calculateDevPricing`, `initDevCalculatorDOM`, `populateScopeOptions`, `render`; Used by: `development-pricing.html` |
| [`development-pricing.html`](development-pricing.html) | HTML | 144.1 KB / 2022L | Title: "Development Pricing - Python, Go & Rust AI / Thomas Cherickal"; 136 SSOT marker(s); JSON-LD: WebPage, ImageObject, SpeakableSpecification, BreadcrumbList |
| [`expertise.html`](expertise.html) | HTML | 90.2 KB / 1223L | Title: "AI Consulting Expertise &amp; Stack / Thomas Cherickal"; JSON-LD: AboutPage, BreadcrumbList, ListItem, FAQPage |
| [`faqs.html`](faqs.html) | HTML | 346.3 KB / 4537L | Title: "Generative AI Consulting FAQs / Thomas Cherickal"; 149 SSOT marker(s); JSON-LD: FAQPage, Question, Answer |
| [`favicon.ico`](favicon.ico) | ICO | 6.7 KB | 48x48px, Referenced by: `404.html`, `all-business-services.html`, `articles.html` (+71 more) |
| [`footer.html`](footer.html) | HTML | 50.0 KB / 487L | Master component template inlined by `python/build_components.py` |
| [`generate_section.py`](generate_section.py) | Python | 108 B / 4L | Python module |
| [`go-cloud-engineer.html`](go-cloud-engineer.html) | HTML | 101.8 KB / 1277L | Title: "Go Cloud AI Engineer / Thomas Cherickal"; 9 SSOT marker(s); JSON-LD: WebPage, ImageObject, SpeakableSpecification, BreadcrumbList |
| [`google43d90cf6a204dc6d.html`](google43d90cf6a204dc6d.html) | HTML | 75 B / 1L | HTML document |
| [`guarantees.html`](guarantees.html) | HTML | 91.2 KB / 1201L | Title: "Service Guarantees &amp; Zero-Risk Terms / Thomas Cherickal"; 7 SSOT marker(s); JSON-LD: ImageObject, SpeakableSpecification, BreadcrumbList, ListItem |
| [`header.html`](header.html) | HTML | 23.1 KB / 524L | Master component template inlined by `python/build_components.py` |
| [`home.md`](home.md) | Markdown | 15.1 KB / 187L | Heading: "Thomas Cherickal"; 14 H2 section(s), 1,554 words |
| [`index.html`](index.html) | HTML | 273.8 KB / 4301L | Title: "Thomas Cherickal - Generative AI Consultant &amp; Futurist"; 31 SSOT marker(s); JSON-LD: WebSite, SearchAction, Organization, ImageObject |
| [`llms-full.txt`](llms-full.txt) | TXT | 28.4 KB / 106L | The Digital Futurist - Full LLM Knowledge Compendium |
| [`llms.txt`](llms.txt) | Text | 15.9 KB / 145L | LLM-ready site index; 30 SSOT marker(s) |
| [`mermaid.html`](mermaid.html) | HTML | 66.3 KB / 783L | Title: "Article Viewer - The Digital Futurist" |
| [`mermaid.js`](mermaid.js) | JavaScript | 5.4 KB / 145L | Load Mermaid; Functions: `transformMdLinks`, `initMermaid`; Used by: `business-services/business-service-advanced-ai-agents.html`, `business-services/business-service-agentic-assistants.html` (+57 more) |
| [`parity-pricing.html`](parity-pricing.html) | HTML | 86.8 KB / 962L | Title: "195-Country PPP AI Pricing Index / Thomas Cherickal"; 37 SSOT marker(s); JSON-LD: WebPage, Person, Organization, BreadcrumbList |
| [`parity-pricing.md`](parity-pricing.md) | Markdown | 7.1 KB / 48L | Heading: "Country-Wise Parity Pricing (195 Countries)"; 7 H2 section(s), 691 words |
| [`payment-schedule.js`](payment-schedule.js) | JavaScript | 10.5 KB / 232L | payment-schedule.js; Functions: `formatCurrency`, `calculateSchedule`, `initDOMController`, `renderSchedule`; Used by: `training-pricing.html` |
| [`pricing-tests.js`](pricing-tests.js) | JavaScript | 1.5 KB / 58L | pricing-tests.js; Functions: `runTestSuite`; Used by: `README.md`, `internal-use/trainer-guide.md` |
| [`python-ai-engineer.html`](python-ai-engineer.html) | HTML | 101.0 KB / 1272L | Title: "Python AI Engineer / Thomas Cherickal"; 9 SSOT marker(s); JSON-LD: WebPage, ImageObject, SpeakableSpecification, BreadcrumbList |
| [`robots.txt`](robots.txt) | Text | 1.4 KB / 62L | Crawler directives and sitemap pointer |
| [`rss.xml`](rss.xml) | XML | 33.4 KB / 445L | XML document |
| [`rust-systems-engineer.html`](rust-systems-engineer.html) | HTML | 103.5 KB / 1299L | Title: "Rust Systems AI Engineer / Thomas Cherickal"; 9 SSOT marker(s); JSON-LD: WebPage, ImageObject, SpeakableSpecification, BreadcrumbList |
| [`seo-aeo-geo-improvement-report.md`](seo-aeo-geo-improvement-report.md) | Markdown | 46.9 KB / 703L | Heading: "SEO, AEO & GEO Improvement Report for `thedigitalfuturist.com`"; 5 H2 section(s), 5,661 words |
| [`site.webmanifest`](site.webmanifest) | WEBMANIFEST | 538 B / 21L | Text file (21 lines) |
| [`sitemap.xml`](sitemap.xml) | XML | 11.1 KB / 334L | XML sitemap with 80 `<loc>` entries |
| [`training-pricing-calculator.js`](training-pricing-calculator.js) | JavaScript | 32.2 KB / 760L | training-pricing-calculator.js; Functions: `calculatePricing`, `initDOMController`, `updateFromServicesSelection`, `setClientMode`, `updateIndividualServiceCards` (+2); Used by: `training-pricing.html` |
| [`training-pricing.html`](training-pricing.html) | HTML | 125.4 KB / 1560L | Title: "AI Training Pricing / Thomas Cherickal"; 31 SSOT marker(s); JSON-LD: WebPage, BreadcrumbList, ListItem, OfferCatalog |
| [`writing.html`](writing.html) | HTML | 139.8 KB / 2362L | Title: "500+ AI Publications &amp; Writing / Thomas Cherickal"; 6 SSOT marker(s); JSON-LD: CollectionPage, BreadcrumbList, ListItem, Book |

## Context & Cross-References

- Canonical Specification: [`AGENTS.md`](AGENTS.md) (`CLAUDE.md` and `GEMINI.md` symlink to `AGENTS.md`)
- Repository Telemetry: [`METRICS.md`](METRICS.md)
- Related: [`data/`](data/OKF.md) - Authoritative Data Directory (Single Source of Truth)
- Related: [`python/ssot/`](python/ssot/OKF.md) - Deterministic SSOT Build & Synchronization Pipeline
- Related: [`python/`](python/OKF.md) - Repository Python Automation & Build Tooling
- Related: [`css/`](css/OKF.md) - Global Stylesheets & Design System
- Related: [`schema/`](schema/OKF.md) - Structured Data & Schema.org JSON-LD Definitions
- Related: [`md-html-sync/`](md-html-sync/OKF.md) - Markdown HTML Synchronization Root
- Related: [`tests/`](tests/OKF.md) - Unified Test Suite & Verification Harness
