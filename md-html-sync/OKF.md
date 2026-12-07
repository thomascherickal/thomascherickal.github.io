---
type: module
title: "Markdown HTML Synchronization Root"
description: "Synchronized Markdown mirrors of live HTML pages (plus `.sync-state.json` hash cache) optimized for coding agents, LLM ingestion, and clean text diffs."
tags: [md-html-sync, markdown-mirrors, llm-friendly, state-tracking]
timestamp: 2026-12-05T23:16:11Z
---

# Markdown HTML Synchronization Root

Synchronized Markdown mirrors of live HTML pages (plus `.sync-state.json` hash cache) optimized for coding agents, LLM ingestion, and clean text diffs.

## Live Directory Telemetry

- **Path**: `/md-html-sync`
- **Direct Files**: 15 (15 Markdown)
- **Subdirectories**: 5
- **Total Size**: 177.4 KB | **Text/Code Lines**: 3,381
- **Primary Workflow**: Run `python3 python/md_html_sync.py` only when preparing a commit (or automatically via `python/hooks/pre-commit`).

## Directory Role & Agent Invariants

- Never manually delete mirror files with `rm`; use `python3 python/delete_page.py <page>` to clean HTML, schema, mirror, and `.sync-state.json` atomically.
- Full rebuilds from HTML use `python3 python/build_md_files.py`.

## Subdirectories

| Subdirectory | Files | Role & Scope |
| :--- | :---: | :--- |
| [`business-services/`](business-services/OKF.md) | 16 | Synchronized Markdown mirrors for all 16 enterprise HTML pages in `business-services/`. |
| [`claude-training/`](claude-training/OKF.md) | 18 | Synchronized Markdown mirrors for all Anthropic Claude engineering guides in `claude-training/`. |
| [`gemini-training/`](gemini-training/OKF.md) | 20 | Synchronized Markdown mirrors for all Google Gemini and Gemma engineering guides in `gemini-training/`. |
| [`personal-services/`](personal-services/OKF.md) | 0 | Synchronized Markdown mirrors for all 0 personal AI training pages in `personal-services/`. |
| [`pricing/`](pricing/OKF.md) | 6 | Synchronized Markdown mirrors for the 6 Purchasing Power Parity regional tier HTML pages in `pricing/`. |

## Detailed File Inventory

| File | Type | Size / Lines | In-Context Details & Cross-References |
| :--- | :---: | :---: | :--- |
| [`404.md`](404.md) | Markdown | 843 B / 19L | Heading: "404 - Context Window Exhausted"; 1 H2 section(s), 120 words |
| [`all-business-services.md`](all-business-services.md) | Markdown | 7.7 KB / 173L | Heading: "Business AI"; 4 H2 section(s), 891 words |
| [`articles.md`](articles.md) | Markdown | 15.9 KB / 284L | Heading: "Thomas Cherickal - Articles & Case Studies"; 15 H2 section(s), 1,881 words |
| [`contact.md`](contact.md) | Markdown | 2.0 KB / 37L | Heading: "Thomas Cherickal - Start an AI Transformation"; 4 H2 section(s), 217 words |
| [`development-pricing.md`](development-pricing.md) | Markdown | 9.4 KB / 181L | Heading: "Development Pricing: Python AI, Go Cloud & Rust Systems"; 7 H2 section(s), 1,522 words |
| [`expertise.md`](expertise.md) | Markdown | 5.4 KB / 129L | Heading: "Thomas Cherickal - Generative AI Architecture, AI Agent Mastery & Tech Stack"; 4 H2 section(s), 749 words |
| [`faqs.md`](faqs.md) | Markdown | 68.1 KB / 1526L | Heading: "Thomas Cherickal - Frequently Asked Questions"; 2 H2 section(s), 9,568 words |
| [`go-cloud-engineer.md`](go-cloud-engineer.md) | Markdown | 9.5 KB / 183L | Heading: "Go Cloud AI Engineer"; 7 H2 section(s), 1,374 words |
| [`guarantees.md`](guarantees.md) | Markdown | 7.5 KB / 85L | Heading: "Trust Guarantees & Payment Structure"; 6 H2 section(s), 1,143 words |
| [`home.md`](home.md) | Markdown | 10.3 KB / 165L | Heading: "Thomas Cherickal"; 13 H2 section(s), 1,102 words |
| [`parity-pricing.md`](parity-pricing.md) | Markdown | 7.1 KB / 48L | Heading: "Country-Wise Parity Pricing (195 Countries)"; 7 H2 section(s), 691 words |
| [`python-ai-engineer.md`](python-ai-engineer.md) | Markdown | 9.5 KB / 180L | Heading: "Python AI Engineer"; 7 H2 section(s), 1,338 words |
| [`rust-systems-engineer.md`](rust-systems-engineer.md) | Markdown | 10.0 KB / 194L | Heading: "Rust Systems AI Engineer"; 7 H2 section(s), 1,431 words |
| [`training-pricing.md`](training-pricing.md) | Markdown | 2.7 KB / 53L | Heading: "Thomas Cherickal - Generative AI Packages & Transparent Pricing"; 5 H2 section(s), 363 words |
| [`writing.md`](writing.md) | Markdown | 11.7 KB / 124L | Heading: "Thomas Cherickal - Publications & Long-Form Works"; 3 H2 section(s), 1,168 words |

## Context & Cross-References

- Root Directory: [`OKF.md`](../OKF.md)
- Canonical Specification: [`AGENTS.md`](../AGENTS.md) (`CLAUDE.md` and `GEMINI.md` symlink to `AGENTS.md`)
- Repository Telemetry: [`METRICS.md`](../METRICS.md)
- Related: [Repository Root](../OKF.md) - Repository Root & Web Portal Hub
- Related: [`python/`](../python/OKF.md) - Repository Python Automation & Build Tooling
- Related: [`md-html-sync/business-services/`](../md-html-sync/business-services/OKF.md) - Business Services Markdown Mirrors
- Related: [`md-html-sync/personal-services/`](../md-html-sync/personal-services/OKF.md) - Personal Services Markdown Mirrors
- Related: [`md-html-sync/claude-training/`](../md-html-sync/claude-training/OKF.md) - Claude Training Markdown Mirrors
- Related: [`md-html-sync/gemini-training/`](../md-html-sync/gemini-training/OKF.md) - Gemini Training Markdown Mirrors
- Related: [`md-html-sync/pricing/`](../md-html-sync/pricing/OKF.md) - PPP Tier Pages Markdown Mirrors
