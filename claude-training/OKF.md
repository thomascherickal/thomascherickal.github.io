---
type: module
title: "Claude Architecture & Engineering Guides"
description: "In-depth technical engineering guides covering the Anthropic Claude ecosystem: Claude Code, Code Mode, Plugins, Apps (MCP Apps), Desktop, MCP, Projects, Artifacts, Orchestration, Local LLMs, and domain workflows."
tags: [claude-training, claude-code, mcp, plugins, orchestration]
timestamp: 2026-12-14T05:53:15Z
---

# Claude Architecture & Engineering Guides

In-depth technical engineering guides covering the Anthropic Claude ecosystem: Claude Code, Code Mode, Plugins, Apps (MCP Apps), Desktop, MCP, Projects, Artifacts, Orchestration, Local LLMs, and domain workflows.

## Live Directory Telemetry

- **Path**: `/claude-training`
- **Direct Files**: 18 (18 HTML)
- **Subdirectories**: 0
- **Total Size**: 1.80 MB | **Text/Code Lines**: 21,988
- **Primary Workflow**: Verify guide structure, unnumbered content headings, vertical Mermaid diagrams, and standard CTAs with `python3 python/run_html_tests.py`.

## Directory Role & Agent Invariants

- CRITICAL RULE: Never insert an article footer (`article-footers/`) into any `claude-training/claude-*.html` page.
- Do not create new offers, new services, or custom CTAs; use the standard `section.cta-banner` linking to `../training-pricing.html`, `../contact.html`, and Free LinkedIn Consultation.
- Refer to LLM families without version numbers in prose (Claude, Claude Opus, Claude Sonnet, Claude Haiku); version strings are allowed only in code examples or pricing tables.
- Keep all content headings (`<h2>`, `<h3>`) unnumbered (numbering belongs in ToC only), code blocks with sharp dark borders + Copy button, and Mermaid diagrams vertical (`TD`/`TB`).

## Subdirectories

Leaf directory (no child directories).

## Detailed File Inventory

| File | Type | Size / Lines | In-Context Details & Cross-References |
| :--- | :---: | :---: | :--- |
| [`claude-101.html`](claude-101.html) | HTML | 102.4 KB / 1226L | Title: "Claude 101 Architecture Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-apps.html`](claude-apps.html) | HTML | 103.0 KB / 1246L | Title: "Claude Apps &amp; MCP UI Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-artifacts.html`](claude-artifacts.html) | HTML | 104.7 KB / 1242L | Title: "Claude Artifacts Engineering Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-code-mode.html`](claude-code-mode.html) | HTML | 101.3 KB / 1221L | Title: "Claude Code Mode Sandboxing Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-code.html`](claude-code.html) | HTML | 102.7 KB / 1224L | Title: "Claude Code CLI Engineering Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-dashboards.html`](claude-dashboards.html) | HTML | 102.2 KB / 1218L | Title: "Claude Dashboards Engineering Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-design.html`](claude-design.html) | HTML | 101.6 KB / 1210L | Title: "Claude Design Systems Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-desktop.html`](claude-desktop.html) | HTML | 102.3 KB / 1211L | Title: "Claude Desktop Workflows Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-fable.html`](claude-fable.html) | HTML | 103.9 KB / 1223L | Title: "Claude Fable Creative Engine Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-local-llms.html`](claude-local-llms.html) | HTML | 102.1 KB / 1228L | Title: "Claude with Local LLMs Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-mcp.html`](claude-mcp.html) | HTML | 104.5 KB / 1244L | Title: "Claude MCP Server Architecture / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-mods.html`](claude-mods.html) | HTML | 101.6 KB / 1229L | Title: "Claude Mods Extension Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-office.html`](claude-office.html) | HTML | 102.6 KB / 1223L | Title: "Claude for Microsoft Office Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-orchestration.html`](claude-orchestration.html) | HTML | 104.3 KB / 1240L | Title: "Claude Agent Orchestration Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-plugins.html`](claude-plugins.html) | HTML | 105.8 KB / 1258L | Title: "Claude Plugins (Skills &amp; Connectors) / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-projects.html`](claude-projects.html) | HTML | 98.3 KB / 1150L | Title: "Claude Projects Context Guide / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-science.html`](claude-science.html) | HTML | 102.6 KB / 1214L | Title: "Claude for Scientific Research / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |
| [`claude-whiteboards.html`](claude-whiteboards.html) | HTML | 100.5 KB / 1181L | Title: "Claude Whiteboards Architecture / Thomas Cherickal"; JSON-LD: WebPage, Person, Organization, ImageObject |

## Context & Cross-References

- Root Directory: [`OKF.md`](../OKF.md)
- Canonical Specification: [`AGENTS.md`](../AGENTS.md) (`CLAUDE.md` and `GEMINI.md` symlink to `AGENTS.md`)
- Repository Telemetry: [`METRICS.md`](../METRICS.md)
- Related: [`data/`](../data/OKF.md) - Authoritative Data Directory (Single Source of Truth)
- Related: [`gemini-training/`](../gemini-training/OKF.md) - Google Gemini & Gemma Engineering Guides
- Related: [`md-html-sync/claude-training/`](../md-html-sync/claude-training/OKF.md) - Claude Training Markdown Mirrors
- Related: [`schema/`](../schema/OKF.md) - Structured Data & Schema.org JSON-LD Definitions
