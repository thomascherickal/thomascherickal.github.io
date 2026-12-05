---
type: dataset
title: "Structured Data & Schema.org JSON-LD Definitions"
description: "Standalone JSON-LD Schema.org graphs extracted from live HTML pages to support search engines, rich snippets, and Generative Engine Optimization (GEO/AEO)."
tags: [schema, json-ld, structured-data, schema-org, geo-aeo]
timestamp: 2026-12-05T22:56:52Z
---

# Structured Data & Schema.org JSON-LD Definitions

Standalone JSON-LD Schema.org graphs extracted from live HTML pages to support search engines, rich snippets, and Generative Engine Optimization (GEO/AEO).

## Live Directory Telemetry

- **Path**: `/schema`
- **Direct Files**: 91 (91 JSON)
- **Subdirectories**: 0
- **Total Size**: 830.5 KB | **Text/Code Lines**: 18,944
- **Primary Workflow**: Live HTML `<script type="application/ld+json">` blocks are the source of truth; synchronize into `schema/` before committing via `python3 python/sync_schemas.py`.

## Directory Role & Agent Invariants

- Every HTML page maps deterministically to a JSON-LD file in `schema/` (`index.html` -> `home-schema.json`, `service-*` -> `service-*.json`, guides -> `<page>-schema.json`).
- Uses canonical author description (`Thomas Cherickal - Generative AI Consultant and The Digital Futurist.`), canonical email `thomascherickal@gmail.com`, and includes `https://dev.to/thomascherickal` in `sameAs`.

## Subdirectories

Leaf directory (no child directories).

## Detailed File Inventory

| File | Type | Size / Lines | In-Context Details & Cross-References |
| :--- | :---: | :---: | :--- |
| [`404-schema.json`](404-schema.json) | JSON | 1.1 KB / 37L | JSON-LD `@type`: WebPage, BreadcrumbList; Entity: "404 Page Not Found - Thomas Cherickal" |
| [`ai-roi-simulator-schema.json`](ai-roi-simulator-schema.json) | JSON | 14.5 KB / 336L | JSON-LD `@type`: WebPage, BreadcrumbList, SoftwareApplication, SoftwareSourceCode, FAQPage; Entity: "AI Adoption Business Case Simulator / Thomas Cherickal" |
| [`all-business-services-schema.json`](all-business-services-schema.json) | JSON | 11.6 KB / 248L | JSON-LD `@type`: CollectionPage, WebPage, BreadcrumbList, ItemList, OfferCatalog; Entity: "Business AI Services Catalog (16) / Thomas Cherickal" |
| [`articles-schema.json`](articles-schema.json) | JSON | 17.5 KB / 293L | JSON-LD `@type`: CollectionPage, BreadcrumbList, ItemList; Entity: "Featured Articles / Thomas Cherickal" |
| [`business-service-advanced-ai-agents.json`](business-service-advanced-ai-agents.json) | JSON | 6.8 KB / 150L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Advanced AI Agents: Multi-Agent Swarms, Self-Correction & Autonomou..." |
| [`business-service-agentic-assistants.json`](business-service-agentic-assistants.json) | JSON | 4.1 KB / 96L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Agentic Assistants Training / Thomas Cherickal" |
| [`business-service-ai-assisted-leads-magnet.json`](business-service-ai-assisted-leads-magnet.json) | JSON | 4.3 KB / 96L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "AI Leads Magnet & Conversion Systems / Thomas Cherickal" |
| [`business-service-ai-budget-cost-control.json`](business-service-ai-budget-cost-control.json) | JSON | 4.1 KB / 96L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "AI Budget & Cost Control / Thomas Cherickal" |
| [`business-service-ai-developer-training.json`](business-service-ai-developer-training.json) | JSON | 4.2 KB / 96L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "AI Developer Training / Thomas Cherickal" |
| [`business-service-ai-second-brain.json`](business-service-ai-second-brain.json) | JSON | 6.8 KB / 150L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "AI Second Brain / Thomas Cherickal" |
| [`business-service-claude-agents-orchestration.json`](business-service-claude-agents-orchestration.json) | JSON | 7.0 KB / 150L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Guide to AI Agent Orchestration with Claude Desktop / Thomas Cherickal" |
| [`business-service-claude-research-training.json`](business-service-claude-research-training.json) | JSON | 4.2 KB / 96L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Claude Research Training: Scientific Breakthroughs & Corporate R&D..." |
| [`business-service-competitor-research.json`](business-service-competitor-research.json) | JSON | 7.0 KB / 150L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Competitor Research & Intelligence - Service Specification / Thomas..." |
| [`business-service-continuous-learning.json`](business-service-continuous-learning.json) | JSON | 7.0 KB / 150L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Continuous Learning & Organizational Research - Service Specificati..." |
| [`business-service-gemini-research-training.json`](business-service-gemini-research-training.json) | JSON | 4.2 KB / 96L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Gemini Research Training: Scientific Breakthroughs & Corporate R&D..." |
| [`business-service-generative-ai-transformation.json`](business-service-generative-ai-transformation.json) | JSON | 7.0 KB / 150L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Generative AI Transformation - Service Specification / Thomas Cheri..." |
| [`business-service-knowledge-graphs.json`](business-service-knowledge-graphs.json) | JSON | 4.2 KB / 96L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Knowledge Graphs & GraphRAG / Thomas Cherickal" |
| [`business-service-local-ai-for-sensitive-data.json`](business-service-local-ai-for-sensitive-data.json) | JSON | 7.0 KB / 150L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Local AI for Sensitive Data - Service Specification / Thomas Cherickal" |
| [`business-service-local-llms-cost-slashing.json`](business-service-local-llms-cost-slashing.json) | JSON | 4.2 KB / 96L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Local LLMs & Cost Slashing / Thomas Cherickal" |
| [`business-service-workflow-automations.json`](business-service-workflow-automations.json) | JSON | 6.9 KB / 150L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, FAQPage; Entity: "Workflow Automations - Service Specification / Thomas Cherickal" |
| [`claude-101-schema.json`](claude-101-schema.json) | JSON | 8.1 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude: Architecture, Features & Agentic Engineering" |
| [`claude-apps-schema.json`](claude-apps-schema.json) | JSON | 8.5 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Apps (MCP Apps) Interactive UI & Workflows" |
| [`claude-artifacts-schema.json`](claude-artifacts-schema.json) | JSON | 8.3 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Artifacts: Interactive Code, Diagrams & Live Previews" |
| [`claude-code-mode-schema.json`](claude-code-mode-schema.json) | JSON | 8.4 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Code Mode: Programmatic Tool Orchestration" |
| [`claude-code-schema.json`](claude-code-schema.json) | JSON | 8.2 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Code: Terminal CLI, Agent Workflows & IDE Integration" |
| [`claude-dashboards-schema.json`](claude-dashboards-schema.json) | JSON | 8.4 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Dashboards: Executive Analytics & Live Data Visualization" |
| [`claude-design-schema.json`](claude-design-schema.json) | JSON | 8.4 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Design: UI/UX Prototyping & Design Systems" |
| [`claude-desktop-schema.json`](claude-desktop-schema.json) | JSON | 8.4 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Desktop: Native Workstation & MCP Workflows" |
| [`claude-fable-schema.json`](claude-fable-schema.json) | JSON | 8.4 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Fable: Frontier Models & Long-Horizon Reasoning" |
| [`claude-local-llms-schema.json`](claude-local-llms-schema.json) | JSON | 8.4 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Integration with Sovereign Local LLMs" |
| [`claude-mcp-schema.json`](claude-mcp-schema.json) | JSON | 8.4 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude MCP: Model Context Protocol & Custom Tool Servers" |
| [`claude-mods-schema.json`](claude-mods-schema.json) | JSON | 8.3 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Mods: Custom Extensions, Hooks & Behavior Tuning" |
| [`claude-office-schema.json`](claude-office-schema.json) | JSON | 8.4 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Office: Enterprise Spreadsheets, Decks & Document Automation" |
| [`claude-orchestration-schema.json`](claude-orchestration-schema.json) | JSON | 8.6 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Multi-Agent Swarm Orchestration" |
| [`claude-plugins-schema.json`](claude-plugins-schema.json) | JSON | 8.5 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude Plugins Architecture & Production Ecosystems" |
| [`claude-projects-schema.json`](claude-projects-schema.json) | JSON | 4.7 KB / 119L | JSON-LD `@type`: TechArticle, Article, BreadcrumbList, FAQPage; Entity: "Claude Projects: Persistent Context & Knowledge Workspaces" |
| [`claude-science-schema.json`](claude-science-schema.json) | JSON | 8.8 KB / 216L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Claude for Scientific Discovery & Quantitative Research" |
| [`claude-whiteboards-schema.json`](claude-whiteboards-schema.json) | JSON | 5.4 KB / 127L | JSON-LD `@type`: TechArticle, Article, BreadcrumbList, FAQPage; Entity: "Claude Whiteboards: Visual Architecture & Collaborative Diagramming" |
| [`contact-schema.json`](contact-schema.json) | JSON | 4.9 KB / 131L | JSON-LD `@type`: ContactPage, BreadcrumbList, ProfessionalService; Entity: "Contact & Project Intake - Thomas Cherickal / The Digital Futurist" |
| [`development-pricing-schema.json`](development-pricing-schema.json) | JSON | 21.5 KB / 400L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog, FAQPage; Entity: "Development Pricing - Python AI, Go Cloud & Rust Systems / Thomas C..." |
| [`enterprise-ai-gateway-schema.json`](enterprise-ai-gateway-schema.json) | JSON | 13.2 KB / 320L | JSON-LD `@type`: WebPage, BreadcrumbList, SoftwareApplication, SoftwareSourceCode, FAQPage; Entity: "Enterprise AI Gateway - AI Traffic Control Plane / Thomas Cherickal" |
| [`enterprise-data-guard-schema.json`](enterprise-data-guard-schema.json) | JSON | 13.6 KB / 320L | JSON-LD `@type`: WebPage, BreadcrumbList, SoftwareApplication, SoftwareSourceCode, FAQPage; Entity: "Enterprise Data Guard / Thomas Cherickal" |
| [`expertise-schema.json`](expertise-schema.json) | JSON | 10.0 KB / 227L | JSON-LD `@type`: AboutPage, BreadcrumbList, FAQPage, ItemList; Entity: "Capabilities & Tech Stack - Thomas Cherickal" |
| [`faqs-schema.json`](faqs-schema.json) | JSON | 71.6 KB / 518L | JSON-LD `@type`: FAQPage |
| [`ferrum-cpu-schema.json`](ferrum-cpu-schema.json) | JSON | 14.1 KB / 335L | JSON-LD `@type`: WebPage, BreadcrumbList, SoftwareApplication, SoftwareSourceCode, FAQPage; Entity: "Ferrum SLM Studio (CPU) / Thomas Cherickal" |
| [`ferrum-gpu-schema.json`](ferrum-gpu-schema.json) | JSON | 13.6 KB / 335L | JSON-LD `@type`: WebPage, BreadcrumbList, SoftwareApplication, SoftwareSourceCode, FAQPage; Entity: "Ferrum SLM Studio (GPU) / Thomas Cherickal" |
| [`go-cloud-engineer-schema.json`](go-cloud-engineer-schema.json) | JSON | 13.2 KB / 274L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, ProfessionalService, ItemList; Entity: "Go Cloud AI Engineer / Thomas Cherickal" |
| [`google-ai-studio-schema.json`](google-ai-studio-schema.json) | JSON | 8.3 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Google AI Studio: Rapid Prototyping and System Instructions" |
| [`google-antigravity-chat-schema.json`](google-antigravity-chat-schema.json) | JSON | 8.4 KB / 222L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Google Antigravity Chat: Agentic Workspace Conversations and Tool O..." |
| [`google-antigravity-ide-schema.json`](google-antigravity-ide-schema.json) | JSON | 8.5 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Google Antigravity IDE: Autonomous Multi-Agent Development" |
| [`google-deep-research-schema.json`](google-deep-research-schema.json) | JSON | 8.4 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Google Deep Research: Autonomous Multi-Step Web and Corpus Synthesis" |
| [`google-deepmind-schema.json`](google-deepmind-schema.json) | JSON | 8.2 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Google DeepMind: Frontier AI Research, Element Models and Scientifi..." |
| [`google-gemini-101-schema.json`](google-gemini-101-schema.json) | JSON | 8.2 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Google Gemini: Frontier Multimodal Architecture" |
| [`google-gemini-4-argon-schema.json`](google-gemini-4-argon-schema.json) | JSON | 8.3 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Argon: Frontier Reasoning and Long-Horizon Agents" |
| [`google-gemini-4-carbon-schema.json`](google-gemini-4-carbon-schema.json) | JSON | 8.4 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Carbon: Deep Thinking and Long-Horizon Autonomous Agents" |
| [`google-gemini-4-helium-schema.json`](google-gemini-4-helium-schema.json) | JSON | 8.4 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Helium: The Next-Generation Flash-Lite Architecture Preview" |
| [`google-gemini-4-hydrogen-schema.json`](google-gemini-4-hydrogen-schema.json) | JSON | 8.4 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Hydrogen: Fast Flash Foundation and High-Throughput Swarms" |
| [`google-gemini-4-krypton-schema.json`](google-gemini-4-krypton-schema.json) | JSON | 8.5 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Krypton: Next-Generation Frontier Architecture Preview" |
| [`google-gemini-4-neon-schema.json`](google-gemini-4-neon-schema.json) | JSON | 8.2 KB / 222L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Neon: Reasoning, Coding, and 24/7 Agentic Assistants" |
| [`google-gemini-desktop-schema.json`](google-gemini-desktop-schema.json) | JSON | 8.4 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Desktop: Computer Use and Operating System Automation" |
| [`google-gemini-notebook-schema.json`](google-gemini-notebook-schema.json) | JSON | 8.5 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Notebook and Deep Research Grounding" |
| [`google-gemini-skills-schema.json`](google-gemini-skills-schema.json) | JSON | 8.3 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Skills: Reusable Agentic Capabilities and Workflow Modules" |
| [`google-gemini-spark-schema.json`](google-gemini-spark-schema.json) | JSON | 8.4 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Gemini Spark: Lightweight High-Throughput Inference and Always-On A..." |
| [`google-gemma-local-models-schema.json`](google-gemma-local-models-schema.json) | JSON | 8.3 KB / 222L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Google Gemma Local Models: A Practical Guide" |
| [`google-multimodality-schema.json`](google-multimodality-schema.json) | JSON | 8.5 KB / 221L | JSON-LD `@type`: TechArticle, Article, LearningResource, BreadcrumbList, FAQPage; Entity: "Google Multimodality: Creative Generative Ecosystem" |
| [`guarantees-schema.json`](guarantees-schema.json) | JSON | 6.2 KB / 167L | JSON-LD `@type`: WebPage, AboutPage, BreadcrumbList, Service, ItemList; Entity: "Service Guarantees & Zero-Risk Terms / Thomas Cherickal" |
| [`home-schema.json`](home-schema.json) | JSON | 10.4 KB / 265L | JSON-LD `@type`: WebSite, Organization, ProfilePage, ImageObject, Person; Entity: "Thomas Cherickal - The Digital Futurist" |
| [`parity-pricing-schema.json`](parity-pricing-schema.json) | JSON | 4.3 KB / 115L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog; Entity: "Country-Wise Parity Pricing (195 Countries) / The Digital Futurist" |
| [`portfolio-demo-data-guard-admin-index-schema.json`](portfolio-demo-data-guard-admin-index-schema.json) | JSON | 5.7 KB / 158L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "Enterprise Data Guard - WebAssembly Admin Control Centre Demo" |
| [`portfolio-demo-data-guard-index-schema.json`](portfolio-demo-data-guard-index-schema.json) | JSON | 5.7 KB / 157L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "Enterprise Data Guard - Zero-Trust WebAssembly Prompt Scanner Demo" |
| [`portfolio-demo-ferrum-cpu-index-schema.json`](portfolio-demo-ferrum-cpu-index-schema.json) | JSON | 5.6 KB / 157L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "Ferrum SLM (CPU) - Minimal WebAssembly Inference Demo" |
| [`portfolio-demo-ferrum-cpu-studio-index-schema.json`](portfolio-demo-ferrum-cpu-studio-index-schema.json) | JSON | 5.7 KB / 158L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "Ferrum SLM Studio (CPU) - Full WebAssembly Studio Demo" |
| [`portfolio-demo-ferrum-gpu-index-schema.json`](portfolio-demo-ferrum-gpu-index-schema.json) | JSON | 5.7 KB / 158L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "Ferrum SLM (GPU) - Minimal WebGPU WGSL Inference Demo" |
| [`portfolio-demo-ferrum-gpu-studio-index-schema.json`](portfolio-demo-ferrum-gpu-studio-index-schema.json) | JSON | 5.7 KB / 159L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "Ferrum SLM Studio (GPU) - Full WebGPU Studio Demo" |
| [`portfolio-demo-go-ai-gateway-index-schema.json`](portfolio-demo-go-ai-gateway-index-schema.json) | JSON | 5.8 KB / 158L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "Enterprise AI Gateway - Live Go WebAssembly Control Plane Demo" |
| [`portfolio-demo-julia-roi-index-schema.json`](portfolio-demo-julia-roi-index-schema.json) | JSON | 5.7 KB / 157L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "AI Adoption Business Case Simulator - 5-Lens Forecasting Dashboard" |
| [`portfolio-demo-julia-roi-lab-schema.json`](portfolio-demo-julia-roi-lab-schema.json) | JSON | 5.7 KB / 157L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "AI Adoption Business Case Simulator - Interactive What-If Sliders Lab" |
| [`portfolio-demo-valkyrie-agent-studio-index-schema.json`](portfolio-demo-valkyrie-agent-studio-index-schema.json) | JSON | 5.8 KB / 159L | JSON-LD `@type`: WebPage, BreadcrumbList, WebApplication, SoftwareApplication, Person; Entity: "Valkyrie Agent Studio - 240-Agent Browser Sandbox Demo" |
| [`portfolio-index-schema.json`](portfolio-index-schema.json) | JSON | 15.1 KB / 426L | JSON-LD `@type`: Person, Organization, WebSite, ProfilePage, CollectionPage; Entity: "Thomas Cherickal" |
| [`pricing-tier-1-usa-uk-eu-100-schema.json`](pricing-tier-1-usa-uk-eu-100-schema.json) | JSON | 7.7 KB / 154L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog, FAQPage; Entity: "Services Pricing & Engagement Packages - Thomas Cherickal" |
| [`pricing-tier-2-brazil-malaysia-75-schema.json`](pricing-tier-2-brazil-malaysia-75-schema.json) | JSON | 7.7 KB / 154L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog, FAQPage; Entity: "Services Pricing & Engagement Packages - Thomas Cherickal" |
| [`pricing-tier-3-india-egypt-50-schema.json`](pricing-tier-3-india-egypt-50-schema.json) | JSON | 7.7 KB / 154L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog, FAQPage; Entity: "Services Pricing & Engagement Packages - Thomas Cherickal" |
| [`pricing-tier-4-tech-startups-50-schema.json`](pricing-tier-4-tech-startups-50-schema.json) | JSON | 7.7 KB / 154L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog, FAQPage; Entity: "Services Pricing & Engagement Packages - Thomas Cherickal" |
| [`pricing-tier-5-colleges-non-profits-25-schema.json`](pricing-tier-5-colleges-non-profits-25-schema.json) | JSON | 7.7 KB / 154L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog, FAQPage; Entity: "Services Pricing & Engagement Packages - Thomas Cherickal" |
| [`pricing-tier-6-crisis-affected-10-schema.json`](pricing-tier-6-crisis-affected-10-schema.json) | JSON | 7.7 KB / 154L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog, FAQPage; Entity: "Services Pricing & Engagement Packages - Thomas Cherickal" |
| [`python-ai-engineer-schema.json`](python-ai-engineer-schema.json) | JSON | 13.3 KB / 274L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, ProfessionalService, ItemList; Entity: "Python AI Engineer / Thomas Cherickal" |
| [`rust-systems-engineer-schema.json`](rust-systems-engineer-schema.json) | JSON | 13.9 KB / 281L | JSON-LD `@type`: WebPage, BreadcrumbList, Service, ProfessionalService, ItemList; Entity: "Rust Systems AI Engineer / Thomas Cherickal" |
| [`the-intelligence-repository-schema.json`](the-intelligence-repository-schema.json) | JSON | 10.4 KB / 272L | JSON-LD `@type`: WebPage, BreadcrumbList, SoftwareApplication, SoftwareSourceCode, FAQPage; Entity: "The Intelligence Repository / Thomas Cherickal" |
| [`training-pricing-schema.json`](training-pricing-schema.json) | JSON | 6.6 KB / 133L | JSON-LD `@type`: WebPage, BreadcrumbList, OfferCatalog; Entity: "Services Pricing & Engagement Packages - Thomas Cherickal" |
| [`valkyrie-studio-schema.json`](valkyrie-studio-schema.json) | JSON | 14.6 KB / 336L | JSON-LD `@type`: WebPage, BreadcrumbList, SoftwareApplication, SoftwareSourceCode, FAQPage; Entity: "Valkyrie Agent Studio / Thomas Cherickal" |
| [`writing-schema.json`](writing-schema.json) | JSON | 27.6 KB / 748L | JSON-LD `@type`: CollectionPage, BreadcrumbList, Book, ItemList; Entity: "Publications - Thomas Cherickal" |

## Context & Cross-References

- Root Directory: [`OKF.md`](../OKF.md)
- Canonical Specification: [`AGENTS.md`](../AGENTS.md) (`CLAUDE.md` and `GEMINI.md` symlink to `AGENTS.md`)
- Repository Telemetry: [`METRICS.md`](../METRICS.md)
- Related: [Repository Root](../OKF.md) - Repository Root & Web Portal Hub
- Related: [`business-services/`](../business-services/OKF.md) - Enterprise & Business AI Services Catalog (16 Services)
- Related: [`personal-services/`](../personal-services/OKF.md) - Personal AI Training Services Catalog (0 Services)
- Related: [`claude-training/`](../claude-training/OKF.md) - Claude Architecture & Engineering Guides
- Related: [`gemini-training/`](../gemini-training/OKF.md) - Google Gemini & Gemma Engineering Guides
- Related: [`python/`](../python/OKF.md) - Repository Python Automation & Build Tooling
