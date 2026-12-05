---
type: module
title: "SSOT Reusable Block Templates (`*.html.j2`)"
description: "Jinja2 partial templates (`<block_name>.html.j2`) rendered by `python/ssot/render.py` when evaluating `<!--ssot:block.<block_name>-->` markers."
tags: [templates, blocks, jinja2, ssot]
timestamp: 2026-12-05T22:27:59Z
---

# SSOT Reusable Block Templates (`*.html.j2`)

Jinja2 partial templates (`<block_name>.html.j2`) rendered by `python/ssot/render.py` when evaluating `<!--ssot:block.<block_name>-->` markers.

## Live Directory Telemetry

- **Path**: `/templates/blocks`
- **Direct Files**: 4 (4 J2)
- **Subdirectories**: 0
- **Total Size**: 2.5 KB | **Text/Code Lines**: 41
- **Primary Workflow**: Add `<name>.html.j2` here and run `python3 python/ssot/render.py && python3 python/ssot/render.py --check`.

## Directory Role & Agent Invariants

- Use for repeated multi-element structures (tier cards, pricing cards, publication lists, FAQ accordions).
- Keep templates deterministic and free of emojis or em-dashes so `render.py --check` stays 100% idempotent.

## Subdirectories

Leaf directory (no child directories).

## Detailed File Inventory

| File | Type | Size / Lines | In-Context Details & Cross-References |
| :--- | :---: | :---: | :--- |
| [`guarantees_apache_rights.html.j2`](guarantees_apache_rights.html.j2) | J2 | 206 B / 5L | Text file (5 lines) |
| [`guarantees_banner.html.j2`](guarantees_banner.html.j2) | J2 | 1.8 KB / 24L | Text file (24 lines) |
| [`guarantees_comparison_rows.html.j2`](guarantees_comparison_rows.html.j2) | J2 | 282 B / 7L | Text file (7 lines) |
| [`guarantees_pillars.html.j2`](guarantees_pillars.html.j2) | J2 | 267 B / 5L | Text file (5 lines) |

## Context & Cross-References

- Parent Directory: [`templates/OKF.md`](../OKF.md)
- Root Directory: [`OKF.md`](../../OKF.md)
- Canonical Specification: [`AGENTS.md`](../../AGENTS.md) (`CLAUDE.md` and `GEMINI.md` symlink to `AGENTS.md`)
- Repository Telemetry: [`METRICS.md`](../../METRICS.md)
- Related: [`templates/`](../../templates/OKF.md) - SSOT Jinja2 Block Templates Root
- Related: [`python/ssot/`](../../python/ssot/OKF.md) - Deterministic SSOT Build & Synchronization Pipeline
- Related: [`data/`](../../data/OKF.md) - Authoritative Data Directory (Single Source of Truth)
