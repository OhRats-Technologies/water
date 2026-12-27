---
name: ohrats-site-and-charts
description: Design and build the public Water website (water.ohrats.party, scripts/publish/build_site.py, site_shell.html, site_charts.py) and its inline SVG charts. Use whenever editing the landing page, benchmarks page, navigation, or public charts.
---

# OhRats Site and Public Charts

Read the real source templates before editing any public OhRats page:
- `/Users/fern/Projects/OhRats-Technologies/ui/css/header.css`
- `/Users/fern/Projects/OhRats-Technologies/site/templates/partials/nav.html`
- `/Users/fern/Projects/OhRats-Technologies/site/templates/partials/hf_icon.html`
- `/Users/fern/Projects/OhRats-Technologies/site/templates/blog_post.html`
- `/Users/fern/Projects/OhRats-Technologies/WakeBar/site/index.html`

Never invent custom nav/header CSS classes when `ohrats.css` already provides `.site-nav`, `.desktop-menu`, `.menu-item`, `.menu-number`, `.menu-label`, `.cta-buttons`, `.github-link`, `.hf-link`, and `.or-button`. Never invent custom tooltip/info boxes either: reuse Water UI's chamfered `.info-wrap` / `.info-btn` / `.info-tip[popover]` / `.info-tip-body` / `.tip-title` from `web/styles/water.css` and `web/src/components/ui.ts`.

## Layout rules

1. **Landing page (`/`): one calm screen (WakeBar standard).**
   - Full-viewport hero only (`min-height: calc(100svh - 4rem)`). Do not stack extra scroll bands, benchmark tables, or command blocks below the fold.
   - Left column: short dual-color headline (`Main phrase <span class="muted">secondary phrase.</span>`, matching RC/OhRats `v1/landing.css`), one-line lede, one primary button, one copyable install command, one tiny mono platform line (`Open source / Linux (NVIDIA) / macOS (Apple silicon)` — only list backends that actually exist in `water/targets/`).
   - Right column: one calm framed visual (`fit_plate`), never a wall of KPI rows or text tables.
   - Never narrate internal plumbing in user-facing copy (e.g. `"generated from raw JSON results"`, `"pure inline SVG"`, `"measured on the prior..."`). Show the result; link raw data quietly in the sidebar.
2. **Header.**
   - Left: logo + at most two numbered links (`01 Benchmarks`, `02 Blog`).
   - Right: theme toggle, GitHub icon, official monochrome Hugging Face icon (from `hf_icon.html`), and one top-right `.or-button` CTA (`Paper`, not `Benchmarks` or a duplicate link).
3. **Subpages (`/benchmarks/`).**
   - Full-width `max-width: 1400px` layout with the official OhRats sticky right sidebar (`.blog-sidebar` / `.blog-toc` `ON THIS PAGE` + `.blog-action-btn` stack). Do not use horizontal jump strips.
   - No divider spam: separate sections, titles, captions, and columns with whitespace. Keep borders only on outer frames and tables.
   - Keep raw reference tables collapsed inside `<details>`.

## Public chart rules

1. **Published packs only.** Never plot replaced, older, or internal ablation points (e.g. `prev 3.0b`) on public Pareto charts.
2. **Never mix incomparable series on one scatter plot.** Do not combine dense models, MoEs, drafted speeds, undrafted speeds, and `--cpu-embed` models on a single X/Y scatter. Use clean horizontal bars or separate small-multiple panels with one clear question per chart.
3. **Zero label collisions by construction.** Short labels (`3.0b`, not `Water 3.0b (published)`), explicit legend inside the plot, and bar/panel layouts where labels have guaranteed whitespace. Never connect different quant families or providers into one frontier line (e.g. official `NVFP4` vs Unsloth GGUFs).
4. **Verify engine currency and real-world relevance.** Before plotting any speedup, decode, batch, or server chart, check the `decode_backend` and source script in `benchmarks/results/*.json`. Never publish retired runners, internal CI fixtures (e.g. `tests/check_decoder_gpu.py`, zeroed tables, mixed GPUs), or self-referential baselines (e.g. ungraphed eager vs graphed Water). Do not add filled area shading to plain line charts.
5. **Say each label, unit, and hardware name once.** Standardize axes across all tabs (`KL vs BF16 (nats)`, `Size (GB)`), drop tutorializing suffixes (`SMALLER IS LEFT`, `LOWER IS BETTER`), skip redundant eyebrows/repeated per-tab footers, and avoid AI-template 3-column methodology footers (`Protocol / Scope / Data`). Remove arbitrary CSS `max-width` caps (like `62ch`/`52ch` or `--or-measure`) on full-width content.
6. **Honest numbers from JSON.** Generate every number from `benchmarks/results/*.json` (tabbed per model family when showing multiple families), mark drafted speeds and disk-streamed/offloaded setups plainly, and keep zero em dashes, zero U+00B7, zero emojis, and zero `->` arrows in rendered HTML.
7. **Validate and screenshot before pushing.** Never use `light-dark(...)` on OhRats public pages (use `var(--or-surface)` / `var(--or-bg)` / `var(--or-text)` / `var(--or-text-muted)`, because `theme.js` toggles `data-theme` without guaranteed `color-scheme`). Parse every inline `<svg>` with `xml.etree.ElementTree.fromstring`, run a word-frequency check on `site/benchmarks/index.html`, and capture + inspect a real headless Chrome screenshot (`read_file` on the PNG) for **every** UI/CSS/chart change (including opened popovers and alternate tabs).
