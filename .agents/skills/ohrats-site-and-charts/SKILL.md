---
name: ohrats-site-and-charts
description: Design and build the public Water website (water.ohrats.party, scripts/publish/build_site.py, site_shell.html, site_charts.py) and its inline SVG charts. Use whenever editing the landing page, benchmarks page, navigation, or public charts.
---

# OhRats Site and Public Charts

Read the real source templates before editing any public OhRats page:
- `/Users/fern/Projects/OhRats-Technologies/ui/css/tokens.css`
- `/Users/fern/Projects/OhRats-Technologies/ui/css/header.css`
- `/Users/fern/Projects/OhRats-Technologies/ui/css/info.css`
- `/Users/fern/Projects/OhRats-Technologies/site/templates/partials/nav.html`
- `/Users/fern/Projects/OhRats-Technologies/site/templates/partials/hf_icon.html`
- `/Users/fern/Projects/OhRats-Technologies/site/templates/blog_post.html`
- `/Users/fern/Projects/OhRats-Technologies/WakeBar/site/index.html`

Reuse shared primitives instead of inventing components:
- Header/nav: `.site-nav`, `.desktop-menu`, `.menu-item`, `.menu-number`, `.menu-label`, `.cta-buttons`, `.github-link`, `.hf-link`, `.or-button`.
- Info badges/callouts: `.or-info-wrap`, `.or-info-btn`, `.or-info-tip[popover]`, `.or-info-tip-body`, `.or-info-tip-title` (from `OhRats-Technologies/ui/css/info.css`, originally from `web/styles/water.css`).
- Spacing: use `--or-space-xs/sm/md/lg/xl` tokens. Do not invent asymmetric magic-number paddings (like `0.35rem 1.25rem 1rem`) or arbitrary `max-width` caps (like `62ch`/`52ch` or `--or-measure`) on full-width content.

## Layout rules

1. **Landing page (`/`): one calm screen (WakeBar standard).**
   - Full-viewport hero only (`min-height: calc(100svh - 4rem)`). Do not stack extra scroll bands, benchmark tables, or command blocks below the fold.
   - Left column: short dual-color headline (`Main phrase <span class="muted">secondary phrase.</span>`, matching RC/OhRats `v1/landing.css`), one-line lede, one primary button, one copyable install command, one tiny mono platform line (`Open source / Linux (NVIDIA) / macOS (Apple silicon)` — only list backends that actually exist in `water/targets/`).
   - Right column: one calm framed visual (`fit_plate`), never a wall of KPI rows or text tables.
   - Split CSS into `HOME_STYLE` and `BENCH_STYLE` so `/` ships zero unused benchmarks styles.
   - Never narrate internal plumbing in user-facing copy (e.g. `"generated from raw JSON results"`, `"pure inline SVG"`, `"local eval packs"`).
2. **Header.**
   - Left: logo + at most two numbered links (`01 Benchmarks`, `02 Blog`).
   - Right: theme toggle, GitHub icon, official monochrome Hugging Face icon (from `hf_icon.html`), and one top-right `.or-button` CTA (`Paper`).
3. **Subpages (`/benchmarks/`).**
   - Full-width `max-width: 1400px` layout with the official OhRats sticky right sidebar (`.blog-sidebar` / `.blog-toc` `ON THIS PAGE` + `.blog-action-btn` stack + animated `.blog-sidebar-title`). No horizontal jump strips.
   - Separate sections with whitespace, not divider spam. Avoid AI-template 3-column methodology footers (`Protocol / Scope / Data`).
   - Keep raw reference tables collapsed inside `<details>`.
   - Put chart notes inside the same uniform `(i)` info popover next to every plate title — never mix footers on some plates and none on others.

## Public chart rules

1. **Published packs only.** Never plot or cite replaced, older, or unpublished packs (e.g. `prev 3.0b`, `previous 12.7 GB pack`) on public charts or footnotes.
2. **Never mix incomparable series on one scatter plot.** Use grouped, fastest-to-slowest horizontal bars or separate panels with one clear question per chart.
3. **Bars: one uniform color, numbers only.** Never mix bar colors without a legend, and never mash pack sizes, CLI flags (`--cpu-embed`), or prose notes next to bar values (`100 prior 12.7 GB pack`). Put concise caveats in the plate's `(i)` popover.
4. **Curve labels: readable and clear of lines.** Render point labels in `var(--or-text)` with a `var(--or-bg)` paint-order halo placed off the curve (`above-right`, `above-left` on the last point). Never overlay orange text on an orange line. Never connect different quant families/providers (e.g. official `NVFP4` vs Unsloth GGUFs).
5. **Verify engine currency and real-world relevance.** Check `decode_backend` and source script in `benchmarks/results/*.json` before plotting speeds. Never publish retired runners, internal CI fixtures (`tests/check_decoder_gpu.py`, zeroed tables, mixed GPUs), or self-referential baselines (eager vs graphed). No area shading on plain line charts.
6. **Plain English labels once.** Standardize axes across all tabs (`KL vs BF16 (nats)`, `Size (GB)`), drop tutorializing suffixes (`SMALLER IS LEFT`, `LOWER IS BETTER`), skip redundant eyebrows/repeated per-tab footers, and avoid jargon (`Whiskers`, `Cold` -> `First run` / `Cached`).
7. **Theme tokens and real visual check before pushing.** Never use `light-dark(...)` on public OhRats pages (`theme.js` toggles `html.dark` without guaranteed `color-scheme`); use `--or-bg`, `--or-surface`, `--or-surface-hover`, `--or-text`, `--or-text-muted`, `--or-border`, `--or-border-strong`, `--or-border-subtle`, `--or-accent`. Before pushing any UI/CSS/chart change: parse all inline `<svg>`s with `xml.etree.ElementTree.fromstring`, run a word-frequency check, and capture + inspect screenshots with `Bun.WebView` (`new Bun.WebView({ width, height })`, `view.navigate(...)`, `view.click(...)`, `await view.screenshot()`, written via `Bun.write(...)` and viewed with `read_file`), including opened popovers, alternate tabs, and light/dark themes.
