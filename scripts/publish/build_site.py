#!/usr/bin/env python3
"""Write site/index.html and site/benchmarks/index.html from benchmarks/results: python scripts/publish/build_site.py

Every number on the site comes from JSON in benchmarks/results. Uses the official OhRats nav and a full-width
drafting-plate layout with inline SVG charts.
"""

import json
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from site_charts import batch_svg, decode_bars_svg, family_kl_svg, fit_plate, metal_svg, pareto_svg, ratio_svg, server_svg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results"
SITE = ROOT / "site"
GITHUB = "https://github.com/OhRats-Technologies/water"
GIB = 1.073741824

EVERETT = {"4.0b": "everett-high", "5.0b": "everett-5.0b", "6.0b": "everett-6.0b", "8.0b": "everett-8.0b"}
QWEN = {s: f"Water-{s}" for s in EVERETT}
MOE = {s: s for s in ("m1.5d4.0", "m2.0d4.0", "m3.0d4.0", "m4.0d4.0")}
MODELS = [
    ("Qwen3.5 0.8B", "Qwen3.5-0.8B", "qwen3_5_0.8b", QWEN),
    ("Qwen3.5 2B", "Qwen3.5-2B", "qwen3_5_2b", QWEN),
    ("Qwen3.5 4B", "Qwen3.5-4B", "qwen3_5_4b", QWEN),
    ("Qwen3.5 9B", "Qwen3.5-9B", "qwen3_5_9b", {"3.0b": "everett-mid", **EVERETT}),
    ("MiniCPM5 2B", "MiniCPM5-2B", "minicpm5_2b", EVERETT),
    ("LFM3 Omni 2B", "LFM3-Omni-2B", "lfm3_omni_2b", EVERETT),
    ("d1 Omni 2B", "d1-Omni-2B", "d1_omni_2b", EVERETT),
    ("Muse Glimmer 1.5 30B", "Muse-Glimmer-1.5-30B", "muse_glimmer_1_5",
     {"3.0b": "everett-mid", "3.9b": "everett-14.5g", "5.0b": "everett-18.0g", "6.0b": "everett-21.0g"}),
    ("Qwen4 35B A3B", "Qwen4-35B-A3B", "qwen4_35b_a3b", MOE),
    ("NemoChonk Nano 95B", "NemoChonk-Nano-95B", "nemochonk_nano_95b", MOE),
]
OLD_PATHS = ("static_cache_graph", "cpu_embed_eager_kv")


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def packs() -> list:
    rows = []
    for title, repo, file, names in MODELS:
        data = load(f"{file}_calibration")
        original = data.get("bf16") or {}
        for size, name in names.items():
            found = [p for p in data["packs"] if p["name"] == name or p["name"].endswith(f"-{name}")]
            if len(found) != 1:
                raise SystemExit(f"{file}: {len(found)} measurements end in {name!r}")
            pack = found[0]
            speed = None if pack.get("decode_backend") in OLD_PATHS else pack.get("meas_tok_s")
            rows.append({
                "title": title, "repo": f"https://huggingface.co/OhRats/{repo}-Water", "size": size,
                "gb": pack["disk_gib"] * GIB, "gpu_gb": (pack.get("gpu_weights_gib") or pack["disk_gib"]) * GIB,
                "top1": pack["top1_pct"], "top5": pack.get("top5_pct"),
                "kl": pack["meas_kl_nats"], "speed": speed, "draft_speed": pack.get("dflash2_tree16_tok_s"),
                "original": original.get("tok_s"), "original_gb": (original["disk_gib"] * GIB) if original.get("disk_gib") else None,
            })
    return rows


def mac_speeds() -> list:
    out = []
    for fname in ("muse_glimmer_3.0b_metal_speed_short_m5", "muse_glimmer_3.0b_metal_speed_4k_32k_m5", "muse_glimmer_3.0b_metal_speed_256k_m5"):
        data = load(fname)
        grouped = {}
        for item in data["summary"]:
            grouped.setdefault(item["length"], {})[item["task"]] = item
        runs_by = {}
        for run in data["runs"]:
            runs_by.setdefault((run["length"], run["task"]), []).append(run["tokens_per_second"])
        for length, tasks in sorted(grouped.items()):
            edit, write = tasks["edit"], tasks["write"]
            eruns, wruns = runs_by[(length, "edit")], runs_by[(length, "write")]
            label = "short*" if length == 0 else ("4k" if length == 4096 else ("32k" if length == 32768 else "261k"))
            out.append({
                "label": label,
                "edit": edit["median_tokens_per_second"], "edit_min": min(eruns), "edit_max": max(eruns),
                "write": write["median_tokens_per_second"], "write_min": min(wruns), "write_max": max(wruns),
                "cold_s": edit["first_token_seconds"][0],
                "reused_s": edit["first_token_seconds"][1],
            })
    return out


def cell(value, form: str) -> str:
    return "" if value is None else format(value, form)


def table(head: list, rows: list) -> str:
    def line(tag: str, cells: list) -> str:
        return "<tr>" + "".join(f'<{tag}{"" if i == 0 else " class=n"}>{c}</{tag}>' for i, c in enumerate(cells)) + "</tr>"

    body = "\n".join(line("td", r) for r in rows)
    return f'<div class="scroll"><table>\n<thead>{line("th", head)}</thead>\n<tbody>\n{body}\n</tbody></table></div>'


def quality(rows: list) -> str:
    out, last = [], None
    for r in rows:
        name = "" if r["title"] == last else f'<a href="{r["repo"]}">{escape(r["title"])}</a>'
        last = r["title"]
        shown = r["draft_speed"] if r["draft_speed"] else r["speed"]
        speed_txt = cell(shown, ".0f") + ("*" if r["draft_speed"] else "") if shown is not None else ""
        out.append([name, r["size"], cell(r["gb"], ".1f"), cell(r["top1"], ".1f"), cell(r["top5"], ".1f"), cell(r["kl"], ".3f"), speed_txt])
    return table(["Model", "Size", "GB", "Top-1, %", "Top-5, %", "KL", "Tokens/s"], out)


STYLE = """
        .hf-link { width: 1.5rem; height: 1.5rem; color: var(--or-text-muted); display: inline-grid; place-items: center; transition: color var(--or-theme-transition); }
        .hf-link svg { width: 1.15rem; height: 1.15rem; display: block; }
        .hf-link:hover { color: var(--or-text); }

        .download-button { min-height: 52px; padding: 0 1.5rem; font-weight: 600; width: 100%; }
        .install-row { min-width: 0; margin-top: 2rem; display: grid; gap: 0.75rem; }
        .or-copy-field { width: 100%; }
        .meta { margin-top: 1rem; font-family: var(--or-font-mono); font-size: 0.72rem; color: var(--or-text-muted); }

        .fit-plate { margin: 0; width: 100%; max-width: 460px; justify-self: end; border: 1px solid var(--or-border); background: var(--or-bg); color: var(--or-text); }
        .fit-plate-head { display: flex; justify-content: space-between; padding: 0.9rem 1rem 0; font-family: var(--or-font-mono); font-size: 0.7rem; letter-spacing: 0.08em; color: var(--or-text-muted); }
        .fit-plate-stage { padding: 0.75rem 0.75rem 0.5rem; }
        .fit-plate-foot { display: grid; grid-template-columns: 1fr 1fr; padding-bottom: 0.25rem; }
        .fit-stat { display: grid; gap: 0.15rem; padding: 0.65rem 1rem 0.8rem; }
        .fit-stat strong { font-family: var(--or-font-mono); font-size: 1.05rem; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
        .fit-stat span { font-family: var(--or-font-mono); font-size: 0.72rem; color: var(--or-text-muted); }
        @media (max-width: 1024px) { .fit-plate { justify-self: stretch; max-width: none; } }

        .shell-band, .bench-shell { width: 100%; max-width: 1400px; margin: 0 auto; padding: 3rem 1.5rem 4rem; }
        .bench-shell { display: grid; grid-template-columns: minmax(0, 1fr); gap: 3rem; align-items: start; }
        .bench-main { display: grid; gap: 1.75rem; min-width: 0; }
        .bench-main .plate, .bench-main .raw-drawer { scroll-margin-top: 5.5rem; }
        @media (min-width: 1024px) { .bench-shell { grid-template-columns: minmax(0, 1fr) 230px; } }

        .blog-sidebar { display: block; }
        .blog-sidebar-title, .blog-toc { display: none; }
        @media (min-width: 1024px) {
            .blog-sidebar { position: sticky; top: 6.5rem; align-self: start; }
            .blog-sidebar-title, .blog-toc { display: block; }
        }
        .blog-sidebar-title { display: block; width: 100%; padding: 0; margin: 0; border: 0; background: none; text-align: left; font-family: inherit; font-size: 0.92rem; font-weight: 500; line-height: 1.38; letter-spacing: -0.015em; color: var(--or-text); cursor: pointer; overflow: hidden; max-height: 0; opacity: 0; transform: translateY(-6px); pointer-events: none; transition: opacity 0.28s ease, transform 0.28s ease, max-height 0.32s ease, margin-bottom 0.32s ease, color 0.15s ease; }
        .blog-sidebar-title.is-visible { max-height: 6.5rem; margin-bottom: 1.4rem; opacity: 1; transform: translateY(0); pointer-events: auto; }
        .blog-sidebar-title:hover { color: var(--or-accent, #c95b2b); }
        .blog-toc-label { font-family: var(--or-font-mono); font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--or-text-muted); margin-bottom: 0.75rem; }
        .blog-toc-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 0.55rem; }
        .blog-toc-item a { display: block; font-size: 0.84rem; line-height: 1.4; color: var(--or-text-muted); text-decoration: none; transition: color 0.15s ease; }
        .blog-toc-item a:hover, .blog-toc-item a.is-active { color: var(--or-accent, #c95b2b); }
        .blog-sidebar-actions { margin-top: 2rem; display: flex; flex-direction: column; gap: 0.55rem; }
        .blog-action-btn { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; padding: 0.65rem 0.85rem; border: 1px solid var(--or-border); background-color: var(--or-surface); color: var(--or-text); text-decoration: none; font-size: 0.84rem; font-weight: 500; transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease; }
        .blog-action-btn:hover { border-color: var(--or-accent, #c95b2b); color: var(--or-accent, #c95b2b); }
        .blog-action-tag { font-family: var(--or-font-mono); font-size: 0.68rem; letter-spacing: 0.08em; color: var(--or-text-muted); }

        .plate-grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.5rem 2.5rem; padding-top: 0.5rem; }

        .plate { border: 1px solid var(--or-border); background: var(--or-bg); color: var(--or-text); display: grid; grid-template-rows: auto 1fr auto; min-width: 0; }
        .plate-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; padding: 1rem 1.25rem 0; font-family: var(--or-font-mono); font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--or-text-muted); }
        .plate-body { padding: 0.85rem 1rem 0.5rem; min-width: 0; }
        .plate-foot { padding: 0.35rem 1.25rem 1rem; font-family: var(--or-font-mono); font-size: 0.74rem; line-height: 1.5; color: var(--or-text-muted); }

        .tab-bar { display: flex; flex-wrap: wrap; gap: 0.25rem 1.25rem; padding: 0 1.25rem; margin-top: 0.75rem; }
        .tab-btn { border: 0; background: none; padding: 0.35rem 0; border-bottom: 2px solid transparent; font-family: var(--or-font-mono); font-size: 0.72rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--or-text-muted); cursor: pointer; transition: color 0.15s ease, border-color 0.15s ease; }
        .tab-btn:hover { color: var(--or-text); }
        .tab-btn[aria-selected="true"] { color: var(--or-text); border-bottom-color: var(--or-accent); }
        .tab-panel[hidden] { display: none; }

        .plate-grid-asym { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 1.5rem; }

        .masthead { display: grid; gap: 0.65rem; padding-bottom: 0.25rem; }
        .masthead h1 { font-size: clamp(2.1rem, 4.2vw, 3.2rem); letter-spacing: -0.04em; line-height: 1; }
        .masthead p { margin-top: 0.65rem; color: var(--or-text-muted); }
        .jump-strip { display: flex; flex-wrap: wrap; gap: 0.5rem 1.25rem; font-family: var(--or-font-mono); font-size: 0.74rem; letter-spacing: 0.05em; text-transform: uppercase; color: var(--or-text-muted); }
        .jump-strip a:hover, .inline-link:hover { color: var(--or-accent); border-color: var(--or-accent); }
        .inline-link { border-bottom: 1px solid var(--or-border); font-family: var(--or-font-mono); font-size: 0.78rem; justify-self: start; }
        .cmds { display: grid; gap: 0.65rem; }
        .text-block { display: grid; gap: 0.85rem; }
        .text-block h2 { font-size: clamp(1.5rem, 2.8vw, 2.1rem); letter-spacing: -0.03em; }
        .text-block p { color: var(--or-text-muted); }

        .chart-svg { display: block; width: 100%; height: auto; overflow: visible; }
        .svg-grid { stroke: var(--or-grid); stroke-width: 1; stroke-dasharray: 2 3; }
        .svg-grid-soft { stroke: var(--or-grid); stroke-width: 1; opacity: 0.5; }
        .svg-axis { stroke: var(--or-text-muted); stroke-width: 1; }
        .svg-line-muted { stroke: var(--or-text-muted); stroke-width: 1.2; opacity: 0.7; }
        .svg-tick { font-family: var(--or-font-mono); font-size: 10px; fill: var(--or-text-muted); font-variant-numeric: tabular-nums; }
        .svg-axis-label { font-family: var(--or-font-mono); font-size: 10px; letter-spacing: 0.08em; fill: var(--or-text-muted); }
        .svg-pt { font-family: var(--or-font-mono); font-size: 10px; fill: var(--or-text); }
        .svg-pt-muted { font-family: var(--or-font-mono); font-size: 10px; fill: var(--or-text-muted); }
        .svg-pt-accent { font-family: var(--or-font-mono); font-size: 10.5px; font-weight: 700; fill: var(--or-accent); }
        .svg-val { font-family: var(--or-font-mono); font-size: 11px; font-weight: 700; fill: var(--or-text); }
        .svg-val-muted { font-family: var(--or-font-mono); font-size: 11px; font-weight: 700; fill: var(--or-text-muted); }

        .raw-drawer { border: 1px solid var(--or-border); background: var(--or-bg); }
        .raw-drawer summary { list-style: none; cursor: pointer; display: flex; justify-content: space-between; align-items: center; padding: 0.9rem 1rem; font-family: var(--or-font-mono); font-size: 0.76rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--or-text); }
        .raw-drawer summary::-webkit-details-marker { display: none; }
        .raw-drawer summary::after { content: "+"; font-size: 1rem; color: var(--or-text-muted); }
        .raw-drawer[open] summary::after { content: "-"; }
        .raw-drawer[open] summary { border-bottom: 1px solid var(--or-border); }
        .raw-drawer-body { padding: 0.5rem 1rem 1rem; }
        .scroll { overflow-x: auto; }
        table { width: 100%; border-collapse: collapse; font-size: 0.88rem; font-variant-numeric: tabular-nums; }
        th, td { padding: 0.55rem 0.75rem 0.55rem 0; text-align: left; white-space: nowrap; }
        th { font-weight: 600; border-bottom: 1px solid var(--or-border); }
        td { border-bottom: 1px solid var(--or-grid); }
        .n { text-align: right; padding-left: 0.75rem; }

        .method-cell { padding: 0.5rem 0; display: grid; gap: 0.45rem; align-content: start; }
        .method-cell h3 { font-family: var(--or-font-mono); font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--or-text-muted); }
        .method-cell p { font-size: 0.88rem; color: var(--or-text-muted); line-height: 1.55; }
        .method-cell a { border-bottom: 1px solid var(--or-border); }

        @media (max-width: 1024px) {
            .plate-grid-asym, .masthead, .plate-grid-3 { grid-template-columns: 1fr; }
        }
"""


def page(path: str, title: str, description: str, main: str) -> None:
    shell = (Path(__file__).parent / "site_shell.html").read_text(encoding="utf-8")
    if path == "benchmarks":
        shell = shell.replace('class="menu-item" href="/benchmarks/"', 'class="menu-item nav-highlight" href="/benchmarks/" aria-current="page"', 1)
    url = f"https://water.ohrats.party/{path}"
    for key, value in {"TITLE": title, "DESCRIPTION": description, "URL": url, "STYLE": STYLE, "MAIN": main}.items():
        shell = shell.replace("{{" + key + "}}", value)
    out = SITE / path / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(shell, encoding="utf-8")
    print(out.relative_to(ROOT))


def plate(pid: str, title: str, right: str, body: str, foot: str) -> str:
    return (
        f'<article class="plate" id="{pid}">'
        f'<header class="plate-head"><span>{escape(title)}</span><span>{escape(right)}</span></header>'
        f'<div class="plate-body">{body}</div>'
        f'<footer class="plate-foot">{escape(foot)}</footer>'
        f'</article>'
    )


def command(text: str) -> str:
    return (f'<div class="or-copy-field"><span class="or-copy-prefix">$</span><code>{escape(text)}</code>'
            '<button class="or-copy-button" aria-label="Copy command"><span class="or-copy-icon" aria-hidden="true"></span></button></div>')


def main() -> None:
    rows = packs()
    by_name = {(r["title"], r["size"]): r for r in rows}
    muse = by_name[("Muse Glimmer 1.5 30B", "3.0b")]
    muse_fb = load("muse_glimmer_feedback_2x2048")
    muse_base = load("muse_glimmer_matched_baselines")
    muse_pub = muse_fb["packs"]["3.0b"]
    batch_data = load("batch_and_short_prompts_l4")
    engine_data = load("engine_families_a10g_l40s")
    mac = mac_speeds()
    mac_short = mac[0]

    home = f"""<main>
        <section class="or-hero">
            <div class="ohrats-grid"></div>
            <div class="or-hero-inner">
                <div class="or-hero-copy">
                    <h1>Big models. Your machine.</h1>
                    <p class="or-hero-lede">Water compresses language models to fit your memory and runs them fast locally.</p>
                    <div class="install-row">
                        <a class="or-button download-button" href="/benchmarks/">Explore benchmarks</a>
                        {command("curl -fsSL https://water.ohrats.party/install.sh | sh")}
                    </div>
                    <p class="meta">Open source / Linux (NVIDIA) / macOS (Apple silicon)</p>
                </div>
                <div class="or-hero-visual">
                    {fit_plate(muse["original_gb"], muse_pub["gb"], muse["draft_speed"], mac_short["edit"])}
                </div>
            </div>
        </section>
    </main>"""
    page("", "Water: big models on your machine",
         "Compress language models to fit your memory and run them fast locally.", home)

    tab_order = [
        ("muse", "Muse 30B", "Muse Glimmer 1.5 30B"),
        ("nemochonk", "NemoChonk 95B", "NemoChonk Nano 95B"),
        ("qwen4", "Qwen4 35B", "Qwen4 35B A3B"),
        ("lfm3", "LFM3 2B", "LFM3 Omni 2B"),
        ("d1", "d1 Omni 2B", "d1 Omni 2B"),
        ("minicpm5", "MiniCPM5 2B", "MiniCPM5 2B"),
        ("qwen35-9b", "Qwen3.5 9B", "Qwen3.5 9B"),
        ("qwen35-4b", "Qwen3.5 4B", "Qwen3.5 4B"),
        ("qwen35-2b", "Qwen3.5 2B", "Qwen3.5 2B"),
        ("qwen35-08b", "Qwen3.5 0.8B", "Qwen3.5 0.8B"),
    ]
    rows_by_title = {}
    for r in rows:
        rows_by_title.setdefault(r["title"], []).append(r)
    tab_buttons = "".join(
        f'<button type="button" role="tab" class="tab-btn" data-tab="{tid}" aria-selected="{"true" if tid == "muse" else "false"}">{escape(short)}</button>'
        for tid, short, _ in tab_order
    )
    tab_panels = []
    for tid, _, full in tab_order:
        if tid == "muse":
            svg = pareto_svg(muse_fb, muse_base, compact=False)
            note = "Text weights only, 2,046 held-out WikiText-2 tokens. 3.0b is published; 3.6b, 4.0b, and 4.5b are measured locally."
        else:
            fpts = rows_by_title[full]
            svg = family_kl_svg(full, fpts)
            note = f"{escape(full)}: {len(fpts)} published packs, held-out WikiText-2 KL against the original."
        hidden = "" if tid == "muse" else " hidden"
        tab_panels.append(f'<div class="tab-panel" role="tabpanel" data-panel="{tid}"{hidden}><div class="plate-body">{svg}</div><footer class="plate-foot">{note}</footer></div>')
    pareto_plate = (
        f'<article class="plate" id="pareto">'
        f'<header class="plate-head"><span>KL vs Pack Size</span><span>All 10 families</span></header>'
        f'<div class="tab-bar" role="tablist" aria-label="Model families">{tab_buttons}</div>'
        f'{"".join(tab_panels)}'
        f'</article>'
    )

    bench = f"""<main class="bench-shell">
        <div class="bench-main">
            <header class="masthead">
                <h1 id="bench-title">Benchmarks</h1>
                <p>Size, prediction error, and speed across 10 published model families, generated from raw JSON results.</p>
            </header>

            {pareto_plate}

            <div class="plate-grid-asym">
                {plate("speed", "Decode Speed (RTX 3090)", "Selected published models",
                       decode_bars_svg(rows),
                       "Bars show measured single-request decode. Muse Glimmer uses DFlash-2 drafting (measured on the prior 12.7 GB 3.0b pack). NemoChonk 95B runs with --cpu-embed.")}
                {plate("ratio", "Speedup vs Original BF16", "4.0b, RTX 3090",
                       ratio_svg(rows),
                       "Memory-bound models (4B, 9B) accelerate up to 2.46x. Compute-bound 0.8B pays dequant overhead (0.81x).")}
            </div>

            {plate("batch", "Concurrent Batch Scaling", "NVIDIA L4 24 GB",
                   batch_svg(batch_data),
                   "Twin scales avoid distorting Muse Glimmer against MiniCPM5. BatchGraph past=3000 stops at 8 requests for Muse (16 not measured). MiniCPM5 scales 1,013 vs 71 tok/s eager (14.3x) at 16 requests.")}

            <div class="plate-grid-asym">
                {plate("metal", "Apple M5 16 GB Context Scaling", "Muse 30B 3.0b, 3-run median + range",
                       metal_svg(mac),
                       "*Short prompts: 1,287 tokens (edit) and 231 tokens (write). Whiskers show min to max of 3 runs. Cold 261k prefill (75 min) swapped 1,366 MiB on run 0; reused prompt hits 0.66 to 1.18 s.")}
                {plate("server", "8k-Context Server Throughput", "A10G / L40S, mean of 2 runs",
                       server_svg(engine_data),
                       "Qwen4 35B A3B A10G run used zeros in place of the disk n-gram table (same work per token). Muse 30B includes DFlash-2 drafting.")}
            </div>

            <details class="raw-drawer" id="raw">
                <summary><span>Raw Reference Table</span><span>10 families / {len(rows)} published packs</span></summary>
                <div class="raw-drawer-body">
                    {quality(rows)}
                    <p class="plate-foot" style="border-top:0; padding-inline:0;">* Speed measured with DFlash-2 drafting. Empty speed was not measured on current kernels or exceeds 24 GB VRAM. Qwen4 reads a 42 GB n-gram table from disk. Muse 5.0b/6.0b include 3.8 GB vision weights on download.</p>
                </div>
            </details>

            <section class="plate-grid-3">
                <div class="method-cell">
                    <h3>Protocol</h3>
                    <p>Held-out WikiText-2 predictions: 4,088 tokens for models up to 9B, 2,046 tokens for larger models, compared against the original model's logits.</p>
                </div>
                <div class="method-cell">
                    <h3>Scope</h3>
                    <p>KL, Top-1, and Top-5 measure distribution preservation against the original. They are not downstream task scores for coding or math.</p>
                </div>
                <div class="method-cell">
                    <h3>Raw JSON</h3>
                    <p>Every chart and table on this page is generated directly from <a href="{GITHUB}/tree/main/benchmarks/results">benchmarks/results on GitHub</a>.</p>
                </div>
            </section>
        </div>

        <aside class="blog-sidebar" aria-label="Benchmark navigation">
            <button type="button" class="blog-sidebar-title" id="bench-sidebar-title" aria-label="Back to top">Benchmarks</button>
            <nav class="blog-toc">
                <div class="blog-toc-label">On this page</div>
                <ul class="blog-toc-list">
                    <li class="blog-toc-item"><a href="#pareto" class="is-active">Pareto Frontier</a></li>
                    <li class="blog-toc-item"><a href="#speed">Decode Speed</a></li>
                    <li class="blog-toc-item"><a href="#ratio">Speedup vs BF16</a></li>
                    <li class="blog-toc-item"><a href="#batch">Batch Scaling</a></li>
                    <li class="blog-toc-item"><a href="#metal">Apple M5 Context</a></li>
                    <li class="blog-toc-item"><a href="#server">8k Server Throughput</a></li>
                    <li class="blog-toc-item"><a href="#raw">Raw Reference Table</a></li>
                </ul>
            </nav>
            <div class="blog-sidebar-actions">
                <a href="/" class="blog-action-btn"><span>Project Page</span><span class="blog-action-tag">SITE</span></a>
                <a href="{GITHUB}/tree/main/benchmarks/results" class="blog-action-btn"><span>Raw JSON</span><span class="blog-action-tag">DATA</span></a>
                <a href="{GITHUB}/blob/main/paper/main.pdf" class="blog-action-btn"><span>Paper (Preprint)</span><span class="blog-action-tag">PDF</span></a>
                <a href="{GITHUB}" class="blog-action-btn"><span>Code</span><span class="blog-action-tag">CODE</span></a>
                <a href="https://huggingface.co/OhRats" class="blog-action-btn"><span>Models</span><span class="blog-action-tag">HF</span></a>
            </div>
        </aside>
    </main>
    <script>
        (function () {{
            var tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
            var tabPanels = Array.from(document.querySelectorAll(".tab-panel"));
            tabBtns.forEach(function (btn) {{
                btn.addEventListener("click", function () {{
                    var target = btn.getAttribute("data-tab");
                    tabBtns.forEach(function (b) {{ b.setAttribute("aria-selected", b === btn ? "true" : "false"); }});
                    tabPanels.forEach(function (p) {{ p.hidden = p.getAttribute("data-panel") !== target; }});
                }});
            }});
            if (!("IntersectionObserver" in window)) return;
            var titleEl = document.getElementById("bench-title");
            var sideTitle = document.getElementById("bench-sidebar-title");
            if (titleEl && sideTitle) {{
                sideTitle.addEventListener("click", function () {{
                    window.scrollTo({{ top: 0, behavior: "smooth" }});
                }});
                new IntersectionObserver(function (entries) {{
                    entries.forEach(function (entry) {{
                        sideTitle.classList.toggle("is-visible", !entry.isIntersecting);
                    }});
                }}, {{ rootMargin: "-72px 0px 0px 0px", threshold: 0 }}).observe(titleEl);
            }}
            var links = Array.from(document.querySelectorAll(".blog-toc-item a"));
            var map = {{}};
            links.forEach(function (a) {{ map[a.getAttribute("href").slice(1)] = a; }});
            var obs = new IntersectionObserver(function (entries) {{
                entries.forEach(function (entry) {{
                    if (entry.isIntersecting && map[entry.target.id]) {{
                        links.forEach(function (a) {{ a.classList.remove("is-active"); }});
                        map[entry.target.id].classList.add("is-active");
                    }}
                }});
            }}, {{ rootMargin: "-15% 0px -68% 0px", threshold: 0 }});
            Object.keys(map).forEach(function (id) {{
                var el = document.getElementById(id);
                if (el) obs.observe(el);
            }});
        }})();
    </script>"""
    page("benchmarks", "Benchmarks | Water", "Interactive benchmark plates for every published Water model.", bench)


if __name__ == "__main__":
    main()
