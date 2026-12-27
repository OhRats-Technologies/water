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
from site_charts import decode_bars_svg, decode_m5_bars_svg, family_kl_svg, fit_plate, pareto_svg  # noqa: E402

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


COMMON_STYLE = """
        .hf-link { width: 1.5rem; height: 1.5rem; color: var(--or-text-muted); display: inline-grid; place-items: center; transition: color var(--or-theme-transition); }
        .hf-link svg { width: 1.15rem; height: 1.15rem; display: block; }
        .hf-link:hover { color: var(--or-text); }

        .chart-svg { display: block; width: 100%; height: auto; overflow: visible; }
        .svg-tick { font-family: var(--or-font-mono); font-size: 10px; fill: var(--or-text-muted); font-variant-numeric: tabular-nums; }
        .svg-val { font-family: var(--or-font-mono); font-size: 11px; font-weight: 700; fill: var(--or-text); }
        .svg-val-muted { font-family: var(--or-font-mono); font-size: 11px; font-weight: 700; fill: var(--or-text-muted); }
"""

HOME_STYLE = COMMON_STYLE + """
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
"""

BENCH_STYLE = COMMON_STYLE + """
        .bench-shell { width: 100%; max-width: 1400px; margin: 0 auto; padding: 3rem 1.5rem 4rem; display: grid; grid-template-columns: minmax(0, 1fr); gap: 3rem; align-items: start; }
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

        .plate { border: 1px solid var(--or-border); background: var(--or-bg); color: var(--or-text); display: grid; gap: var(--or-space-sm); padding: var(--or-space-md); min-width: 0; }
        .plate-head { display: flex; justify-content: space-between; align-items: center; gap: var(--or-space-sm); font-family: var(--or-font-mono); font-size: 0.76rem; letter-spacing: 0.02em; color: var(--or-text-muted); }
        .plate-title-row { display: inline-flex; align-items: center; gap: var(--or-space-xs); }
        .plate-body { min-width: 0; }
        .drawer-note { padding: var(--or-space-sm) 0 0; font-family: var(--or-font-mono); font-size: 0.74rem; line-height: 1.5; color: var(--or-text-muted); }

        /* Synced with OhRats-Technologies/ui/css/info.css */
        .or-info-wrap { display: inline-flex; align-items: center; vertical-align: middle; line-height: 0; }
        .or-info-btn {
            --or-info-clip: polygon(4px 0, 100% 0, 100% calc(100% - 4px), calc(100% - 4px) 100%, 0 100%, 0 4px);
            position: relative; width: 15px; height: 15px; padding: 0; border: 0;
            background: var(--or-border-strong, var(--or-border)); color: var(--or-text-muted);
            clip-path: var(--or-info-clip); display: inline-grid; place-items: center;
            cursor: pointer; flex-shrink: 0; transition: background-color 0.14s ease, color 0.14s ease;
        }
        .or-info-btn::before { content: ""; position: absolute; inset: 1px; z-index: -1; background: var(--or-bg); clip-path: var(--or-info-clip); transition: background-color 0.14s ease; }
        .or-info-btn:hover, .or-info-btn:focus-visible { outline: none; background: var(--or-accent); color: var(--or-accent); }
        .or-info-btn:hover::before, .or-info-btn:focus-visible::before { background: var(--or-surface-hover, var(--or-surface)); }
        .or-info-tip[popover] {
            --or-tip-clip: polygon(0 0, calc(100% - 48px) 0, calc(100% - 42px) 6px, calc(100% - 14px) 6px, 100% 20px, 100% calc(100% - 10px), calc(100% - 10px) 100%, 0 100%);
            position: fixed; inset: auto; top: calc(anchor(bottom) + 6px); left: anchor(left);
            position-try-fallbacks: flip-block, flip-inline;
            width: min(308px, calc(100vw - 24px)); padding: 0; margin: 0; border: 0;
            background: var(--or-border); color: var(--or-text); clip-path: var(--or-tip-clip);
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28); opacity: 0; transform: translateY(-4px);
            transition: opacity 0.16s ease, transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), overlay 0.16s allow-discrete, display 0.16s allow-discrete;
        }
        .or-info-tip[popover]::before {
            content: ""; position: absolute; inset: 1px; z-index: -1;
            background: linear-gradient(var(--or-border-subtle, var(--or-border)), var(--or-border-subtle, var(--or-border))) 5px 0 / 1px 100% no-repeat, var(--or-surface);
            clip-path: var(--or-tip-clip);
        }
        .or-info-tip[popover]:popover-open { opacity: 1; transform: translateY(0); }
        @starting-style { .or-info-tip[popover]:popover-open { opacity: 0; transform: translateY(-4px); } }
        @supports not (position-anchor: --a) { .or-info-tip[popover] { inset: 0; margin: auto; } }
        .or-info-tip-body { display: flex; flex-direction: column; gap: 6px; padding: 13px 16px 12px 15px; font-family: var(--or-font-sans); font-size: 12px; font-weight: 400; line-height: 1.48; letter-spacing: 0; text-transform: none; white-space: normal; color: var(--or-text); }
        .or-info-tip-title { display: block; font-family: var(--or-font-mono); font-size: 10.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--or-text); }

        .tab-bar { display: flex; flex-wrap: wrap; gap: var(--or-space-xs) var(--or-space-md); }
        .metric-toggle { display: inline-flex; gap: var(--or-space-sm); }
        .tab-btn { border: 0; background: none; padding: 0.35rem 0; border-bottom: 2px solid transparent; font-family: var(--or-font-mono); font-size: 0.74rem; letter-spacing: 0.01em; color: var(--or-text-muted); cursor: pointer; transition: color 0.15s ease, border-color 0.15s ease; }
        .tab-btn:hover { color: var(--or-text); }
        .tab-btn[aria-selected="true"], .tab-btn[aria-pressed="true"] { color: var(--or-text); border-bottom-color: var(--or-accent); }
        .tab-panel[hidden], .metric-view[hidden] { display: none; }

        .masthead { display: grid; gap: 0.65rem; padding-bottom: 0.25rem; }
        .masthead h1 { font-size: clamp(2.1rem, 4.2vw, 3.2rem); letter-spacing: -0.04em; line-height: 1; }
        .masthead p { margin-top: 0.65rem; color: var(--or-text-muted); }

        .svg-grid { stroke: var(--or-grid); stroke-width: 1; stroke-dasharray: 2 3; }
        .svg-grid-soft { stroke: var(--or-grid); stroke-width: 1; opacity: 0.5; }
        .svg-axis { stroke: var(--or-text-muted); stroke-width: 1; }
        .svg-line-muted { stroke: var(--or-text-muted); stroke-width: 1.2; opacity: 0.7; }
        .svg-axis-label { font-family: var(--or-font-mono); font-size: 10px; letter-spacing: 0.08em; fill: var(--or-text-muted); }
        .svg-pt { font-family: var(--or-font-mono); font-size: 10px; fill: var(--or-text); }
        .svg-pt-muted { font-family: var(--or-font-mono); font-size: 10px; fill: var(--or-text-muted); }
        .svg-pt-accent { font-family: var(--or-font-mono); font-size: 10.5px; font-weight: 700; fill: var(--or-text); paint-order: stroke; stroke: var(--or-bg); stroke-width: 4px; stroke-linejoin: round; }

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

        @media (max-width: 1024px) {
            .masthead { grid-template-columns: 1fr; }
        }
"""


def page(path: str, title: str, description: str, main: str, style: str) -> None:
    shell = (Path(__file__).parent / "site_shell.html").read_text(encoding="utf-8")
    if path == "benchmarks":
        shell = shell.replace('class="menu-item" href="/benchmarks/"', 'class="menu-item nav-highlight" href="/benchmarks/" aria-current="page"', 1)
    url = f"https://water.ohrats.party/{path}"
    for key, value in {"TITLE": title, "DESCRIPTION": description, "URL": url, "STYLE": style, "MAIN": main}.items():
        shell = shell.replace("{{" + key + "}}", value)
    out = SITE / path / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(shell, encoding="utf-8")
    print(out.relative_to(ROOT))


def info_tip(tip_id: str, title: str, lines: list[str]) -> str:
    body = "".join(f"<span>{escape(line)}</span>" for line in lines)
    return (
        f'<span class="or-info-wrap"><button class="or-info-btn" type="button" style="anchor-name:--info-{tip_id};" popovertarget="tip-{tip_id}" aria-label="{escape(title)} info">'
        f'<svg width="11" height="11" viewBox="0 0 11 11" fill="none" aria-hidden="true">'
        f'<rect x="4.85" y="1.75" width="1.3" height="1.3" fill="currentColor"></rect>'
        f'<rect x="4.85" y="4.5" width="1.3" height="4.75" fill="currentColor"></rect></svg></button>'
        f'<span id="tip-{tip_id}" popover="auto" class="or-info-tip" style="position-anchor:--info-{tip_id};">'
        f'<span class="or-info-tip-body"><span class="or-info-tip-title">{escape(title)}</span>'
        f'{body}</span></span></span>'
    )


def plate(pid: str, title: str, right: str, body: str, tip_lines: list[str] | None = None) -> str:
    tip_html = info_tip(pid, title, tip_lines) if tip_lines else ""
    return (
        f'<article class="plate" id="{pid}">'
        f'<header class="plate-head"><span class="plate-title-row"><span>{escape(title)}</span>{tip_html}</span><span>{escape(right)}</span></header>'
        f'<div class="plate-body">{body}</div>'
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
    mac = mac_speeds()
    mac_short = mac[0]

    home = f"""<main>
        <section class="or-hero">
            <div class="ohrats-grid"></div>
            <div class="or-hero-inner">
                <div class="or-hero-copy">
                    <h1>Big models <span class="muted">on tiny machines.</span></h1>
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
    page("", "Water | Big models on tiny machines",
         "Compress language models to fit your memory and run them fast locally.", home, HOME_STYLE)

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
            svg_t1 = pareto_svg(muse_fb, muse_base, compact=False, metric="top1")
            svg_kl = pareto_svg(muse_fb, muse_base, compact=False, metric="kl")
        else:
            svg_t1 = family_kl_svg(full, rows_by_title[full], metric="top1")
            svg_kl = family_kl_svg(full, rows_by_title[full], metric="kl")
        hidden = "" if tid == "muse" else " hidden"
        tab_panels.append(
            f'<div class="tab-panel" role="tabpanel" data-panel="{tid}"{hidden}>'
            f'<div class="metric-view" data-metric="top1"><div class="plate-body">{svg_t1}</div></div>'
            f'<div class="metric-view" data-metric="kl" hidden><div class="plate-body">{svg_kl}</div></div>'
            f'</div>'
        )
    pareto_plate = (
        f'<article class="plate" id="pareto">'
        f'<header class="plate-head">'
        f'<span class="plate-title-row"><span>Quality vs Size</span>'
        f'{info_tip("kl", "Quality vs Size", ["Held-out WikiText-2 against BF16.", "Top-1: greedy token match (higher is better).", "KL: distribution error in nats (lower is better)."])}</span>'
        f'<span class="metric-toggle" role="group" aria-label="Metric">'
        f'<button type="button" class="tab-btn metric-btn" data-metric-btn="top1" aria-pressed="true">Top-1</button>'
        f'<button type="button" class="tab-btn metric-btn" data-metric-btn="kl" aria-pressed="false">KL</button>'
        f'</span></header>'
        f'<div class="tab-bar" role="tablist" aria-label="Model families">{tab_buttons}</div>'
        f'{"".join(tab_panels)}'
        f'</article>'
    )

    speed_plate = (
        f'<article class="plate" id="speed">'
        f'<header class="plate-head">'
        f'<span class="plate-title-row"><span>Decode Speed</span>'
        f'{info_tip("speed", "Decode Speed", ["* Embeddings in system RAM.", "† Speculative drafting.", "Apple M5: Muse 30B (3.0b) in-memory runs."])}</span></header>'
        f'<div class="tab-bar" role="tablist" aria-label="Hardware">'
        f'<button type="button" role="tab" class="tab-btn" data-tab="rtx3090" aria-selected="true">RTX 3090</button>'
        f'<button type="button" role="tab" class="tab-btn" data-tab="m5" aria-selected="false">Apple M5 16 GB</button>'
        f'</div>'
        f'<div class="tab-panel" role="tabpanel" data-panel="rtx3090"><div class="plate-body">{decode_bars_svg(rows)}</div></div>'
        f'<div class="tab-panel" role="tabpanel" data-panel="m5" hidden><div class="plate-body">{decode_m5_bars_svg(mac)}</div></div>'
        f'</article>'
    )

    bench = f"""<main class="bench-shell">
        <div class="bench-main">
            <header class="masthead">
                <h1 id="bench-title">Benchmarks</h1>
                <p>KL, size, and speed for published Water quants.</p>
            </header>

            {pareto_plate}

            {speed_plate}

            <details class="raw-drawer" id="raw">
                <summary><span>Raw Table</span><span>10 families / {len(rows)} quants</span></summary>
                <div class="raw-drawer-body">
                    {quality(rows)}
                    <p class="drawer-note">WikiText-2 held-out KL vs BF16 (4,088 tokens up to 9B; 2,046 above). Not a downstream task score. * = DFlash-2 drafted.</p>
                </div>
            </details>
        </div>

        <aside class="blog-sidebar" aria-label="Benchmark navigation">
            <button type="button" class="blog-sidebar-title" id="bench-sidebar-title" aria-label="Back to top">Benchmarks</button>
            <nav class="blog-toc">
                <div class="blog-toc-label">On this page</div>
                <ul class="blog-toc-list">
                    <li class="blog-toc-item"><a href="#pareto" class="is-active">Quality vs Size</a></li>
                    <li class="blog-toc-item"><a href="#speed">Decode Speed</a></li>
                    <li class="blog-toc-item"><a href="#raw">Raw Table</a></li>
                </ul>
            </nav>
            <div class="blog-sidebar-actions">
                <a href="{GITHUB}/tree/main/benchmarks/results" class="blog-action-btn"><span>Raw JSON</span><span class="blog-action-tag">DATA</span></a>
                <a href="{GITHUB}/blob/main/paper/main.pdf" class="blog-action-btn"><span>Paper</span><span class="blog-action-tag">PDF</span></a>
                <a href="{GITHUB}" class="blog-action-btn"><span>Code</span><span class="blog-action-tag">CODE</span></a>
                <a href="https://huggingface.co/OhRats" class="blog-action-btn"><span>Models</span><span class="blog-action-tag">HF</span></a>
            </div>
        </aside>
    </main>
    <script>
        (function () {{
            Array.from(document.querySelectorAll(".plate")).forEach(function (card) {{
                var btns = Array.from(card.querySelectorAll(".tab-btn[data-tab]"));
                var panels = Array.from(card.querySelectorAll(".tab-panel"));
                btns.forEach(function (btn) {{
                    btn.addEventListener("click", function () {{
                        var target = btn.getAttribute("data-tab");
                        btns.forEach(function (b) {{ b.setAttribute("aria-selected", b === btn ? "true" : "false"); }});
                        panels.forEach(function (p) {{ p.hidden = p.getAttribute("data-panel") !== target; }});
                    }});
                }});
                var mBtns = Array.from(card.querySelectorAll(".metric-btn"));
                var mViews = Array.from(card.querySelectorAll(".metric-view"));
                mBtns.forEach(function (btn) {{
                    btn.addEventListener("click", function () {{
                        var target = btn.getAttribute("data-metric-btn");
                        mBtns.forEach(function (b) {{ b.setAttribute("aria-pressed", b === btn ? "true" : "false"); }});
                        mViews.forEach(function (v) {{ v.hidden = v.getAttribute("data-metric") !== target; }});
                    }});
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
    page("benchmarks", "Benchmarks | Water", "KL, size, and speed for published Water quants.", bench, BENCH_STYLE)


if __name__ == "__main__":
    main()
