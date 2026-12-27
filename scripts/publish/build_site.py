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
from site_charts import batch_svg, fit_plate, metal_svg, pareto_svg, ratio_svg, server_svg, speed_vs_size_svg  # noqa: E402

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
        .fit-plate-head { display: flex; justify-content: space-between; padding: 0.7rem 1rem; border-bottom: 1px solid var(--or-border); font-family: var(--or-font-mono); font-size: 0.7rem; letter-spacing: 0.08em; color: var(--or-text-muted); }
        .fit-plate-stage { padding: 1rem 0.75rem 0.65rem; }
        .fit-plate-foot { display: grid; grid-template-columns: 1fr 1fr; border-top: 1px solid var(--or-border); }
        .fit-stat { display: grid; gap: 0.15rem; padding: 0.85rem 1rem; }
        .fit-stat + .fit-stat { border-left: 1px solid var(--or-border); }
        .fit-stat strong { font-family: var(--or-font-mono); font-size: 1.05rem; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
        .fit-stat span { font-family: var(--or-font-mono); font-size: 0.72rem; color: var(--or-text-muted); }
        @media (max-width: 1024px) { .fit-plate { justify-self: stretch; max-width: none; } }

        .shell-band, .bench-shell { width: 100%; max-width: 1400px; margin: 0 auto; padding: 3.5rem 1.5rem; }
        .shell-band { border-top: 1px solid var(--or-border); display: grid; gap: 1.5rem; }
        .bench-shell { display: grid; gap: 1.5rem; }

        .plate-grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); border-top: 1px solid var(--or-border); border-bottom: 1px solid var(--or-border); }
        .plate-grid-3 > * + * { border-left: 1px solid var(--or-border); }
        .spec-cell { padding: 1.5rem 1.5rem 1.35rem; display: grid; gap: 0.7rem; min-width: 0; align-content: start; }
        .spec-cell:first-child { padding-left: 0; }
        .spec-kicker { font-family: var(--or-font-mono); font-size: 0.72rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--or-text-muted); }
        .spec-num { font-family: var(--or-font-mono); font-size: clamp(2rem, 3.2vw, 2.6rem); font-weight: 700; line-height: 1; letter-spacing: -0.04em; font-variant-numeric: tabular-nums; }
        .spec-bar { height: 6px; background: var(--or-grid); position: relative; }
        .spec-bar > span { display: block; height: 100%; background: var(--or-text); }
        .spec-foot { font-family: var(--or-font-mono); font-size: 0.74rem; color: var(--or-text-muted); line-height: 1.45; }

        .plate { border: 1px solid var(--or-border); background: var(--or-bg); color: var(--or-text); display: grid; grid-template-rows: auto 1fr auto; min-width: 0; }
        .plate-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; padding: 0.65rem 1rem; border-bottom: 1px solid var(--or-border); font-family: var(--or-font-mono); font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--or-text-muted); }
        .plate-body { padding: 1.15rem 1rem 0.75rem; min-width: 0; }
        .plate-foot { padding: 0.65rem 1rem; border-top: 1px solid var(--or-grid); font-family: var(--or-font-mono); font-size: 0.74rem; line-height: 1.5; color: var(--or-text-muted); }

        .plate-grid-asym { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 1.25rem; }
        .pareto-split { display: grid; grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.4fr); gap: 2.5rem; align-items: center; }
        .install-split { display: grid; grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.3fr); gap: 2.5rem; align-items: center; }
        .delta-pair { display: grid; grid-template-columns: 1fr 1fr; border-top: 1px solid var(--or-border); border-bottom: 1px solid var(--or-border); margin: 0.5rem 0; }
        .delta-pair > div { padding: 1rem 0; display: grid; gap: 0.2rem; }
        .delta-pair > div + div { padding-left: 1.25rem; border-left: 1px solid var(--or-border); }
        .delta-pair strong { font-family: var(--or-font-mono); font-size: 1.65rem; font-variant-numeric: tabular-nums; letter-spacing: -0.03em; }
        .delta-pair span { font-family: var(--or-font-mono); font-size: 0.72rem; color: var(--or-text-muted); }

        .masthead { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2rem; align-items: end; padding-bottom: 1.25rem; border-bottom: 1px solid var(--or-border); }
        .masthead h1 { font-size: clamp(2.1rem, 4.2vw, 3.2rem); letter-spacing: -0.04em; line-height: 1; }
        .masthead p { max-width: 62ch; margin-top: 0.65rem; color: var(--or-text-muted); }
        .jump-strip { display: flex; flex-wrap: wrap; gap: 0.5rem 1.25rem; font-family: var(--or-font-mono); font-size: 0.74rem; letter-spacing: 0.05em; text-transform: uppercase; color: var(--or-text-muted); }
        .jump-strip a:hover, .inline-link:hover { color: var(--or-accent); border-color: var(--or-accent); }
        .inline-link { border-bottom: 1px solid var(--or-border); font-family: var(--or-font-mono); font-size: 0.78rem; justify-self: start; }
        .cmds { display: grid; gap: 0.65rem; }
        .text-block { display: grid; gap: 0.85rem; }
        .text-block h2 { font-size: clamp(1.5rem, 2.8vw, 2.1rem); letter-spacing: -0.03em; }
        .text-block p { max-width: 52ch; color: var(--or-text-muted); }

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

        .method-cell { padding: 1.25rem 1.5rem; display: grid; gap: 0.45rem; align-content: start; }
        .method-cell:first-child { padding-left: 0; }
        .method-cell h3 { font-family: var(--or-font-mono); font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--or-text-muted); }
        .method-cell p { font-size: 0.88rem; color: var(--or-text-muted); line-height: 1.55; }
        .method-cell a { border-bottom: 1px solid var(--or-border); }

        @media (max-width: 1024px) {
            .plate-grid-asym, .pareto-split, .install-split, .masthead, .plate-grid-3 { grid-template-columns: 1fr; }
            .plate-grid-3 > * + * { border-left: 0; border-top: 1px solid var(--or-border); }
            .spec-cell, .method-cell { padding-inline: 0; }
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
    unsloth_iq2 = muse_base["gguf_matched"]["UD-IQ2_XXS"]
    nemo = by_name[("NemoChonk Nano 95B", "m1.5d4.0")]
    nemo_src_gb = load("nemochonk_nano_95b_calibration")["source_gib"] * GIB
    lfm3 = by_name[("LFM3 Omni 2B", "4.0b")]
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
                        <a class="or-button download-button" href="#install">Install Water</a>
                        {command("curl -fsSL https://water.ohrats.party/install.sh | sh")}
                    </div>
                    <p class="meta">Open source / Linux (NVIDIA) / macOS (Apple silicon)</p>
                </div>
                <div class="or-hero-visual">
                    {fit_plate(muse["original_gb"], muse_pub["gb"], muse["draft_speed"], mac_short["edit"])}
                </div>
            </div>
        </section>

        <section class="shell-band">
            <div class="plate-grid-3">
                <div class="spec-cell">
                    <span class="spec-kicker">Muse Glimmer 1.5 30B / 3.0b</span>
                    <div class="spec-num">{muse_pub["gb"]:.1f} GB</div>
                    <div class="spec-bar"><span style="width:{100.0 * muse_pub["gb"] / muse["original_gb"]:.1f}%"></span></div>
                    <p class="spec-foot">Down from {muse["original_gb"]:.0f} GB BF16. {muse["draft_speed"]:.0f} tok/s RTX 3090 (DFlash-2), {mac_short["edit"]:.0f} tok/s M5 edit.</p>
                </div>
                <div class="spec-cell">
                    <span class="spec-kicker">NemoChonk Nano 95B / m1.5d4.0</span>
                    <div class="spec-num">{nemo["gb"]:.1f} GB</div>
                    <div class="spec-bar"><span style="width:{100.0 * nemo["gb"] / nemo_src_gb:.1f}%"></span></div>
                    <p class="spec-foot">Down from {nemo_src_gb:.0f} GB MXFP4+BF16. {nemo["speed"]:.0f} tok/s RTX 3090 (--cpu-embed), 166 tok/s L40S.</p>
                </div>
                <div class="spec-cell">
                    <span class="spec-kicker">LFM3 Omni 2B / 4.0b</span>
                    <div class="spec-num">{lfm3["speed"] / lfm3["original"]:.2f}x</div>
                    <div class="spec-bar"><span style="width:{100.0 * lfm3["original"] / lfm3["speed"]:.1f}%"></span></div>
                    <p class="spec-foot">{lfm3["speed"]:.0f} vs {lfm3["original"]:.0f} tok/s uncompressed on RTX 3090. {lfm3["gb"]:.1f} GB on disk.</p>
                </div>
            </div>
            <a class="inline-link" href="/benchmarks/">Open all 6 benchmark plates</a>
        </section>

        <section class="shell-band">
            <div class="pareto-split">
                <div class="text-block">
                    <h2>Same size, lower error.</h2>
                    <p>Muse Glimmer 1.5 30B Water 3.0b against Unsloth UD-IQ2_XXS on 2,046 held-out WikiText-2 predictions. Lower KL is better.</p>
                    <div class="delta-pair">
                        <div>
                            <strong style="color: var(--or-accent);">{muse_pub["kl"]:.4f}</strong>
                            <span>Water 3.0b ({muse_pub["gb"]:.2f} GB)</span>
                        </div>
                        <div>
                            <strong>{unsloth_iq2["kl_mean"]:.4f}</strong>
                            <span>Unsloth UD-IQ2_XXS ({unsloth_iq2["text_size_gb"]:.2f} GB)</span>
                        </div>
                    </div>
                    <a class="inline-link" href="/benchmarks/#pareto">Inspect full Pareto curve</a>
                </div>
                {plate("home-pareto", "Muse Glimmer 30B", "KL vs Text GB", pareto_svg(muse_fb, muse_base, compact=True),
                       "Solid dot: published 3.0b. Hollow accent dots: eval feedback packs (3.6b, 4.0b, 4.5b). Squares: Unsloth GGUF text weights.")}
            </div>
        </section>

        <section class="shell-band" id="install">
            <div class="install-split">
                <div class="text-block">
                    <h2>Start in two commands.</h2>
                    <p>After installing, start a model and connect your coding agent. Raw JSON results live <a class="inline-link" href="{GITHUB}/tree/main/benchmarks/results">on GitHub</a>.</p>
                </div>
                <div class="cmds">
                    {command("water start muse-glimmer-1.5-30b:3.0b --context 32768")}
                    {command("water connect opencode")}
                </div>
            </div>
        </section>
    </main>"""
    page("", "Water: big models on your machine",
         "Compress language models to fit your memory and run them fast locally.", home)

    bench = f"""<main class="bench-shell">
        <header class="masthead">
            <div>
                <h1>Benchmarks</h1>
                <p>Interactive drafting plates generated directly from raw JSON measurements across 10 published model families.</p>
            </div>
            <nav class="jump-strip" aria-label="Benchmark sections">
                <a href="#pareto">01 Pareto</a>
                <a href="#speed">02 Speed</a>
                <a href="#batch">03 Batch</a>
                <a href="#metal">04 Metal</a>
                <a href="#ratio">05 Ratio</a>
                <a href="#server">06 Server</a>
                <a href="#raw">07 Raw</a>
            </nav>
        </header>

        {plate("pareto", "01 / Muse Glimmer 30B Pareto Frontier", "KL vs Text GB, 2,046 tokens",
               pareto_svg(muse_fb, muse_base, compact=False),
               "3.0b is the published pack (Qwen3.5 4B chat text; replaced 12.66 GB, KL 0.0926). Hollow dots (3.6b, 4.0b, 4.5b) are eval feedback packs. Sizes exclude vision weights. UD-Q3_K_XL ties 4.0b within 1 SE; UD-IQ4_XS edges 4.5b on mean KL.")}

        <div class="plate-grid-asym">
            {plate("speed", "02 / Decode Speed vs Pack Size", "RTX 3090, Log GB",
                   speed_vs_size_svg(rows),
                   "Lollipops link bare decode to DFlash-2 drafted speed. NemoChonk 95B runs via --cpu-embed (20.6 GB GPU weights / 27.2 GB disk). Muse 30B speeds were measured on the prior 12.66 GB 3.0b pack.")}
            {plate("ratio", "05 / Speedup vs Original BF16", "4.0b, RTX 3090",
                   ratio_svg(rows),
                   "Memory-bound models (4B, 9B) accelerate up to 2.46x. Compute-bound 0.8B pays dequant overhead (0.81x).")}
        </div>

        {plate("batch", "03 / Concurrent Batch Scaling", "NVIDIA L4 24 GB",
               batch_svg(batch_data),
               "Twin scales avoid distorting Muse Glimmer against MiniCPM5. BatchGraph past=3000 stops at 8 requests for Muse (16 not measured). MiniCPM5 scales 1,013 vs 71 tok/s eager (14.3x) at 16 requests.")}

        <div class="plate-grid-asym">
            {plate("metal", "04 / Apple M5 16 GB Context Scaling", "Muse 30B 3.0b, 3-run median + range",
                   metal_svg(mac),
                   "*Short prompts: 1,287 tokens (edit) and 231 tokens (write). Whiskers show min to max of 3 runs. Cold 261k prefill (75 min) swapped 1,366 MiB on run 0; reused prompt hits 0.66 to 1.18 s.")}
            {plate("server", "06 / 8k-Context Server Throughput", "A10G / L40S, mean of 2 runs",
                   server_svg(engine_data),
                   "Qwen4 35B A3B A10G run used zeros in place of the disk n-gram table (same work per token). Muse 30B includes DFlash-2 drafting.")}
        </div>

        <details class="raw-drawer" id="raw">
            <summary><span>07 / Raw Reference Table</span><span>10 families / {len(rows)} published packs</span></summary>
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
                <p>Every plate and table on this page is generated directly from <a href="{GITHUB}/tree/main/benchmarks/results">benchmarks/results on GitHub</a>.</p>
            </div>
        </section>
    </main>"""
    page("benchmarks", "Benchmarks | Water", "Interactive benchmark plates for every published Water model.", bench)


if __name__ == "__main__":
    main()
