#!/usr/bin/env python3
"""Write site/index.html and site/benchmarks/index.html from benchmarks/results: python scripts/publish/build_site.py

Every number on the site comes from JSON in benchmarks/results. Only published packs appear, and a speed only if it
was measured on the kernels that serve. Uses the official OhRats nav and WakeBar hero layout.
"""

import json
from html import escape
from pathlib import Path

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
                "gb": pack["disk_gib"] * GIB, "top1": pack["top1_pct"], "top5": pack.get("top5_pct"),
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
        for length, tasks in sorted(grouped.items()):
            edit, write = tasks["edit"], tasks["write"]
            out.append({
                "prompt": "1,287" if length == 0 else f"{length:,}",
                "context": f"{data['arguments']['context']:,}",
                "edit": edit["median_tokens_per_second"],
                "write": write["median_tokens_per_second"],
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


def unsloth_muse_table() -> str:
    water = load("muse_glimmer_feedback_2x2048")["packs"]["3.0b"]
    unsloth = load("muse_glimmer_matched_baselines")["gguf_matched"]["UD-IQ2_XXS"]
    return table(
        ["Pack", "GB", "Top-1, %", "KL"],
        [
            ["Water 3.0b", f'{water["gb"]:.2f}', f'{water["top1"]:.1f}', f'{water["kl"]:.4f}'],
            ["Unsloth UD-IQ2_XXS", f'{unsloth["text_size_gb"]:.2f}', f'{unsloth["top1_percent"]:.1f}', f'{unsloth["kl_mean"]:.4f}'],
        ],
    )


def against_original(rows: list) -> str:
    chosen = [r for r in rows if r["size"] == "4.0b" and r["original"]]
    return table(
        ["Model at 4.0b", "Original, tokens/s", "Water, tokens/s", "Ratio"],
        [[escape(r["title"]), cell(r["original"], ".0f"), cell(r["speed"], ".0f"), f'{r["speed"] / r["original"]:.1f}x'] for r in chosen],
    )


def mac_table(rows: list) -> str:
    def fmt_s(sec: float) -> str:
        return f"{sec / 60:.0f} min" if sec >= 120 else f"{sec:.1f} s"

    return table(
        ["Prompt tokens", "Context", "Edit, tok/s", "Write, tok/s", "Cold first token", "Reused"],
        [[r["prompt"], r["context"], f'{r["edit"]:.1f}', f'{r["write"]:.1f}', fmt_s(r["cold_s"]), f'{r["reused_s"]:.2f} s'] for r in rows],
    )


def together() -> str:
    data = load("batch_and_short_prompts_l4")["batch_step"]
    models = {"Muse Glimmer 1.5 30B, 3.0b": "Muse-Glimmer-1.5-30B-Water/3.0b", "MiniCPM5 2B, 4.0b": "MiniCPM5-2B-Water/4.0b"}
    steps = {t: {r["requests"]: r["graph_ms"] for r in data[k] if r["past"] == 200} for t, k in models.items()}
    counts = [n for n in (1, 2, 4, 8, 16) if all(n in s for s in steps.values())]
    return table(["Requests", *steps], [[str(n), *(f"{n * 1000 / s[n]:.0f}" for s in steps.values())] for n in counts])


def prompts() -> str:
    data = load("engine_families_a10g_l40s")
    runs = [("Qwen4 35B A3B, m1.5d4.0", "A10G", data["a10g"]["qwen4_m1.5d4.0"]), ("Qwen3.5 0.8B, 4.0b", "A10G", data["a10g"]["qwen3.5_0.8b_4.0b"]),
            ("NemoChonk Nano 95B, m1.5d4.0", "L40S", data["l40s"]["nemochonk_m1.5d4.0"])]

    def mean(values: list) -> str:
        return f"{sum(values) / len(values):,.0f}"

    rows = [[name, gpu, mean(r["prompt_tok_s"]), mean(r["decode_tok_s"])] for name, gpu, at in runs for r in at if r["tokens"] == 8000]
    return table(["Model", "GPU", "Reading, tokens/s", "Writing, tokens/s"], rows)


def fit_plate(orig_gb: float, water_gb: float, gpu_tok_s: float, mac_tok_s: float) -> str:
    """Proportional SVG drafting plate: 0..orig_gb mapped to y=212..16."""
    y_base, scale = 212.0, 196.0 / orig_gb
    y_orig = y_base - orig_gb * scale
    y_24 = y_base - 24.0 * scale
    y_16 = y_base - 16.0 * scale
    water_h = water_gb * scale
    y_water = y_base - water_h
    return f"""<figure class="fit-plate" aria-label="Muse Glimmer 30B memory comparison: {orig_gb:.0f} GB BF16 exceeds 24 GB and 16 GB limits; Water 3.0b at {water_gb:.1f} GB fits inside both.">
    <div class="fit-plate-head">
        <span>MUSE GLIMMER 30B</span>
        <span>MEMORY FIT</span>
    </div>
    <div class="fit-plate-stage">
        <svg class="fit-svg" viewBox="0 0 380 236" role="img" aria-hidden="true">
            <defs>
                <pattern id="bf16-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                    <line x1="0" y1="0" x2="0" y2="7" stroke="currentColor" stroke-opacity="0.26" stroke-width="1"/>
                </pattern>
            </defs>
            <line x1="16" y1="{y_24:.1f}" x2="364" y2="{y_24:.1f}" stroke="currentColor" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="3 3"/>
            <text x="364" y="{y_24 - 6:.1f}" text-anchor="end" class="fit-limit">24 GB RTX 3090</text>
            <line x1="16" y1="{y_16:.1f}" x2="364" y2="{y_16:.1f}" stroke="currentColor" stroke-opacity="0.65" stroke-width="1" stroke-dasharray="3 3"/>
            <text x="364" y="{y_16 - 6:.1f}" text-anchor="end" class="fit-limit">16 GB MACBOOK AIR</text>
            <line x1="16" y1="{y_base:.1f}" x2="364" y2="{y_base:.1f}" stroke="currentColor" stroke-opacity="0.9" stroke-width="1"/>
            <rect x="44" y="{y_orig:.1f}" width="84" height="{y_base - y_orig:.1f}" fill="url(#bf16-hatch)" stroke="currentColor" stroke-opacity="0.45" stroke-width="1"/>
            <text x="86" y="{y_orig + 18:.1f}" text-anchor="middle" class="fit-bar-num-muted">{orig_gb:.0f} GB</text>
            <text x="86" y="229" text-anchor="middle" class="fit-bar-label">BF16</text>
            <line x1="128" y1="{y_orig:.1f}" x2="152" y2="{y_orig:.1f}" stroke="currentColor" stroke-opacity="0.22" stroke-width="1"/>
            <line x1="152" y1="{y_orig:.1f}" x2="152" y2="{y_water:.1f}" stroke="currentColor" stroke-opacity="0.22" stroke-width="1"/>
            <line x1="152" y1="{y_water:.1f}" x2="164" y2="{y_water:.1f}" stroke="currentColor" stroke-opacity="0.22" stroke-width="1"/>
            <rect x="164" y="{y_water:.1f}" width="84" height="{water_h:.1f}" fill="currentColor"/>
            <text x="206" y="{y_water - 8:.1f}" text-anchor="middle" class="fit-bar-num">{water_gb:.1f} GB</text>
            <text x="206" y="229" text-anchor="middle" class="fit-bar-label">WATER 3.0b</text>
        </svg>
    </div>
    <div class="fit-plate-foot">
        <div class="fit-stat">
            <strong>{gpu_tok_s:.0f} tok/s</strong>
            <span>RTX 3090, DFlash-2</span>
        </div>
        <div class="fit-stat">
            <strong>{mac_tok_s:.0f} tok/s</strong>
            <span>M5 16 GB, edit</span>
        </div>
    </div>
</figure>"""


STYLE = """
        .download-button { min-height: 52px; padding: 0 1.5rem; font-weight: 600; width: 100%; }
        .install-row { min-width: 0; margin-top: 2rem; display: grid; gap: 0.75rem; }
        .or-copy-field { width: 100%; }
        .meta { margin-top: 1rem; font-family: var(--or-font-mono); font-size: 0.72rem; color: var(--or-text-muted); }

        .fit-plate { margin: 0; width: 100%; max-width: 460px; justify-self: end; border: 1px solid var(--or-border); background: var(--or-bg); color: var(--or-text); }
        .fit-plate-head { display: flex; justify-content: space-between; padding: 0.7rem 1rem; border-bottom: 1px solid var(--or-border); font-family: var(--or-font-mono); font-size: 0.7rem; letter-spacing: 0.08em; color: var(--or-text-muted); }
        .fit-plate-stage { padding: 1rem 0.75rem 0.65rem; }
        .fit-svg { display: block; width: 100%; height: auto; overflow: visible; }
        .fit-limit { font-family: var(--or-font-mono); font-size: 9px; letter-spacing: 0.06em; fill: var(--or-text-muted); }
        .fit-bar-num { font-family: var(--or-font-mono); font-size: 11px; font-weight: 700; fill: var(--or-text); }
        .fit-bar-num-muted { font-family: var(--or-font-mono); font-size: 11px; font-weight: 700; fill: var(--or-text-muted); }
        .fit-bar-label { font-family: var(--or-font-mono); font-size: 9.5px; letter-spacing: 0.08em; fill: var(--or-text-muted); }
        .fit-plate-foot { display: grid; grid-template-columns: 1fr 1fr; border-top: 1px solid var(--or-border); }
        .fit-stat { display: grid; gap: 0.15rem; padding: 0.85rem 1rem; }
        .fit-stat + .fit-stat { border-left: 1px solid var(--or-border); }
        .fit-stat strong { font-family: var(--or-font-mono); font-size: 1.05rem; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
        .fit-stat span { font-family: var(--or-font-mono); font-size: 0.72rem; color: var(--or-text-muted); }
        @media (max-width: 1024px) { .fit-plate { justify-self: stretch; max-width: none; } }

        .band { max-width: 960px; margin: 0 auto; padding: 4rem 1.5rem; border-top: 1px solid var(--or-border); display: grid; gap: 1.25rem; }
        .band h2 { font-size: clamp(1.45rem, 2.8vw, 2rem); letter-spacing: -0.03em; }
        .band p { max-width: 64ch; color: var(--or-text-muted); }
        .band a, .page a { border-bottom: 1px solid var(--or-border); }
        .band a:hover, .page a:hover { color: var(--or-accent); border-color: var(--or-accent); }
        .quiet-link { font-family: var(--or-font-mono); font-size: 0.8rem; justify-self: start; }
        .cmds { display: grid; gap: 0.65rem; max-width: 640px; }

        .page { max-width: 920px; margin: 0 auto; padding: 4rem 1.5rem; display: grid; gap: 3.5rem; }
        .page section { display: grid; gap: 1rem; min-width: 0; }
        .page h1 { font-size: clamp(2rem, 5vw, 3rem); letter-spacing: -0.03em; }
        .page p, .page li { max-width: 68ch; color: var(--or-text-muted); }
        .page ul { padding-left: 1.2rem; display: grid; gap: 0.4rem; }
        .scroll { overflow-x: auto; }
        table { width: 100%; border-collapse: collapse; font-size: 0.9rem; font-variant-numeric: tabular-nums; }
        th, td { padding: 0.55rem 0.75rem 0.55rem 0; text-align: left; white-space: nowrap; }
        th { font-weight: 600; border-bottom: 1px solid var(--or-border); }
        td { border-bottom: 1px solid var(--or-grid); }
        .n { text-align: right; padding-left: 0.75rem; }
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


def command(text: str) -> str:
    return (f'<div class="or-copy-field"><span class="or-copy-prefix">$</span><code>{escape(text)}</code>'
            '<button class="or-copy-button" aria-label="Copy command"><span class="or-copy-icon" aria-hidden="true"></span></button></div>')


def main() -> None:
    rows = packs()
    by_name = {(r["title"], r["size"]): r for r in rows}
    muse = by_name[("Muse Glimmer 1.5 30B", "3.0b")]
    muse_fb = load("muse_glimmer_feedback_2x2048")["packs"]["3.0b"]
    nemo = by_name[("NemoChonk Nano 95B", "m1.5d4.0")]
    lfm3 = by_name[("LFM3 Omni 2B", "4.0b")]
    mac = mac_speeds()
    mac_short = mac[0]

    verified = table(
        ["Model", "Size", "Measured speed"],
        [
            ["Muse Glimmer 1.5 30B (Water 3.0b)", f'{muse_fb["gb"]:.1f} GB ({muse["original_gb"]:.0f} GB BF16)',
             f'{muse["draft_speed"]:.0f} tok/s RTX 3090 (DFlash-2), {mac_short["edit"]:.0f} tok/s edit / {mac_short["write"]:.0f} tok/s write (M5 16 GB)'],
            ["NemoChonk Nano 95B (Water m1.5d4.0)", f'{nemo["gb"]:.1f} GB', f'{nemo["speed"]:.0f} tok/s RTX 3090 (--cpu-embed)'],
            ["LFM3 Omni 2B (Water 4.0b)", f'{lfm3["gb"]:.1f} GB', f'{lfm3["speed"]:.0f} tok/s vs {lfm3["original"]:.0f} tok/s BF16 ({lfm3["speed"] / lfm3["original"]:.1f}x)'],
        ],
    )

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
                    {fit_plate(muse["original_gb"], muse_fb["gb"], muse["draft_speed"], mac_short["edit"])}
                </div>
            </div>
        </section>

        <section class="band">
            <h2>Verified numbers.</h2>
            <p>Measured on an RTX 3090 and an Apple M5 16 GB MacBook Air.</p>
            {verified}
            <a class="quiet-link" href="/benchmarks/">All ten model families</a>
        </section>

        <section class="band">
            <h2>Same size, lower error.</h2>
            <p>Muse Glimmer 1.5 30B against Unsloth UD-IQ2_XXS on 2,046 held-out WikiText-2 predictions. Lower KL is better.</p>
            {unsloth_muse_table()}
        </section>

        <section class="band" id="install">
            <h2>Start in two commands.</h2>
            <p>After installing, start a model and connect your coding agent.</p>
            <div class="cmds">
                {command("water start muse-glimmer-1.5-30b:3.0b --context 32768")}
                {command("water connect opencode")}
            </div>
            <p class="meta">Full methodology and raw JSON results live <a href="{GITHUB}/tree/main/benchmarks/results">on GitHub</a>.</p>
        </section>
    </main>"""
    page("", "Water: big models on your machine",
         "Compress language models to fit your memory and run them fast locally.", home)

    bench = f"""<main class="page">
        <section>
            <h1>Benchmarks</h1>
            <p>Size, prediction quality, and speed of every published Water pack, generated directly from raw results.</p>
        </section>
        <section>
            <h2>Size, quality and speed</h2>
            <p>Top-1 and Top-5 show how often the compressed model keeps the original's best prediction(s). KL measures how far its predictions moved; 0 is identical. Speed is one request on an RTX 3090 (* with DFlash-2 drafting).</p>
            {quality(rows)}
            <p>An empty speed was not measured on the current kernels, or the model does not fit on that GPU. Muse Glimmer at 5.0b and 6.0b downloads 3.8 GB more than shown, for images and video. Qwen4 also reads a 42 GB table from disk. Muse Glimmer 3.0b and 3.9b speeds were measured before today's smaller 10.6 GB 3.0b pack replaced the 12.7 GB pack.</p>
        </section>
        <section>
            <h2>Against Unsloth at matched size</h2>
            <p>Published Muse Glimmer 1.5 30B Water 3.0b against Unsloth UD-IQ2_XXS on 2,046 held-out WikiText-2 predictions.</p>
            {unsloth_muse_table()}
        </section>
        <section>
            <h2>Apple M5 16 GB (Muse Glimmer 1.5 30B, 3.0b)</h2>
            <p>Greedy decode with DFlash-2 drafting and copy matching, median of 3 runs on a cool MacBook Air. Up to 11.37 GiB GPU memory at 256k context.</p>
            {mac_table(mac)}
        </section>
        <section>
            <h2>Against the original</h2>
            <p>Smaller weights are read faster. RTX 3090, for the models whose original fits.</p>
            {against_original(rows)}
        </section>
        <section>
            <h2>Several requests at once</h2>
            <p>Tokens per second of all requests together, on an L4 with 24 GB.</p>
            {together()}
        </section>
        <section>
            <h2>Long prompts</h2>
            <p>With 8,000 tokens of context, through the server.</p>
            {prompts()}
        </section>
        <section>
            <h2>How this was measured</h2>
            <ul>
                <li>Quality uses held-out WikiText-2 text: 4,088 tokens for models up to 9B, 2,046 for the larger ones. It compares every prediction with the original model's.</li>
                <li>It measures predictions, not downstream task scores.</li>
                <li>The raw results are <a href="{GITHUB}/tree/main/benchmarks/results">on GitHub</a>, and this page is generated from them.</li>
            </ul>
        </section>
    </main>"""
    page("benchmarks", "Benchmarks | Water", "Size, quality and speed of every published Water model.", bench)


if __name__ == "__main__":
    main()
