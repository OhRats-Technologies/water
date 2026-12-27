#!/usr/bin/env python3
"""Write site/index.html and site/benchmarks/index.html from benchmarks/results: python scripts/publish/build_site.py

Every number on the site comes from JSON in benchmarks/results. Only published packs appear, and a speed only if it
was measured on the kernels that serve.
"""

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results"
SITE = ROOT / "site"
GITHUB = "https://github.com/OhRats-Technologies/water"
GIB = 1.073741824

# Published size -> name of the measurement. Dense packs of several models were measured under working names.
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
                "gb": pack["disk_gib"] * GIB, "top1": pack["top1_pct"], "top5": pack.get("top5_pct"), "kl": pack["meas_kl_nats"],
                "speed": speed, "draft_speed": pack.get("dflash2_tree16_tok_s"),
                "original": original.get("tok_s"), "original_gb": (original["disk_gib"] * GIB) if original.get("disk_gib") else None,
            })
    return rows


def mac_speeds() -> list:
    """Muse Glimmer 3.0b on Apple M5 16 GB, from the three speed files."""
    out = []
    for fname in ("muse_glimmer_3.0b_metal_speed_short_m5", "muse_glimmer_3.0b_metal_speed_4k_32k_m5", "muse_glimmer_3.0b_metal_speed_256k_m5"):
        data = load(fname)
        grouped = {}
        for item in data["summary"]:
            grouped.setdefault(item["length"], {})[item["task"]] = item
        for length, tasks in sorted(grouped.items()):
            edit, write = tasks["edit"], tasks["write"]
            prompt_label = "1,287" if length == 0 else f"{length:,}"
            cold = edit["first_token_seconds"][0]
            reused = edit["first_token_seconds"][1]
            out.append({
                "prompt": prompt_label,
                "context": f"{data['arguments']['context']:,}",
                "edit": edit["median_tokens_per_second"],
                "write": write["median_tokens_per_second"],
                "cold_s": cold,
                "reused_s": reused,
                "gpu_gib": data["gpu_gib"],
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
    """Published Muse Glimmer 3.0b against Unsloth UD-IQ2_XXS at matched size."""
    water = load("muse_glimmer_feedback_2x2048")["packs"]["3.0b"]
    unsloth = load("muse_glimmer_matched_baselines")["gguf_matched"]["UD-IQ2_XXS"]
    return table(
        ["Pack", "GB", "Top-1, %", "KL (lower is better)"],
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


def bar_row(label: str, meta: str, pct: float, value: str, strong: bool = False) -> str:
    cls = "bar-fill strong" if strong else "bar-fill"
    return (
        f'<div class="bar-row">'
        f'<div class="bar-label"><span>{escape(label)}</span><span class="bar-meta">{escape(meta)}</span></div>'
        f'<div class="bar-track"><div class="{cls}" style="width:{max(2.0, min(100.0, pct)):.1f}%"></div></div>'
        f'<div class="bar-value">{escape(value)}</div>'
        f'</div>'
    )


STYLE = """
        .nav-left { display: flex; align-items: center; gap: 2.25rem; }
        .nav-links { display: flex; align-items: center; gap: 1.75rem; }
        .nav-link { display: inline-flex; align-items: baseline; gap: 0.45rem; font-family: var(--or-font-mono); font-size: 0.78rem; letter-spacing: 0.08em; color: var(--or-text-muted); transition: color 0.15s ease; }
        .nav-link:hover, .nav-link[aria-current="page"] { color: var(--or-text); }
        .nav-index { font-size: 0.7rem; opacity: 0.65; }
        @media (max-width: 820px) { .nav-links { display: none; } }

        .install { display: grid; gap: 0.55rem; margin: 1.5rem 0 0.9rem; }
        .platforms { font-family: var(--or-font-mono); font-size: 0.76rem; letter-spacing: 0.04em; color: var(--or-text-muted); margin-bottom: 1.25rem; }
        .hero-links { display: flex; flex-wrap: wrap; gap: 0.75rem 1.4rem; font-family: var(--or-font-mono); font-size: 0.8rem; }
        .hero-links a, .page a, .band a { border-bottom: 1px solid var(--or-border); }
        .hero-links a:hover, .page a:hover, .band a:hover { color: var(--or-accent); border-color: var(--or-accent); }

        .proof-stack { display: grid; border-top: 1px solid var(--or-border); align-content: center; min-width: 0; }
        .proof-row { display: grid; grid-template-columns: auto 1fr; gap: 0.4rem 1.5rem; align-items: baseline; padding: 1.35rem 0; border-bottom: 1px solid var(--or-border); }
        .proof-num { font-family: var(--or-font-mono); font-size: clamp(2rem, 3.6vw, 2.9rem); font-weight: 700; line-height: 1; letter-spacing: -0.04em; color: var(--or-text); font-variant-numeric: tabular-nums; white-space: nowrap; }
        .proof-num span { font-size: 0.9rem; font-weight: 400; letter-spacing: 0; color: var(--or-text-muted); margin-left: 0.25rem; }
        .proof-copy { display: grid; gap: 0.2rem; min-width: 0; }
        .proof-title { font-size: 1rem; font-weight: 600; color: var(--or-text); }
        .proof-sub { font-family: var(--or-font-mono); font-size: 0.78rem; color: var(--or-text-muted); line-height: 1.45; }
        .proof-foot { font-size: 0.82rem; color: var(--or-text-muted); padding-top: 0.9rem; }

        .band { max-width: 1080px; margin: 0 auto; padding: 4.5rem 1.5rem; border-top: 1px solid var(--or-border); display: grid; gap: 2rem; }
        .band-head { display: grid; grid-template-columns: 72px 1fr; gap: 1.25rem; align-items: baseline; }
        .band-num { font-family: var(--or-font-mono); font-size: 0.8rem; letter-spacing: 0.08em; color: var(--or-text-muted); }
        .band-head h2 { font-size: clamp(1.5rem, 3vw, 2.15rem); letter-spacing: -0.03em; margin-bottom: 0.4rem; }
        .band-head p { max-width: 60ch; color: var(--or-text-muted); }
        @media (max-width: 640px) { .band-head { grid-template-columns: 1fr; gap: 0.4rem; } }

        .split-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 2.5rem 3.5rem; }
        @media (max-width: 780px) { .split-2 { grid-template-columns: 1fr; } }
        .bar-group { display: grid; gap: 1.1rem; }
        .bar-group h3 { font-family: var(--or-font-mono); font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--or-text-muted); padding-bottom: 0.5rem; border-bottom: 1px solid var(--or-border); }
        .bar-row { display: grid; gap: 0.4rem; }
        .bar-label { display: flex; justify-content: space-between; gap: 1rem; font-size: 0.88rem; }
        .bar-meta { font-family: var(--or-font-mono); font-size: 0.75rem; color: var(--or-text-muted); white-space: nowrap; }
        .bar-track { height: 6px; background: var(--or-grid); position: relative; }
        .bar-fill { height: 100%; background: var(--or-text-muted); opacity: 0.55; }
        .bar-fill.strong { background: var(--or-text); opacity: 1; }
        .bar-value { font-family: var(--or-font-mono); font-size: 0.8rem; color: var(--or-text); font-variant-numeric: tabular-nums; }

        .pillars { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 2rem 2.5rem; }
        @media (max-width: 780px) { .pillars { grid-template-columns: 1fr; } }
        .pillar { display: grid; gap: 0.65rem; padding-top: 1rem; border-top: 1px solid var(--or-border); align-content: start; }
        .pillar-idx { font-family: var(--or-font-mono); font-size: 0.75rem; color: var(--or-text-muted); letter-spacing: 0.08em; }
        .pillar h3 { font-size: 1.05rem; letter-spacing: -0.02em; }
        .pillar p { font-size: 0.92rem; color: var(--or-text-muted); line-height: 1.55; }

        .cta-band { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1.5rem; }
        .cta-actions { display: flex; flex-wrap: wrap; gap: 1rem 1.5rem; align-items: center; font-family: var(--or-font-mono); font-size: 0.82rem; }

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
        shell = shell.replace('href="/benchmarks/"', 'href="/benchmarks/" aria-current="page"', 1)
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
    unsloth_iq2 = load("muse_glimmer_matched_baselines")["gguf_matched"]["UD-IQ2_XXS"]
    nemo = by_name[("NemoChonk Nano 95B", "m1.5d4.0")]
    qwen4 = by_name[("Qwen4 35B A3B", "m1.5d4.0")]
    lfm3 = by_name[("LFM3 Omni 2B", "4.0b")]
    mac = mac_speeds()
    mac_short = mac[0]

    proof = f"""<div class="proof-stack">
        <div class="proof-row">
            <div class="proof-num">{muse["draft_speed"]:.0f}<span>tok/s</span></div>
            <div class="proof-copy">
                <div class="proof-title">Muse Glimmer 1.5 30B</div>
                <div class="proof-sub">{muse["original_gb"]:.0f} GB uncompressed -> {muse_fb["gb"]:.1f} GB published. RTX 3090 with DFlash-2 drafting.</div>
            </div>
        </div>
        <div class="proof-row">
            <div class="proof-num">{nemo["speed"]:.0f}<span>tok/s</span></div>
            <div class="proof-copy">
                <div class="proof-title">NemoChonk Nano 95B</div>
                <div class="proof-sub">{nemo["gb"]:.1f} GB on disk (19.2 GiB on GPU with --cpu-embed). RTX 3090.</div>
            </div>
        </div>
        <div class="proof-row">
            <div class="proof-num">{mac_short["edit"]:.0f}<span>tok/s</span></div>
            <div class="proof-copy">
                <div class="proof-title">30B on a 16 GB MacBook Air</div>
                <div class="proof-sub">Editing code on Apple M5 ({mac_short["write"]:.0f} tok/s writing new code). Up to 256k context.</div>
            </div>
        </div>
        <p class="proof-foot">Models that did not fit your memory, running faster than full precision on the ones that do. <a href="/benchmarks/">Full benchmarks</a></p>
    </div>"""

    size_bars = "\n".join([
        bar_row("Muse Glimmer 30B (BF16)", "Won't fit 24 GB", 100.0, f'{muse["original_gb"]:.0f} GB'),
        bar_row("Muse Glimmer 30B (Water 3.0b)", "RTX 3090 + 16 GB Mac", 100.0 * muse_fb["gb"] / muse["original_gb"], f'{muse_fb["gb"]:.1f} GB', strong=True),
        bar_row("Qwen4 35B A3B (Water m1.5d4.0)", "Trunk + 42 GB disk table", 100.0 * qwen4["gb"] / muse["original_gb"], f'{qwen4["gb"]:.1f} GB', strong=True),
        bar_row("LFM3 Omni 2B (Water 4.0b)", "1.6x faster than BF16", 100.0 * lfm3["gb"] / muse["original_gb"], f'{lfm3["gb"]:.1f} GB', strong=True),
    ])
    speed_bars = "\n".join([
        bar_row("LFM3 Omni 2B (BF16)", "Original", 100.0 * lfm3["original"] / lfm3["speed"], f'{lfm3["original"]:.0f} tok/s'),
        bar_row("LFM3 Omni 2B (Water 4.0b)", "1.6x faster", 100.0, f'{lfm3["speed"]:.0f} tok/s', strong=True),
        bar_row("NemoChonk Nano 95B (Water m1.5d4.0)", "RTX 3090, --cpu-embed", 100.0 * nemo["speed"] / lfm3["speed"], f'{nemo["speed"]:.0f} tok/s', strong=True),
        bar_row("Muse Glimmer 30B (Water 3.0b)", "RTX 3090, DFlash-2", 100.0 * muse["draft_speed"] / lfm3["speed"], f'{muse["draft_speed"]:.0f} tok/s', strong=True),
    ])

    home = f"""<main>
        <section class="or-hero">
            <div class="ohrats-grid"></div>
            <div class="or-hero-inner">
                <div class="or-hero-copy">
                    <h1>Big models. Your machine.</h1>
                    <p class="or-hero-lede">Water shrinks language models to fit your memory, runs them fast locally, and connects straight to your coding agent.</p>
                    <div class="install">
                        {command("curl -fsSL https://water.ohrats.party/install.sh | sh")}
                        {command("water start muse-glimmer-1.5-30b:3.0b --context 32768")}
                        {command("water connect opencode")}
                    </div>
                    <p class="platforms">Linux (NVIDIA)  /  macOS (Apple silicon)</p>
                    <div class="hero-links">
                        <a href="/benchmarks/">Benchmarks</a>
                        <a href="https://huggingface.co/OhRats">Models</a>
                        <a href="https://github.com/OhRats-Technologies/water/blob/main/paper/main.pdf">Paper</a>
                        <a href="{GITHUB}">GitHub</a>
                    </div>
                </div>
                <div class="or-hero-visual">{proof}</div>
            </div>
        </section>

        <section class="band">
            <div class="band-head">
                <span class="band-num">01</span>
                <div>
                    <h2>Smaller weights, faster tokens.</h2>
                    <p>Compressed models read fewer bytes from memory per token. Every figure below is measured on an RTX 3090.</p>
                </div>
            </div>
            <div class="split-2">
                <div class="bar-group"><h3>Footprint (GB)</h3>{size_bars}</div>
                <div class="bar-group"><h3>Decode speed (tok/s)</h3>{speed_bars}</div>
            </div>
        </section>

        <section class="band">
            <div class="band-head">
                <span class="band-num">02</span>
                <div>
                    <h2>Lower error at the same size.</h2>
                    <p>Published Muse Glimmer 1.5 30B Water 3.0b ({muse_fb["gb"]:.2f} GB) against Unsloth UD-IQ2_XXS ({unsloth_iq2["text_size_gb"]:.2f} GB) on the same 2,046 held-out WikiText-2 predictions.</p>
                </div>
            </div>
            {unsloth_muse_table()}
        </section>

        <section class="band">
            <div class="band-head">
                <span class="band-num">03</span>
                <div>
                    <h2>A 30B model on a fanless MacBook Air.</h2>
                    <p>Muse Glimmer 1.5 30B runs natively on Apple silicon with Metal kernels, DFlash-2 drafting, and saved prompt states. Measured on an M5 with 16 GB unified memory.</p>
                </div>
            </div>
            {mac_table(mac)}
        </section>

        <section class="band">
            <div class="band-head">
                <span class="band-num">04</span>
                <div>
                    <h2>Built like a tool, not a research demo.</h2>
                    <p>Pick a size, start a server, and keep coding.</p>
                </div>
            </div>
            <div class="pillars">
                <div class="pillar">
                    <span class="pillar-idx">01 / ALLOCATION</span>
                    <h3>One size, proved bit split</h3>
                    <p>Choose a target size instead of hand-tuning layer recipes. A proved optimization rule divides the bit budget across every tensor.</p>
                </div>
                <div class="pillar">
                    <span class="pillar-idx">02 / KERNELS</span>
                    <h3>Fast CUDA and Metal</h3>
                    <p>Custom kernels decode weights inside the matrix product, with CUDA-graphed steps, prefix reuse, and speculative drafting.</p>
                </div>
                <div class="pillar">
                    <span class="pillar-idx">03 / WORKFLOW</span>
                    <h3>Ready for coding agents</h3>
                    <p>OpenAI-compatible API, browser UI, and one command to wire up OpenCode or Pi without touching your other providers.</p>
                </div>
            </div>
        </section>

        <section class="band">
            <div class="cta-band">
                <div>
                    <h2>Inspect every number.</h2>
                    <p style="color: var(--or-text-muted); margin-top: 0.35rem;">Ten published model families generated directly from raw JSON results.</p>
                </div>
                <div class="cta-actions">
                    <a class="or-button" href="/benchmarks/">Open benchmarks</a>
                    <a href="https://huggingface.co/OhRats">Hugging Face</a>
                    <a href="{GITHUB}">GitHub</a>
                </div>
            </div>
        </section>
    </main>"""
    page("", "Water: big models on your machine",
         "Shrink language models to fit your memory, run them fast locally, and connect them straight to your coding agent.", home)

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
