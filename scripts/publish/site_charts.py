"""Pure inline SVG chart builders for water.ohrats.party.

Uses only OhRats CSS variables and currentColor so every chart adapts cleanly to light and dark themes
with zero external scripts or stylesheets.
"""

import math
from html import escape
from typing import List


def fit_plate(orig_gb: float, water_gb: float, gpu_tok_s: float, mac_tok_s: float) -> str:
    y_base, scale = 212.0, 196.0 / orig_gb
    y_orig = y_base - orig_gb * scale
    y_24 = y_base - 24.0 * scale
    y_16 = y_base - 16.0 * scale
    water_h = water_gb * scale
    y_water = y_base - water_h
    ratio = orig_gb / water_gb
    return f"""<figure class="fit-plate" aria-label="Muse Glimmer 30B memory comparison: {orig_gb:.0f} GB BF16 exceeds 24 GB and 16 GB limits; Water 3.0b at {water_gb:.1f} GB fits inside both.">
    <div class="fit-plate-head">
        <span>MUSE GLIMMER 30B</span>
        <span>{ratio:.1f}x smaller</span>
    </div>
    <div class="fit-plate-stage">
        <svg class="chart-svg" viewBox="0 0 380 236" role="img" aria-hidden="true">
            <defs>
                <pattern id="bf16-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                    <line x1="0" y1="0" x2="0" y2="7" stroke="currentColor" stroke-opacity="0.26" stroke-width="1"/>
                </pattern>
            </defs>
            <line x1="16" y1="{y_24:.1f}" x2="364" y2="{y_24:.1f}" stroke="currentColor" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="3 3"/>
            <text x="364" y="{y_24 - 6:.1f}" text-anchor="end" class="svg-tick">24 GB RTX 3090</text>
            <line x1="16" y1="{y_16:.1f}" x2="364" y2="{y_16:.1f}" stroke="currentColor" stroke-opacity="0.65" stroke-width="1" stroke-dasharray="3 3"/>
            <text x="364" y="{y_16 - 6:.1f}" text-anchor="end" class="svg-tick">16 GB MACBOOK AIR</text>
            <line x1="16" y1="{y_base:.1f}" x2="364" y2="{y_base:.1f}" stroke="currentColor" stroke-opacity="0.9" stroke-width="1"/>
            <rect x="44" y="{y_orig:.1f}" width="84" height="{y_base - y_orig:.1f}" fill="url(#bf16-hatch)" stroke="currentColor" stroke-opacity="0.45" stroke-width="1"/>
            <text x="86" y="{y_orig + 18:.1f}" text-anchor="middle" class="svg-val-muted">{orig_gb:.0f} GB</text>
            <text x="86" y="229" text-anchor="middle" class="svg-tick">BF16</text>
            <line x1="128" y1="{y_orig:.1f}" x2="152" y2="{y_orig:.1f}" stroke="currentColor" stroke-opacity="0.22" stroke-width="1"/>
            <line x1="152" y1="{y_orig:.1f}" x2="152" y2="{y_water:.1f}" stroke="currentColor" stroke-opacity="0.22" stroke-width="1"/>
            <line x1="152" y1="{y_water:.1f}" x2="164" y2="{y_water:.1f}" stroke="currentColor" stroke-opacity="0.22" stroke-width="1"/>
            <rect x="164" y="{y_water:.1f}" width="84" height="{water_h:.1f}" fill="currentColor"/>
            <text x="206" y="{y_water - 8:.1f}" text-anchor="middle" class="svg-val">{water_gb:.1f} GB</text>
            <text x="206" y="229" text-anchor="middle" class="svg-tick">Water 3-bit</text>
        </svg>
    </div>
    <div class="fit-plate-foot">
        <div class="fit-stat">
            <strong>{gpu_tok_s:.0f} tok/s</strong>
            <span>RTX 3090, drafted</span>
        </div>
        <div class="fit-stat">
            <strong>{mac_tok_s:.0f} tok/s</strong>
            <span>MacBook Air 16 GB</span>
        </div>
    </div>
</figure>"""


def pareto_svg(feedback: dict, baselines: dict, compact: bool = False) -> str:
    w, h = (740, 320) if compact else (1160, 400)
    ml, mr, mt, mb = (62, 34, 30, 48) if compact else (72, 40, 34, 52)
    pw, ph = w - ml - mr, h - mt - mb
    x0, x1 = 9.8, 17.0
    y0, y1 = 0.0, 0.105

    px = lambda gb: ml + (gb - x0) / (x1 - x0) * pw
    py = lambda kl: mt + (1.0 - (kl - y0) / (y1 - y0)) * ph

    elems = []
    for ytick in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
        yy = py(ytick)
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" class="svg-grid"/>')
        elems.append(f'<text x="{ml - 10}" y="{yy + 3.5:.1f}" text-anchor="end" class="svg-tick">{ytick:.2f}</text>')
    for xtick in (10, 11, 12, 13, 14, 15, 16, 17):
        xx = px(xtick)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{h - mb}" class="svg-grid-soft"/>')
        elems.append(f'<text x="{xx:.1f}" y="{h - mb + 18}" text-anchor="middle" class="svg-tick">{xtick}</text>')
    elems.append(f'<line x1="{ml}" y1="{h - mb}" x2="{w - mr}" y2="{h - mb}" class="svg-axis"/>')
    elems.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h - mb}" class="svg-axis"/>')
    elems.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 10}" text-anchor="middle" class="svg-axis-label">Text weights (GB)</text>')
    elems.append(f'<text x="16" y="{mt + ph / 2:.1f}" text-anchor="middle" class="svg-axis-label" transform="rotate(-90 16 {mt + ph / 2:.1f})">KL vs BF16 (nats)</text>')

    # Unsloth GGUF frontier (UD-Q4_K_XL omitted as dominated by UD-IQ4_XS at the same size; NVFP4 plotted separately)
    uns_keys = ("UD-IQ2_XXS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS")
    uns_pts = [(name, baselines["gguf_matched"][name]["text_size_gb"], baselines["gguf_matched"][name]["kl_mean"], baselines["gguf_matched"][name]["top1_percent"]) for name in uns_keys]
    path_u = " ".join(f'{"M" if i == 0 else "L"}{px(g):.1f},{py(k):.1f}' for i, (_, g, k, _) in enumerate(uns_pts))
    elems.append(f'<path d="{path_u}" fill="none" class="svg-line-muted"/>')

    uns_offsets = {
        "UD-IQ2_XXS": (8, -10, "start"),
        "UD-Q2_K_XL": (8, -10, "start"),
        "UD-Q3_K_XL": (0, -12, "middle"),
        "UD-IQ4_XS": (0, 18, "middle"),
    }
    for name, g, k, t1 in uns_pts:
        x, y = px(g), py(k)
        dx, dy, anchor = uns_offsets[name]
        elems.append(
            f'<g><title>Unsloth {escape(name)}: {g:.2f} GB, KL {k:.4f}, Top-1 {t1:.1f}%</title>'
            f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="var(--or-bg)" stroke="var(--or-text-muted)" stroke-width="1.5"/>'
            f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="svg-pt-muted">{escape(name)}</text></g>'
        )

    # Official NVFP4 (separate from Unsloth)
    nv = baselines["gguf_matched"]["NVFP4"]
    nvx, nvy = px(nv["text_size_gb"]), py(nv["kl_mean"])
    elems.append(
        f'<g><title>Official NVFP4: {nv["text_size_gb"]:.2f} GB, KL {nv["kl_mean"]:.4f}, Top-1 {nv["top1_percent"]:.1f}%</title>'
        f'<polygon points="{nvx:.1f},{nvy - 5.5:.1f} {nvx + 5.5:.1f},{nvy:.1f} {nvx:.1f},{nvy + 5.5:.1f} {nvx - 5.5:.1f},{nvy:.1f}" fill="var(--or-bg)" stroke="var(--or-text)" stroke-width="1.4"/>'
        f'<text x="{nvx:.1f}" y="{nvy - 12:.1f}" text-anchor="middle" class="svg-pt">NVFP4 (official)</text></g>'
    )

    # Water feedback curve (3.0b published, 3.6b/4.0b/4.5b eval)
    w_order = ["3.0b", "3.6b", "4.0b", "4.5b"]
    path_w = " ".join(f'{"M" if i == 0 else "L"}{px(feedback["packs"][k]["gb"]):.1f},{py(feedback["packs"][k]["kl"]):.1f}' for i, k in enumerate(w_order))
    elems.append(f'<path d="{path_w}" fill="none" stroke="var(--or-accent)" stroke-width="1.75"/>')

    w_offsets = {
        "3.0b": (-10, 4, "end"),
        "3.6b": (-8, 18, "end"),
        "4.0b": (-10, 18, "end"),
        "4.5b": (-8, -12, "end"),
    }
    for key in w_order:
        d = feedback["packs"][key]
        g, k, se, t1 = d["gb"], d["kl"], d["kl_standard_error"], d["top1"]
        x, y = px(g), py(k)
        ye0, ye1 = py(max(y0, k - se)), py(min(y1, k + se))
        dx, dy, anchor = w_offsets[key]
        is_pub = key == "3.0b"
        fill = "var(--or-accent)" if is_pub else "var(--or-bg)"
        r = 5.5 if is_pub else 4.5
        elems.append(
            f'<g><title>Water {key}: {g:.2f} GB, KL {k:.4f} +/- {se:.4f}, Top-1 {t1:.1f}%</title>'
            f'<line x1="{x:.1f}" y1="{ye0:.1f}" x2="{x:.1f}" y2="{ye1:.1f}" stroke="var(--or-accent)" stroke-width="1.2" stroke-opacity="0.7"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="var(--or-accent)" stroke-width="2"/>'
            f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="svg-pt-accent">{key}</text></g>'
        )

    # Minimal legend top-right inside plot
    lx = w - mr - 12
    ly = mt + 14
    elems.append(
        f'<g>'
        f'<circle cx="{lx - 196}" cy="{ly - 3}" r="4" fill="var(--or-accent)"/>'
        f'<text x="{lx - 187}" y="{ly}" class="svg-tick">Water</text>'
        f'<rect x="{lx - 134}" y="{ly - 7}" width="7" height="7" fill="var(--or-bg)" stroke="var(--or-text-muted)" stroke-width="1.5"/>'
        f'<text x="{lx - 123}" y="{ly}" class="svg-tick">Unsloth</text>'
        f'<polygon points="{lx - 58:.1f},{ly - 8:.1f} {lx - 53:.1f},{ly - 3:.1f} {lx - 58:.1f},{ly + 2:.1f} {lx - 63:.1f},{ly - 3:.1f}" fill="var(--or-bg)" stroke="var(--or-text)" stroke-width="1.4"/>'
        f'<text x="{lx - 48}" y="{ly}" class="svg-tick">NVFP4</text>'
        f'</g>'
    )

    return f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Muse Glimmer 30B KL divergence vs text weight size in GB for Water and Unsloth GGUF packs">{"".join(elems)}</svg>'


def decode_bars_svg(rows: List[dict]) -> str:
    by_key = {(r["title"], r["size"]): r for r in rows}
    groups = [
        ("Dense (4.0b)", [
            ("LFM3 Omni 2B", by_key[("LFM3 Omni 2B", "4.0b")]["speed"], "2.1 GB", False),
            ("d1 Omni 2B", by_key[("d1 Omni 2B", "4.0b")]["speed"], "2.1 GB", False),
            ("MiniCPM5 2B", by_key[("MiniCPM5 2B", "4.0b")]["speed"], "2.1 GB", False),
        ]),
        ("Large and MoE", [
            ("Muse 30B (3.0b, DFlash-2)", by_key[("Muse Glimmer 1.5 30B", "3.0b")]["draft_speed"], "prior 12.7 GB pack", True),
            ("NemoChonk 95B (m1.5d4.0)", by_key[("NemoChonk Nano 95B", "m1.5d4.0")]["speed"], "27.2 GB, --cpu-embed", True),
            ("Qwen4 35B A3B (m1.5d4.0)", by_key[("Qwen4 35B A3B", "m1.5d4.0")]["speed"], "8.9 GB trunk", False),
        ]),
    ]
    w, h = 1160, 326
    ml, mr, mt, mb = 212, 200, 16, 36
    pw = w - ml - mr
    ymax = 360.0
    elems = []
    for xt in (0, 100, 200, 300):
        xx = ml + (xt / ymax) * pw
        elems.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{h - mb}" class="svg-grid-soft"/>')
        elems.append(f'<text x="{xx:.1f}" y="{h - mb + 18}" text-anchor="middle" class="svg-tick">{xt}</text>')
    elems.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" class="svg-axis-label">tok/s</text>')
    y = mt + 14
    for gname, items in groups:
        elems.append(f'<text x="{ml}" y="{y:.1f}" class="svg-tick">{escape(gname)}</text>')
        y += 22
        for label, val, note, accent in items:
            bh = 18.0
            bw = max(2.0, (val / ymax) * pw)
            fill = "var(--or-accent)" if accent else "var(--or-text)"
            elems.append(
                f'<g><title>{escape(label)}: {val:.1f} tok/s ({escape(note)})</title>'
                f'<text x="{ml - 12}" y="{y + 4:.1f}" text-anchor="end" class="svg-pt">{escape(label)}</text>'
                f'<rect x="{ml}" y="{y - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{fill}"/>'
                f'<text x="{ml + bw + 8:.1f}" y="{y + 4:.1f}" class="svg-tick">{val:.0f}  {escape(note)}</text></g>'
            )
            y += 38
        y += 14
    return f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Measured RTX 3090 decode speed by model">{"".join(elems)}</svg>'


def metal_svg(mac_rows: List[dict]) -> str:
    w, h = 1160, 320
    ml, mr, mt, mb = 72, 48, 30, 82
    pw, ph = w - ml - mr, h - mt - mb
    ymax = 64.0
    px = lambda i: ml + ((i + 0.5) / len(mac_rows)) * pw
    py = lambda v: mt + (1.0 - v / ymax) * ph

    elems = []
    for yt in (0, 16, 32, 48, 64):
        yy = py(yt)
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" class="svg-grid"/>')
        elems.append(f'<text x="{ml - 10}" y="{yy + 3.5:.1f}" text-anchor="end" class="svg-tick">{yt}</text>')
    elems.append(f'<line x1="{ml}" y1="{h - mb}" x2="{w - mr}" y2="{h - mb}" class="svg-axis"/>')
    elems.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h - mb}" class="svg-axis"/>')
    elems.append(f'<text x="16" y="{mt + ph / 2:.1f}" text-anchor="middle" class="svg-axis-label" transform="rotate(-90 16 {mt + ph / 2:.1f})">tok/s</text>')

    def fmt_s(sec: float) -> str:
        return f"{sec / 60:.0f}m" if sec >= 120 else (f"{sec:.1f}s" if sec >= 1.0 else f"{sec:.2f}s")

    for series_key, color, label in (("edit", "var(--or-accent)", "Edit"), ("write", "var(--or-text)", "Write")):
        d = " ".join(f'{"M" if i == 0 else "L"}{px(i):.1f},{py(r[series_key]):.1f}' for i, r in enumerate(mac_rows))
        elems.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for i, r in enumerate(mac_rows):
            x, y = px(i), py(r[series_key])
            lo, hi = r[f"{series_key}_min"], r[f"{series_key}_max"]
            elems.append(f'<line x1="{x:.1f}" y1="{py(lo):.1f}" x2="{x:.1f}" y2="{py(hi):.1f}" stroke="{color}" stroke-width="1.2" stroke-opacity="0.7"/>')
            elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{color}"><title>{label} at {r["label"]}: median {r[series_key]:.1f} tok/s (range {lo:.1f} to {hi:.1f})</title></circle>')
            dy = -12 if series_key == "edit" else 18
            elems.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" class="svg-tick">{r[series_key]:.1f}</text>')

    lx, ly = w - mr - 12, mt + 14
    elems.append(
        f'<g>'
        f'<circle cx="{lx - 96}" cy="{ly - 3}" r="3.5" fill="var(--or-accent)"/>'
        f'<text x="{lx - 87}" y="{ly}" class="svg-tick">Edit</text>'
        f'<circle cx="{lx - 42}" cy="{ly - 3}" r="3.5" fill="var(--or-text)"/>'
        f'<text x="{lx - 33}" y="{ly}" class="svg-tick">Write</text>'
        f'</g>'
    )

    elems.append(f'<text x="{ml - 10}" y="{h - mb + 44}" text-anchor="end" class="svg-tick">Cold</text>')
    elems.append(f'<text x="{ml - 10}" y="{h - mb + 62}" text-anchor="end" class="svg-tick">Reuse</text>')
    for i, r in enumerate(mac_rows):
        x = px(i)
        elems.append(f'<text x="{x:.1f}" y="{h - mb + 20}" text-anchor="middle" class="svg-pt">{escape(r["label"])}</text>')
        elems.append(f'<text x="{x:.1f}" y="{h - mb + 44}" text-anchor="middle" class="svg-tick">{fmt_s(r["cold_s"])}</text>')
        elems.append(f'<text x="{x:.1f}" y="{h - mb + 62}" text-anchor="middle" class="svg-tick">{fmt_s(r["reused_s"])}</text>')

    return f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Muse Glimmer 30B edit and write decode speed across prompt lengths on Apple M5 16 GB">{"".join(elems)}</svg>'


def family_kl_svg(title: str, pts: List[dict]) -> str:
    """Clean KL-vs-GB curve for one published model family, auto-scaled from its JSON points."""
    ordered = sorted(pts, key=lambda r: r["gb"])
    gbs = [r["gb"] for r in ordered]
    kls = [r["kl"] for r in ordered]
    span_x = max(gbs) - min(gbs) or 1.0
    x0, x1 = max(0.0, min(gbs) - span_x * 0.14), max(gbs) + span_x * 0.14
    ymax = max(kls) * 1.18 or 0.1
    # Pick a clean rounded top tick
    step_candidates = (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5)
    step = next((s for s in step_candidates if ymax / s <= 6), 0.5)
    y1 = math.ceil(ymax / step) * step
    w, h = 1160, 400
    ml, mr, mt, mb = 72, 48, 34, 52
    pw, ph = w - ml - mr, h - mt - mb
    px = lambda g: ml + (g - x0) / (x1 - x0) * pw
    py = lambda k: mt + (1.0 - k / y1) * ph

    elems = []
    n_y = int(round(y1 / step))
    for i in range(n_y + 1):
        yt = i * step
        yy = py(yt)
        fmt = ".3f" if step < 0.02 else ".2f"
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" class="svg-grid"/>')
        elems.append(f'<text x="{ml - 10}" y="{yy + 3.5:.1f}" text-anchor="end" class="svg-tick">{yt:{fmt}}</text>')
    for i in range(6):
        xt = x0 + (i / 5.0) * (x1 - x0)
        xx = px(xt)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{h - mb}" class="svg-grid-soft"/>')
        elems.append(f'<text x="{xx:.1f}" y="{h - mb + 18}" text-anchor="middle" class="svg-tick">{xt:.1f}</text>')
    elems.append(f'<line x1="{ml}" y1="{h - mb}" x2="{w - mr}" y2="{h - mb}" class="svg-axis"/>')
    elems.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h - mb}" class="svg-axis"/>')
    elems.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 10}" text-anchor="middle" class="svg-axis-label">Size (GB)</text>')
    elems.append(f'<text x="16" y="{mt + ph / 2:.1f}" text-anchor="middle" class="svg-axis-label" transform="rotate(-90 16 {mt + ph / 2:.1f})">KL vs BF16 (nats)</text>')

    path = " ".join(f'{"M" if i == 0 else "L"}{px(r["gb"]):.1f},{py(r["kl"]):.1f}' for i, r in enumerate(ordered))
    elems.append(f'<path d="{path}" fill="none" stroke="var(--or-accent)" stroke-width="2"/>')
    for i, r in enumerate(ordered):
        x, y = px(r["gb"]), py(r["kl"])
        dy = -13 if i == 0 or r["kl"] < y1 * 0.8 else 19
        anchor = "start" if i == 0 else ("end" if i == len(ordered) - 1 else "middle")
        dx = 6 if i == 0 else (-6 if i == len(ordered) - 1 else 0)
        elems.append(
            f'<g><title>{escape(title)} {escape(r["size"])}: {r["gb"]:.2f} GB, KL {r["kl"]:.4f}, Top-1 {r["top1"]:.1f}%</title>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="var(--or-accent)" stroke="var(--or-bg)" stroke-width="1.5"/>'
            f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="svg-pt-accent">{escape(r["size"])}</text></g>'
        )
    return f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)} KL divergence versus pack size">{"".join(elems)}</svg>'
