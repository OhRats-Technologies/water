"""Pure inline SVG chart builders for water.ohrats.party.

Uses only OhRats CSS variables and currentColor so every chart adapts cleanly to light and dark themes
with zero external scripts or stylesheets.
"""

import math
from html import escape
from typing import List, Sequence, Tuple

# Shared visual constants for every benchmark chart (single source of truth).
CHART_W = 1160
LINE_W = 2.0
BASELINE_W = 1.2
ERROR_W = 1.2
ERROR_OPACITY = 0.7
DOT_R = 5.0
DOT_RING_W = 1.5
SQUARE_SIZE = 8.0
DIAMOND_R = 5.5
MARKER_STROKE_W = 1.5
BAR_H = 18.0
PLOT_ML, PLOT_MR, PLOT_MT, PLOT_MB = 72, 48, 34, 52


def _grid_y(ml: float, x_end: float, ticks: Sequence[Tuple[float, str]], py) -> List[str]:
    out = []
    for val, label in ticks:
        yy = py(val)
        out.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{x_end}" y2="{yy:.1f}" class="svg-grid"/>')
        out.append(f'<text x="{ml - 10}" y="{yy + 3.5:.1f}" text-anchor="end" class="svg-tick">{label}</text>')
    return out


def _grid_x(mt: float, y_end: float, ticks: Sequence[Tuple[float, str]], px, show_labels: bool = True) -> List[str]:
    out = []
    for val, label in ticks:
        xx = px(val)
        out.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{y_end}" class="svg-grid-soft"/>')
        if show_labels:
            out.append(f'<text x="{xx:.1f}" y="{y_end + 18}" text-anchor="middle" class="svg-tick">{label}</text>')
    return out


def _axes(ml: float, mt: float, x_end: float, y_end: float) -> List[str]:
    return [
        f'<line x1="{ml}" y1="{y_end}" x2="{x_end}" y2="{y_end}" class="svg-axis"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{y_end}" class="svg-axis"/>',
    ]


def _axis_titles(ml: float, pw: float, mt: float, ph: float, h: float, x_label: str = "", y_label: str = "") -> List[str]:
    out = []
    if x_label:
        out.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 10}" text-anchor="middle" class="svg-axis-label">{escape(x_label)}</text>')
    if y_label:
        out.append(f'<text x="16" y="{mt + ph / 2:.1f}" text-anchor="middle" class="svg-axis-label" transform="rotate(-90 16 {mt + ph / 2:.1f})">{escape(y_label)}</text>')
    return out


def _circle(x: float, y: float, fill: str, r: float = DOT_R) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="var(--or-bg)" stroke-width="{DOT_RING_W}"/>'


def _square(x: float, y: float, stroke: str = "var(--or-text-muted)", size: float = SQUARE_SIZE) -> str:
    half = size / 2.0
    return f'<rect x="{x - half:.1f}" y="{y - half:.1f}" width="{size:.1f}" height="{size:.1f}" fill="var(--or-bg)" stroke="{stroke}" stroke-width="{MARKER_STROKE_W}"/>'


def _diamond(x: float, y: float, stroke: str = "var(--or-text)", r: float = DIAMOND_R) -> str:
    return f'<polygon points="{x:.1f},{y - r:.1f} {x + r:.1f},{y:.1f} {x:.1f},{y + r:.1f} {x - r:.1f},{y:.1f}" fill="var(--or-bg)" stroke="{stroke}" stroke-width="{MARKER_STROKE_W}"/>'


def _legend(x_right: float, y: float, items: Sequence[Tuple[str, str, str]]) -> str:
    """Right-aligned inline legend. item = (kind, color, label) where kind in circle|square|diamond."""
    elems = []
    cursor = x_right
    for kind, color, label in reversed(items):
        text_w = len(label) * 6.4
        tx = cursor - text_w
        elems.append(f'<text x="{tx:.1f}" y="{y:.1f}" class="svg-tick">{escape(label)}</text>')
        mx = tx - 10
        my = y - 3.5
        if kind == "circle":
            elems.append(_circle(mx, my, color, r=DOT_R - 0.5))
        elif kind == "square":
            elems.append(_square(mx, my, stroke=color, size=SQUARE_SIZE - 0.5))
        elif kind == "diamond":
            elems.append(_diamond(mx, my, stroke=color, r=DIAMOND_R - 0.5))
        cursor = mx - 18
    return f'<g>{"".join(elems)}</g>'


def _svg(w: float, h: float, aria: str, elems: Sequence[str]) -> str:
    return f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(aria)}">{"".join(elems)}</svg>'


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


def pareto_svg(feedback: dict, baselines: dict, compact: bool = False, metric: str = "kl") -> str:
    w, h = (740, 320) if compact else (CHART_W, 400)
    ml, mr, mt, mb = (62, 34, 30, 48) if compact else (PLOT_ML, PLOT_MR, PLOT_MT, PLOT_MB)
    pw, ph = w - ml - mr, h - mt - mb
    x0, x1 = 9.8, 17.0
    is_top1 = metric == "top1"
    y0, y1 = (88.0, 95.0) if is_top1 else (0.0, 0.105)
    yticks = [(yt, f"{yt:.0f}%") for yt in (88, 90, 92, 94)] if is_top1 else [(yt, f"{yt:.2f}") for yt in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)]
    y_label = "Top-1 vs BF16 (%)" if is_top1 else "KL vs BF16 (nats)"

    px = lambda gb: ml + (gb - x0) / (x1 - x0) * pw
    py = lambda val: mt + (1.0 - (val - y0) / (y1 - y0)) * ph

    elems = []
    elems.extend(_grid_y(ml, w - mr, yticks, py))
    elems.extend(_grid_x(mt, h - mb, [(xt, str(xt)) for xt in (10, 11, 12, 13, 14, 15, 16, 17)], px))
    elems.extend(_axes(ml, mt, w - mr, h - mb))
    elems.extend(_axis_titles(ml, pw, mt, ph, h, "Text weights (GB)", y_label))

    # Unsloth GGUF frontier (UD-Q4_K_XL omitted as dominated by UD-IQ4_XS at the same size; NVFP4 plotted separately)
    uns_keys = ("UD-IQ2_XXS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS")
    uns_pts = [(name, baselines["gguf_matched"][name]["text_size_gb"], baselines["gguf_matched"][name]["kl_mean"], baselines["gguf_matched"][name]["top1_percent"]) for name in uns_keys]
    path_u = " ".join(f'{"M" if i == 0 else "L"}{px(g):.1f},{py(t1 if is_top1 else k):.1f}' for i, (_, g, k, t1) in enumerate(uns_pts))
    elems.append(f'<path d="{path_u}" fill="none" class="svg-line-muted"/>')

    uns_offsets = {
        "UD-IQ2_XXS": (8, 16, "start") if is_top1 else (8, -10, "start"),
        "UD-Q2_K_XL": (8, 16, "start") if is_top1 else (8, -10, "start"),
        "UD-Q3_K_XL": (0, 18, "middle") if is_top1 else (0, -12, "middle"),
        "UD-IQ4_XS": (0, 18, "middle"),
    }
    for name, g, k, t1 in uns_pts:
        x, y = px(g), py(t1 if is_top1 else k)
        dx, dy, anchor = uns_offsets[name]
        elems.append(
            f'<g><title>Unsloth {escape(name)}: {g:.2f} GB, KL {k:.4f}, Top-1 {t1:.1f}%</title>'
            f'{_square(x, y)}'
            f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="svg-pt-muted">{escape(name)}</text></g>'
        )

    nv = baselines["gguf_matched"]["NVFP4"]
    nvx, nvy = px(nv["text_size_gb"]), py(nv["top1_percent"] if is_top1 else nv["kl_mean"])
    elems.append(
        f'<g><title>Official NVFP4: {nv["text_size_gb"]:.2f} GB, KL {nv["kl_mean"]:.4f}, Top-1 {nv["top1_percent"]:.1f}%</title>'
        f'{_diamond(nvx, nvy)}'
        f'<text x="{nvx:.1f}" y="{nvy - 12:.1f}" text-anchor="middle" class="svg-pt">NVFP4 (official)</text></g>'
    )

    w_order = ["3.0b", "3.6b", "4.0b", "4.5b"]
    path_w = " ".join(
        f'{"M" if i == 0 else "L"}{px(feedback["packs"][k]["gb"]):.1f},{py(feedback["packs"][k]["top1"] if is_top1 else feedback["packs"][k]["kl"]):.1f}'
        for i, k in enumerate(w_order)
    )
    elems.append(f'<path d="{path_w}" fill="none" stroke="var(--or-accent)" stroke-width="{LINE_W}"/>')

    w_offsets = {
        "3.0b": (-10, 4, "end"),
        "3.6b": (-8, -10, "end") if is_top1 else (-8, 18, "end"),
        "4.0b": (-10, -10, "end") if is_top1 else (-10, 18, "end"),
        "4.5b": (-8, -12, "end"),
    }
    for key in w_order:
        d = feedback["packs"][key]
        g, k, se, t1 = d["gb"], d["kl"], d["kl_standard_error"], d["top1"]
        x, y = px(g), py(t1 if is_top1 else k)
        dx, dy, anchor = w_offsets[key]
        elems.append(
            f'<g><title>Water {key}: {g:.2f} GB, KL {k:.4f} +/- {se:.4f}, Top-1 {t1:.1f}%</title>'
            f'{_circle(x, y, "var(--or-accent)")}'
            f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="svg-pt-accent">{key}</text></g>'
        )

    ly = h - mb - 14 if is_top1 else mt + 14
    elems.append(_legend(w - mr - 8, ly, [
        ("circle", "var(--or-accent)", "Water"),
        ("square", "var(--or-text-muted)", "Unsloth"),
        ("diamond", "var(--or-text)", "NVFP4"),
    ]))
    return _svg(w, h, f"Muse Glimmer 30B {y_label} vs text weight size in GB for Water and Unsloth GGUF packs", elems)


def decode_bars_svg(rows: List[dict]) -> str:
    by_key = {(r["title"], r["size"]): r for r in rows}
    groups = [
        ("Dense (4.0b)", [
            ("d1 Omni 2B", by_key[("d1 Omni 2B", "4.0b")]["speed"], "2.1 GB"),
            ("LFM3 Omni 2B", by_key[("LFM3 Omni 2B", "4.0b")]["speed"], "2.1 GB"),
            ("MiniCPM5 2B", by_key[("MiniCPM5 2B", "4.0b")]["speed"], "2.1 GB"),
        ]),
        ("Large and MoE", [
            ("NemoChonk 95B (m1.5d4.0)*", by_key[("NemoChonk Nano 95B", "m1.5d4.0")]["speed"], "27.2 GB, embeddings in RAM"),
            ("Muse 30B (3.9b)†", by_key[("Muse Glimmer 1.5 30B", "3.9b")]["draft_speed"], "speculative drafting"),
            ("Qwen4 35B A3B (m1.5d4.0)", by_key[("Qwen4 35B A3B", "m1.5d4.0")]["speed"], "8.9 GB weights on GPU"),
        ]),
    ]
    w, h = CHART_W, 326
    ml, mr, mt, mb = 216, PLOT_MR, 16, 36
    pw = w - ml - mr
    ymax = 360.0
    px = lambda v: ml + (v / ymax) * pw

    elems = _grid_x(mt, h - mb, [(xt, str(xt)) for xt in (0, 100, 200, 300)], px)
    elems.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" class="svg-axis-label">tok/s</text>')
    y = mt + 14
    for gname, items in groups:
        elems.append(f'<text x="{ml}" y="{y:.1f}" class="svg-tick">{escape(gname)}</text>')
        y += 22
        for label, val, tip in items:
            bw = max(2.0, (val / ymax) * pw)
            elems.append(
                f'<g><title>{escape(label)}: {val:.1f} tok/s ({escape(tip)})</title>'
                f'<text x="{ml - 12}" y="{y + 4:.1f}" text-anchor="end" class="svg-pt">{escape(label)}</text>'
                f'<rect x="{ml}" y="{y - BAR_H / 2:.1f}" width="{bw:.1f}" height="{BAR_H:.1f}" fill="var(--or-accent)"/>'
                f'<text x="{ml + bw + 8:.1f}" y="{y + 4:.1f}" class="svg-val">{val:.0f}</text></g>'
            )
            y += 38
        y += 14
    return _svg(w, h, "Measured RTX 3090 decode speed by model", elems)


def decode_m5_bars_svg(mac_rows: List[dict]) -> str:
    by_label = {r["label"]: r for r in mac_rows}
    s, r4k, r32k = by_label["short*"], by_label["4k"], by_label["32k"]
    groups = [
        ("Muse 30B (3.0b), edit code", [
            ("1.3k prompt", s["edit"]),
            ("4k prompt", r4k["edit"]),
            ("32k prompt", r32k["edit"]),
        ]),
        ("Muse 30B (3.0b), write", [
            ("231-tok prompt", s["write"]),
            ("4k prompt", r4k["write"]),
            ("32k prompt", r32k["write"]),
        ]),
    ]
    w, h = CHART_W, 326
    ml, mr, mt, mb = 216, PLOT_MR, 16, 36
    pw = w - ml - mr
    ymax = 64.0
    px = lambda v: ml + (v / ymax) * pw

    elems = _grid_x(mt, h - mb, [(xt, str(xt)) for xt in (0, 16, 32, 48, 64)], px)
    elems.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" class="svg-axis-label">tok/s</text>')
    y = mt + 14
    for gname, items in groups:
        elems.append(f'<text x="{ml}" y="{y:.1f}" class="svg-tick">{escape(gname)}</text>')
        y += 22
        for label, val in items:
            bw = max(2.0, (val / ymax) * pw)
            elems.append(
                f'<g><title>{escape(gname)} ({escape(label)}): {val:.1f} tok/s</title>'
                f'<text x="{ml - 12}" y="{y + 4:.1f}" text-anchor="end" class="svg-pt">{escape(label)}</text>'
                f'<rect x="{ml}" y="{y - BAR_H / 2:.1f}" width="{bw:.1f}" height="{BAR_H:.1f}" fill="var(--or-accent)"/>'
                f'<text x="{ml + bw + 8:.1f}" y="{y + 4:.1f}" class="svg-val">{val:.0f}</text></g>'
            )
            y += 38
        y += 14
    return _svg(w, h, "Measured Apple M5 16 GB decode speed for Muse 30B 3.0b up to 32k context", elems)


def family_kl_svg(title: str, pts: List[dict], metric: str = "kl") -> str:
    """Clean Top-1 or KL vs GB curve for one published model family, auto-scaled from its JSON points."""
    ordered = sorted(pts, key=lambda r: r["gb"])
    gbs = [r["gb"] for r in ordered]
    is_top1 = metric == "top1"
    vals = [r["top1"] if is_top1 else r["kl"] for r in ordered]
    span_x = max(gbs) - min(gbs) or 1.0
    x0, x1 = max(0.0, min(gbs) - span_x * 0.14), max(gbs) + span_x * 0.14
    w, h = CHART_W, 400
    ml, mr, mt, mb = PLOT_ML, PLOT_MR, PLOT_MT, PLOT_MB
    pw, ph = w - ml - mr, h - mt - mb
    px = lambda g: ml + (g - x0) / (x1 - x0) * pw

    if is_top1:
        lo = math.floor((min(vals) - 1.5) / 2.0) * 2.0
        hi = min(100.0, math.ceil((max(vals) + 1.5) / 2.0) * 2.0)
        step = next((s for s in (1, 2, 5, 10) if (hi - lo) / s <= 6), 10)
        y0 = max(0.0, math.floor(lo / step) * step)
        y1 = min(100.0, math.ceil(hi / step) * step)
        if y1 <= y0:
            y0, y1, step = 0.0, 100.0, 20
        yticks = [(v, f"{v:.0f}%") for v in range(int(y0), int(y1) + 1, int(step))]
        y_label = "Top-1 vs BF16 (%)"
    else:
        ymax = max(vals) * 1.18 or 0.1
        step_candidates = (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5)
        step = next((s for s in step_candidates if ymax / s <= 6), 0.5)
        y0, y1 = 0.0, math.ceil(ymax / step) * step
        fmt = ".3f" if step < 0.02 else ".2f"
        n_y = int(round(y1 / step))
        yticks = [(i * step, f"{i * step:{fmt}}") for i in range(n_y + 1)]
        y_label = "KL vs BF16 (nats)"

    py = lambda v: mt + (1.0 - (v - y0) / (y1 - y0)) * ph
    elems = []
    elems.extend(_grid_y(ml, w - mr, yticks, py))
    elems.extend(_grid_x(mt, h - mb, [(x0 + (i / 5.0) * (x1 - x0), f"{x0 + (i / 5.0) * (x1 - x0):.1f}") for i in range(6)], px))
    elems.extend(_axes(ml, mt, w - mr, h - mb))
    elems.extend(_axis_titles(ml, pw, mt, ph, h, "Size (GB)", y_label))

    path = " ".join(f'{"M" if i == 0 else "L"}{px(r["gb"]):.1f},{py(r["top1"] if is_top1 else r["kl"]):.1f}' for i, r in enumerate(ordered))
    elems.append(f'<path d="{path}" fill="none" stroke="var(--or-accent)" stroke-width="{LINE_W}"/>')
    for i, r in enumerate(ordered):
        x, y = px(r["gb"]), py(r["top1"] if is_top1 else r["kl"])
        if is_top1:
            dx, dy, anchor = (8, 16, "start") if i == 0 else (-8, -10, "end")
        else:
            dx, dy, anchor = (-8, -12, "end") if i == len(ordered) - 1 else (8, -10, "start")
        elems.append(
            f'<g><title>{escape(title)} {escape(r["size"])}: {r["gb"]:.2f} GB, KL {r["kl"]:.4f}, Top-1 {r["top1"]:.1f}%</title>'
            f'{_circle(x, y, "var(--or-accent)")}'
            f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="svg-pt-accent">{escape(r["size"])}</text></g>'
        )
    return _svg(w, h, f"{title} {y_label} versus quant size", elems)
