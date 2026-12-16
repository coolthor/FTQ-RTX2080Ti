#!/usr/bin/env python3
"""Generate light and dark SVG benchmark charts for the FTQ README from raw results."""

from __future__ import annotations

import argparse
import html
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple


THEMES = {
    "light": {
        "bg": "#ffffff",
        "panel_bg": "#f8fafc",
        "border": "#e2e8f0",
        "grid": "#e2e8f0",
        "axis": "#94a3b8",
        "text": "#0f172a",
        "muted": "#475569",
        "subtle": "#64748b",
        "ftq": "#2563eb",
        "ftq_fill": "rgba(37, 99, 235, 0.10)",
        "decode": "#2563eb",
        "prefill": "#0d9488",
        "iq": "#d97706",
        "k": "#dc2626",
        "legacy": "#64748b",
        "baseline": "#475569",
        "badge_bg": "#eff6ff",
        "badge_border": "#bfdbfe",
        "badge_text": "#1d4ed8",
        "tick_ftq": "#2563eb",
    },
    "dark": {
        "bg": "#0d1117",
        "panel_bg": "#161b22",
        "border": "#30363d",
        "grid": "#21262d",
        "axis": "#6e7681",
        "text": "#f0f6fc",
        "muted": "#c9d1d9",
        "subtle": "#8b949e",
        "ftq": "#58a6ff",
        "ftq_fill": "rgba(88, 166, 255, 0.14)",
        "decode": "#58a6ff",
        "prefill": "#2dd4bf",
        "iq": "#f59e0b",
        "k": "#f87171",
        "legacy": "#9ca3af",
        "baseline": "#8b949e",
        "badge_bg": "#13233a",
        "badge_border": "#1f4b82",
        "badge_text": "#79c0ff",
        "tick_ftq": "#58a6ff",
    },
}

IQ_TYPES = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL"}
K_TYPES = {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"}
LEGACY_TYPES = {"Q4_0", "Q5_0", "Q8_0"}

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def parse_ftq_cli_info(path: Path) -> List[Tuple[float, int, int, int]]:
    rows: List[Tuple[float, int, int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5 and re.match(r"^\d+\.\d{3}$", parts[0]):
            rows.append((float(parts[0]), int(parts[1]), int(parts[3]), int(parts[4])))
    return rows


def parse_bench_file(path: Path) -> Dict:
    rows = []
    header = ""
    summary = ""
    mean_dsqnr = None
    geo_decode = None
    geo_prefill = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Benchmark:"):
            header = line.strip()
        elif line.startswith("Summary:"):
            summary = line.strip()
            m1 = re.search(r"Mean dSQNR = ([+-]?\d+\.\d+) dB", line)
            m2 = re.search(r"Decode = (\d+\.\d+)x", line)
            m3 = re.search(r"Prefill = (\d+\.\d+)x", line)
            if m1:
                mean_dsqnr = float(m1.group(1))
            if m2:
                geo_decode = float(m2.group(1))
            if m3:
                geo_prefill = float(m3.group(1))
        elif line.startswith("|") and not line.startswith("| GGUF"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 15:
                rows.append(
                    {
                        "gguf": cols[0],
                        "ftq": cols[1],
                        "g_bpw": float(cols[2]),
                        "f_bpw": float(cols[3]),
                        "g_sqnr": float(cols[4]),
                        "f_sqnr": float(cols[5]),
                        "dsqnr": float(cols[6]),
                        "g_err": float(cols[7]),
                        "f_err": float(cols[8]),
                        "gguf_decode_ms": float(cols[9].replace("ms", "").strip()),
                        "ftq_decode_ms": float(cols[10].replace("ms", "").strip()),
                        "decode_x": float(cols[11].replace("x", "").strip()),
                        "gguf_prefill_ms": float(cols[12].replace("ms", "").strip()),
                        "ftq_prefill_ms": float(cols[13].replace("ms", "").strip()),
                        "prefill_x": float(cols[14].replace("x", "").strip()),
                    }
                )
    return {
        "header": header,
        "summary": summary,
        "mean_dsqnr": mean_dsqnr,
        "geo_decode": geo_decode,
        "geo_prefill": geo_prefill,
        "rows": rows,
    }


def svg_header(width: int, height: int, theme: Dict[str, str], title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
        f'  <rect width="{width}" height="{height}" rx="12" fill="{theme["bg"]}"/>',
    ]


def gguf_family(name: str) -> str:
    if name in IQ_TYPES:
        return "iq"
    if name in K_TYPES:
        return "k"
    return "legacy"


def draw_marker(cx: float, cy: float, family: str, color: str, r: float = 4.2) -> str:
    if family == "ftq":
        return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}"/>'
    if family == "iq":
        pts = f"{cx:.1f},{cy-r*1.15:.1f} {cx+r*1.15:.1f},{cy:.1f} {cx:.1f},{cy+r*1.15:.1f} {cx-r*1.15:.1f},{cy:.1f}"
        return f'  <polygon points="{pts}" fill="{color}"/>'
    if family == "k":
        s = r * 1.7
        return f'  <rect x="{cx-s/2:.1f}" y="{cy-s/2:.1f}" width="{s:.1f}" height="{s:.1f}" rx="1" fill="{color}"/>'
    pts = f"{cx:.1f},{cy-r*1.1:.1f} {cx+r*1.05:.1f},{cy+r*0.9:.1f} {cx-r*1.05:.1f},{cy+r*0.9:.1f}"
    return f'  <polygon points="{pts}" fill="{color}"/>'


def build_bitrates_svg(ftq_rates: List[Tuple[float, int, int, int]], qwen_rows: List[Dict], theme: Dict[str, str]) -> str:
    W, H = 920, 310
    ml, mr = 148, 34
    pw = W - ml - mr
    x_min, x_max = 1.0, 8.75

    def sx(v: float) -> float:
        return ml + (v - x_min) / (x_max - x_min) * pw

    out = svg_header(W, H, theme, "FTQ 57 Bitrates vs GGUF Types")
    out.append(
        f'  <text x="28" y="34" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="{theme["text"]}">One Format Across 57 Bitrates (0.125 bpw Steps) vs. Discrete GGUF Types</text>'
    )
    out.append(
        f'  <text x="28" y="54" font-family="{FONT_SANS}" font-size="12" fill="{theme["muted"]}">FTQ supports every 0.125 bpw step from 1.000 to 8.000 bpw plus per-tile-row mixed precision within a tensor.</text>'
    )

    axis_y = 256
    for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        x = sx(v)
        out.append(f'  <line x1="{x:.1f}" y1="74" x2="{x:.1f}" y2="{axis_y}" stroke="{theme["grid"]}" stroke-width="1"/>')
        out.append(
            f'  <text x="{x:.1f}" y="{axis_y+18}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="{theme["subtle"]}">{v:.0f}</text>'
        )
    x85 = sx(8.5)
    out.append(f'  <line x1="{x85:.1f}" y1="74" x2="{x85:.1f}" y2="{axis_y}" stroke="{theme["grid"]}" stroke-width="1" stroke-dasharray="3 3"/>')
    out.append(
        f'  <text x="{x85:.1f}" y="{axis_y+18}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="{theme["subtle"]}">8.5</text>'
    )
    out.append(
        f'  <text x="{ml + pw/2:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{theme["muted"]}">Bits per Weight (FTQ nominal payload vs. Qwen4-35B-A3B measured G-BPW)</text>'
    )

    # Track bands
    tracks = [
        ("FTQ (57 rates)", 102, theme["ftq"], True),
        ("GGUF IQ-Quants", 162, theme["iq"], False),
        ("GGUF K & Legacy", 220, theme["k"], False),
    ]
    for label, ty, col, is_ftq in tracks:
        out.append(
            f'  <rect x="{ml-12}" y="{ty-24}" width="{pw+24}" height="48" rx="8" fill="{theme["panel_bg"]}" stroke="{theme["border"]}" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{ml-22}" y="{ty+4}" text-anchor="end" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{col}">{esc(label)}</text>'
        )
        y_line = ty if is_ftq else ty
        out.append(f'  <line x1="{sx(1.0):.1f}" y1="{y_line}" x2="{sx(8.5):.1f}" y2="{y_line}" stroke="{theme["axis"]}" stroke-width="1" opacity="0.45"/>')

    # FTQ 57 ticks
    y_ftq = 102
    for bpw, rq3, fine, _ in ftq_rates:
        x = sx(bpw)
        is_int = (rq3 % 8) == 0
        r = 4.3 if is_int else 2.7
        op = "1.0" if is_int else "0.78"
        out.append(f'  <circle cx="{x:.1f}" cy="{y_ftq}" r="{r}" fill="{theme["ftq"]}" opacity="{op}"/>')
        if is_int:
            out.append(
                f'  <text x="{x:.1f}" y="{y_ftq-11}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{theme["ftq"]}">{bpw:.0f}.0</text>'
            )
    out.append(
        f'  <text x="{sx(4.5):.1f}" y="{y_ftq+18}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{theme["muted"]}">57 discrete grids (1.000, 1.125, 1.250, ..., 8.000 bpw) + per-row mixed precision</text>'
    )

    # GGUF IQ points
    iq_rows = [r for r in qwen_rows if r["gguf"] in IQ_TYPES]
    y_iq = 162
    iq_offsets = {
        "IQ1_S": -12,
        "IQ1_M": 17,
        "IQ2_XXS": -12,
        "IQ2_XS": 17,
        "IQ2_S": -12,
        "IQ3_XXS": 17,
        "IQ3_S": -12,
        "IQ4_XS": 17,
        "IQ4_NL": -12,
    }
    for r in iq_rows:
        x = sx(r["g_bpw"])
        out.append(draw_marker(x, y_iq, "iq", theme["iq"], 4.4))
        dy = iq_offsets.get(r["gguf"], -12)
        out.append(
            f'  <text x="{x:.1f}" y="{y_iq+dy}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{theme["iq"]}">{esc(r["gguf"])}</text>'
        )

    # GGUF K & Legacy points
    k_leg_rows = [r for r in qwen_rows if r["gguf"] not in IQ_TYPES]
    # Group overlapping G-BPW (e.g. Q4_0/Q4_K at 4.500, Q5_0/Q5_K at 5.500) cleanly
    by_bpw: Dict[float, List[Dict]] = {}
    for r in k_leg_rows:
        by_bpw.setdefault(round(r["g_bpw"], 3), []).append(r)
    y_kl = 220
    alt = False
    for bpw in sorted(by_bpw.keys()):
        group = by_bpw[bpw]
        x = sx(bpw)
        has_k = any(r["gguf"] in K_TYPES for r in group)
        col = theme["k"] if has_k else theme["legacy"]
        shape = "k" if has_k else "legacy"
        out.append(draw_marker(x, y_kl, shape, col, 4.4))
        label = "/".join(r["gguf"] for r in group)
        dy = -12 if not alt else 17
        alt = not alt
        out.append(
            f'  <text x="{x:.1f}" y="{y_kl+dy}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{col}">{esc(label)}</text>'
        )

    out.append("</svg>")
    return "\n".join(out)


def build_quality_svg(
    qwen_data: Dict, ink_data: Dict, theme: Dict[str, str], subtitle_note: str
) -> str:
    W, H = 960, 468
    panels = [
        ("Qwen4-35B-A3B (Uniform K % 128)", qwen_data, 72, 446),
        ("Inkling-2-Mini (Irregular K = 1152)", ink_data, 526, 900),
    ]
    top, bot = 116, 396
    ph = bot - top
    x_min, x_max = 1.2, 8.75
    log_min, log_max = -5.0, -0.25  # 1e-5 to ~0.56

    out = svg_header(W, H, theme, "Normalized Weight MSE vs Effective BPW")
    out.append(
        f'  <text x="28" y="34" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="{theme["text"]}">Weight Quantization Error (NMSE) vs. Effective Storage Budget</text>'
    )
    out.append(
        f'  <text x="28" y="54" font-family="{FONT_SANS}" font-size="12" fill="{theme["muted"]}">{esc(subtitle_note)}</text>'
    )

    # Legend centered cleanly above panel titles
    leg_items = [
        ("FTQ (measured curve)", "ftq", theme["ftq"]),
        ("GGUF IQ-quants", "iq", theme["iq"]),
        ("GGUF K-quants", "k", theme["k"]),
        ("GGUF Legacy", "legacy", theme["legacy"]),
    ]
    lx = 92
    for name, fam, col in leg_items:
        out.append(draw_marker(lx, 78, fam, col, 4.3))
        if fam == "ftq":
            out.append(f'  <line x1="{lx-12}" y1="78" x2="{lx+12}" y2="78" stroke="{col}" stroke-width="2.2"/>')
        out.append(
            f'  <text x="{lx+16}" y="82" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{theme["muted"]}">{esc(name)}</text>'
        )
        lx += 195 if fam == "ftq" else 170

    # Key labels placed cleanly on the higher-MSE (upper/right) side away from FTQ curve
    qwen_labels = {
        "IQ1_M": (7, -5),
        "IQ2_XXS": (5, -8),
        "Q2_K": (7, -3),
        "Q3_K": (7, -6),
        "Q4_K": (7, -6),
        "Q5_K": (7, -6),
        "Q6_K": (7, -6),
        "Q8_0": (-4, -10),
    }
    ink_labels = {
        "IQ1_M": (7, -6),
        "IQ2_XXS": (7, -8),
        "Q2_K": (7, -6),
        "Q3_K": (7, -6),
        "Q4_K": (7, -6),
        "Q5_K": (7, -6),
        "Q6_K": (7, -6),
        "Q8_0": (-4, -10),
    }

    ytick_labels = [(-1, "0.1"), (-2, "0.01"), (-3, "1e-3"), (-4, "1e-4"), (-5, "1e-5")]

    for idx, (ptitle, pdata, x0, x1) in enumerate(panels):
        pw = x1 - x0

        def sx(v: float) -> float:
            return x0 + (v - x_min) / (x_max - x_min) * pw

        def sy_nmse(nmse: float) -> float:
            lv = max(log_min, min(log_max, math.log10(max(nmse, 1e-12))))
            return bot - (lv - log_min) / (log_max - log_min) * ph

        out.append(
            f'  <rect x="{x0}" y="{top}" width="{pw}" height="{ph}" rx="6" fill="{theme["panel_bg"]}" stroke="{theme["border"]}" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{x0 + pw/2:.1f}" y="{top-9}" text-anchor="middle" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{theme["text"]}">{esc(ptitle)}</text>'
        )

        for exp, ylbl in ytick_labels:
            yy = sy_nmse(10.0 ** exp)
            out.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{theme["grid"]}" stroke-width="1"/>')
            if idx == 0:
                out.append(
                    f'  <text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.2" fill="{theme["subtle"]}">{esc(ylbl)}</text>'
                )
        for xv in [2, 3, 4, 5, 6, 7, 8]:
            xx = sx(xv)
            out.append(f'  <line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{bot}" stroke="{theme["grid"]}" stroke-width="1"/>')
            out.append(
                f'  <text x="{xx:.1f}" y="{bot+17}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="{theme["subtle"]}">{xv}</text>'
            )

        rows = pdata["rows"]
        # Dedup FTQ measured points by rounded F-BPW
        ftq_pts: Dict[float, Tuple[float, float]] = {}
        mse_ratios: List[float] = []
        for r in rows:
            g_nmse = 10.0 ** (-r["g_sqnr"] / 10.0)
            f_nmse = 10.0 ** (-r["f_sqnr"] / 10.0)
            mse_ratios.append(g_nmse / f_nmse)
            ftq_pts.setdefault(round(r["f_bpw"], 3), (r["f_bpw"], f_nmse))
        sorted_ftq = sorted(ftq_pts.values())

        # GGUF scatter points + selected labels (draw first so FTQ curve stays crisp on top)
        lmap = qwen_labels if idx == 0 else ink_labels
        for r in rows:
            fam = gguf_family(r["gguf"])
            col = theme[fam]
            g_nmse = 10.0 ** (-r["g_sqnr"] / 10.0)
            gx, gy = sx(r["g_bpw"]), sy_nmse(g_nmse)
            out.append(draw_marker(gx, gy, fam, col, 4.1))
            if r["gguf"] in lmap:
                dx, dy = lmap[r["gguf"]]
                anchor = "end" if dx < 0 else "start"
                out.append(
                    f'  <text x="{gx+dx:.1f}" y="{gy+dy:.1f}" text-anchor="{anchor}" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{col}">{esc(r["gguf"])}</text>'
                )

        # FTQ line + markers
        poly_pts = " ".join(f"{sx(x):.1f},{sy_nmse(y):.1f}" for x, y in sorted_ftq)
        out.append(f'  <polyline fill="none" stroke="{theme["ftq"]}" stroke-width="2.6" points="{poly_pts}"/>')
        for fx, fy in sorted_ftq:
            out.append(draw_marker(sx(fx), sy_nmse(fy), "ftq", theme["ftq"], 3.9))

        # Geomean MSE reduction badge in open top-right area
        geo_ratio = math.exp(sum(math.log(v) for v in mse_ratios) / len(mse_ratios))
        geo_red_pct = (1.0 - 1.0 / geo_ratio) * 100.0
        bx, by = x1 - 214, top + 14
        btxt = f"Geomean: -{geo_red_pct:.1f}% MSE ({geo_ratio:.2f}x)"
        out.append(
            f'  <rect x="{bx}" y="{by}" width="200" height="24" rx="6" fill="{theme["badge_bg"]}" stroke="{theme["badge_border"]}" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{bx+100}" y="{by+16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.6" font-weight="700" fill="{theme["badge_text"]}">{esc(btxt)}</text>'
        )

        out.append(
            f'  <text x="{x0 + pw/2:.1f}" y="{bot+37}" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{theme["muted"]}">Effective Bits per Weight (BPW)</text>'
        )

    out.append(
        f'  <text x="18" y="{(top+bot)/2:.1f}" transform="rotate(-90 18 {(top+bot)/2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{theme["muted"]}">Normalized Weight MSE (log scale, lower is better)</text>'
    )
    out.append(
        f'  <text x="28" y="{H-12}" font-family="{FONT_SANS}" font-size="10.5" fill="{theme["subtle"]}">Source: FTQ benchmarks/bench_vs_gguf (synthetic Gaussian weights, GPU-EXACT unrotated). NMSE = sum((w-w_hat)^2) / sum(w^2) = 10^(-SQNR/10).</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def build_speedup_svg(model: str, panels: List[Tuple[str, Dict]], theme: Dict[str, str]) -> str:
    """Show every GGUF pair, keeping timing outliers visible without compressing the scale."""
    pairs = [(r["gguf"], r["ftq"]) for r in panels[0][1]["rows"]]
    if len(set(pairs)) != 17 or len(pairs) != 17:
        raise ValueError("Expected 17 distinct format pairs")
    for label, data in panels:
        if pairs != [(r["gguf"], r["ftq"]) for r in data["rows"]]:
            raise ValueError(f"Inconsistent format pairs for {label}")
        if not data["geo_decode"] or not data["geo_prefill"]:
            raise ValueError(f"Incomplete timing summary for {label}")

    width, height = 1080, 846
    title = f"{model} · Core-layer latency ratios"
    out = svg_header(width, height, theme, title)

    def text(x, y, value, size=13, weight=500, anchor="start", color="text", mono=False):
        font = FONT_MONO if mono else FONT_SANS
        out.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}" fill="{theme[color]}">{esc(value)}</text>')

    def rect(x, y, w, h, color, opacity=1, radius=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                   f'fill="{theme[color]}" opacity="{opacity}"/>')

    text(24, 35, title, 22, 700)
    text(24, 60, "GGUF time / FTQ time   ·   1.00× is parity   ·   Decode M=1   /   Prefill M=512", 14, color="muted")
    for i, (key, caption) in enumerate([("prefill", "Above parity"), ("iq", "Below parity")]):
        rect(800 + 132*i, 27, 11, 11, key, radius=2)
        text(818 + 132*i, 37, caption, 13, 600)
    text(24, 128, "GGUF", 13, 700)
    text(116, 128, "FTQ", 13, 700)
    rect(16, 142, 1048, 42, "badge_bg", radius=6)
    text(24, 168, "17-pair geomean", 15, 700)
    for i, (gguf, ftq) in enumerate(pairs):
        y = 191 + 30*i
        if i % 2 == 0:
            rect(16, y, 1048, 30, "panel_bg")
        text(24, y+20, gguf, 13, 650, mono=True)
        text(116, y+20, ftq, 12, color="muted", mono=True)

    col = 810 / len(panels)
    for j, (label, data) in enumerate(panels):
        left = 252 + col*j
        center = left + col/2
        rect(left, 84, 1, 619, "border")
        text(center, 102, label, 14, 700, "middle")
        for k, phase in enumerate(("decode", "prefill")):
            x = left + col*(k+0.5)/2
            text(x, 128, phase.title(), 13, 600, "middle", "muted")
            text(x, 169, f"{data['geo_'+phase]:.2f}×", 17, 750, "middle", "badge_text", True)
            for i, row in enumerate(data["rows"]):
                v = row[phase+"_x"]
                y = 191 + 30*i
                # Bounded shading preserves the exact printed value for every outlier.
                intensity = min(0.36, 0.08 + abs(v-1)*0.85)
                if v != 1:
                    rect(x-44, y+2, 88, 26, "prefill" if v > 1 else "iq", round(intensity, 3), 4)
                text(x, y+20, f"{v:.2f}×", 13, 600, "middle", mono=True)
        error_ratio = math.exp(sum(math.log(r["f_err"]/r["g_err"]) for r in data["rows"]) / len(pairs))
        text(center, 728, f"{error_ratio:.3f}×", 14, 700, "middle", mono=True)

    text(24, 728, "Decode L2 error · FTQ / GGUF", 13, 700)
    rect(20, 745, 1040, 1, "border")
    text(24, 768, "Error row: geometric mean of 17 relative L2 error ratios at M=1. Lower is better.", 13, color="muted")
    text(24, 790, "Prefill timings only. M=512 output accuracy has not been verified. IQ1_M strongly affects the CUDA prefill means.", 13, 600)
    text(24, 812, "GPU-EXACT Gaussian weights · 256 MiB cold cache · minimum of 20 runs · synthetic layer schedules, not tokens/s.", 13, color="muted")
    text(24, 833, "RTX 4090 and both M5 Ultra runs: llama.cpp e5832c6df.   * PRO 6000: historical reference, 227485738, 10 runs.", 13, color="muted")
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()

    rdir = args.results_dir
    odir = args.out_dir
    odir.mkdir(parents=True, exist_ok=True)

    ftq_rates = parse_ftq_cli_info(rdir / "ftq_cli_info.txt")
    metal_qwen = parse_bench_file(rdir / "metal_m5ultra_qwen4.txt")

    cuda_qwen_path = rdir / "cuda_pro6000_qwen4.txt"
    cuda_ink_path = rdir / "cuda_pro6000_inkling2.txt"
    metal_ink_path = rdir / "metal_m5ultra_inkling2.txt"

    for mode, theme in THEMES.items():
        (odir / f"bitrates-coverage-{mode}.svg").write_text(
            build_bitrates_svg(ftq_rates, metal_qwen["rows"], theme), encoding="utf-8"
        )

    if cuda_qwen_path.exists() and cuda_ink_path.exists():
        cuda_qwen = parse_bench_file(cuda_qwen_path)
        cuda_ink = parse_bench_file(cuda_ink_path)
        for mode, theme in THEMES.items():
            (odir / f"quality-mse-bpw-{mode}.svg").write_text(
                build_quality_svg(
                    cuda_qwen,
                    cuda_ink,
                    theme,
                    "Normalized Weight MSE on RTX PRO 6000 Blackwell (GPU-EXACT unrotated). Lower is better.",
                ),
                encoding="utf-8",
            )
        devices = [
            ("RTX 4090 · CUDA", "cuda_4090"),
            ("M5 Ultra · Metal run 1", "metal_m5ultra"),
            ("M5 Ultra · Metal run 2", "metal_m5ultra_repeat"),
            ("PRO 6000 · CUDA *", "cuda_pro6000"),
        ]
        for key, model, suffix in [("qwen4", "Qwen4-35B-A3B", ""), ("inkling2", "Inkling-2-Mini", "-inkling2")]:
            panels = [(label, parse_bench_file(rdir / f"{prefix}_{key}.txt")) for label, prefix in devices]
            for mode, theme in THEMES.items():
                (odir / f"speedup-vs-gguf{suffix}-{mode}.svg").write_text(
                    build_speedup_svg(model, panels, theme), encoding="utf-8"
                )
    elif metal_ink_path.exists():
        print("Notice: CUDA raw outputs not yet present; generated bitrates-coverage only.")


if __name__ == "__main__":
    main()
