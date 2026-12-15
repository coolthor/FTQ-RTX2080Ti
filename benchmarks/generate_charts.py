#!/usr/bin/env python3
"""Generate light and dark SVG benchmark charts for the FTQ README from raw results."""

from __future__ import annotations

import argparse
import html
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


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


def build_speedup_svg(
    cuda_qwen: Dict,
    cuda_4090_qwen: Optional[Dict],
    metal_qwen: Dict,
    theme: Dict[str, str],
    subtitle_note: str,
) -> str:
    selected = ["IQ2_XXS", "IQ2_S", "Q2_K", "IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K"]
    panels = [("NVIDIA RTX PRO 6000 Blackwell (CUDA sm_120, W8A8=ON)", cuda_qwen)]
    if cuda_4090_qwen is not None:
        panels.append(("NVIDIA GeForce RTX 4090 (CUDA sm_89, W8A8=ON)", cuda_4090_qwen))
    panels.append(("Apple M5 Ultra (Metal 4)", metal_qwen))

    W = 960
    x0, x1 = 68, 928
    pw = x1 - x0
    ph = 136
    step_y = 204
    base_top = 112
    H = base_top + len(panels) * step_y + 26

    # Auto y_max rounded nicely
    max_val = 1.4
    for _, pdata in panels:
        by_name = {r["gguf"]: r for r in pdata["rows"]}
        for g in selected:
            r = by_name[g]
            max_val = max(max_val, r["decode_x"], r["prefill_x"])
    y_max = math.ceil(max_val * 5.0) / 5.0 + 0.15

    out = svg_header(W, H, theme, "Decode & Prefill Speedup vs GGUF")
    out.append(
        f'  <text x="28" y="34" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="{theme["text"]}">Decode &amp; Prefill Speedup vs. GGUF (Qwen4-35B-A3B Core-Layer Forward)</text>'
    )
    out.append(
        f'  <text x="28" y="54" font-family="{FONT_SANS}" font-size="12" fill="{theme["muted"]}">{esc(subtitle_note)}</text>'
    )

    # Legend cleanly separated above panels
    out.append(f'  <rect x="68" y="68" width="12" height="12" rx="2" fill="{theme["decode"]}"/>')
    out.append(f'  <text x="85" y="78" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{theme["muted"]}">Decode (M=1)</text>')
    out.append(f'  <rect x="195" y="68" width="12" height="12" rx="2" fill="{theme["prefill"]}"/>')
    out.append(f'  <text x="212" y="78" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{theme["muted"]}">Prefill (M=512)</text>')
    out.append(f'  <line x1="335" y1="74" x2="360" y2="74" stroke="{theme["baseline"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    out.append(f'  <text x="366" y="78" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{theme["subtle"]}">1.0x parity baseline (&gt;1.0x = FTQ faster)</text>')

    y_step = 0.5 if y_max > 2.2 else 0.25
    last_bot = base_top + (len(panels) - 1) * step_y + ph
    for idx, (ptitle, pdata) in enumerate(panels):
        top = base_top + idx * step_y
        bot = top + ph

        def sy(v: float) -> float:
            return bot - (v / y_max) * ph

        out.append(
            f'  <rect x="{x0}" y="{top}" width="{pw}" height="{ph}" rx="6" fill="{theme["panel_bg"]}" stroke="{theme["border"]}" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{x0}" y="{top-10}" text-anchor="start" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{theme["text"]}">{esc(ptitle)}</text>'
        )

        # Geomean pill right-aligned in header row (never overlaps bars)
        if pdata["geo_decode"] is not None and pdata["geo_prefill"] is not None:
            bx, by = x1 - 332, top - 25
            btxt = f"17-type Geomean: Decode {pdata['geo_decode']:.2f}x · Prefill {pdata['geo_prefill']:.2f}x"
            out.append(
                f'  <rect x="{bx}" y="{by}" width="332" height="20" rx="6" fill="{theme["badge_bg"]}" stroke="{theme["badge_border"]}" stroke-width="1"/>'
            )
            out.append(
                f'  <text x="{bx+166}" y="{by+14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" font-weight="700" fill="{theme["badge_text"]}">{esc(btxt)}</text>'
            )

        yv = y_step
        while yv < y_max - 1e-6:
            yy = sy(yv)
            is_base = abs(yv - 1.0) < 1e-6
            col = theme["baseline"] if is_base else theme["grid"]
            dash = ' stroke-dasharray="5 4"' if is_base else ""
            sw = "1.5" if is_base else "1"
            out.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"{dash}/>')
            lbl = "1.0x" if is_base else f"{yv:.2g}x"
            out.append(
                f'  <text x="{x0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{theme["subtle"]}">{lbl}</text>'
            )
            yv += y_step

        if abs(1.0 % y_step) > 1e-6:
            y1 = sy(1.0)
            out.append(f'  <line x1="{x0}" y1="{y1:.1f}" x2="{x1}" y2="{y1:.1f}" stroke="{theme["baseline"]}" stroke-width="1.5" stroke-dasharray="5 4"/>')

        by_name = {r["gguf"]: r for r in pdata["rows"]}
        slot_w = pw / len(selected)
        bar_w = 24.0
        gap = 6.0
        for j, g in enumerate(selected):
            r = by_name[g]
            cx = x0 + (j + 0.5) * slot_w
            for bidx, (val, bcol) in enumerate([(r["decode_x"], theme["decode"]), (r["prefill_x"], theme["prefill"])]):
                bx = cx - bar_w - gap / 2 if bidx == 0 else cx + gap / 2
                by = sy(val)
                bh = bot - by
                out.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{bcol}"/>')
                out.append(
                    f'  <text x="{bx + bar_w/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.2" font-weight="600" fill="{theme["muted"]}">{val:.2f}</text>'
                )
            out.append(
                f'  <text x="{cx:.1f}" y="{bot+15}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" font-weight="700" fill="{theme["text"]}">{esc(r["gguf"])}</text>'
            )
            out.append(
                f'  <text x="{cx:.1f}" y="{bot+27}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" font-weight="600" fill="{theme["ftq"]}">{esc(r["ftq"])}</text>'
            )

    mid_y = (base_top + last_bot) / 2.0
    out.append(
        f'  <text x="18" y="{mid_y:.1f}" transform="rotate(-90 18 {mid_y:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{theme["muted"]}">Speedup (GGUF latency / FTQ latency, &gt;1x = FTQ faster)</text>'
    )
    out.append(
        f'  <text x="{x0 + pw/2:.1f}" y="{last_bot+50}" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{theme["muted"]}">Matched-BPW Format Pairs — Top: GGUF Baseline · Bottom: Equivalent FTQ Type</text>'
    )
    out.append(
        f'  <text x="28" y="{H-12}" font-family="{FONT_SANS}" font-size="10.5" fill="{theme["subtle"]}">Synthetic core-layer graphs scaled to full-model schedule (cold VRAM 256 MiB, min of 10 iters; 20 on M5 Ultra, W8A8=ON on CUDA). All values below 1.0x retained.</text>'
    )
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
    cuda_4090_qwen_path = rdir / "cuda_4090_qwen4.txt"
    metal_ink_path = rdir / "metal_m5ultra_inkling2.txt"

    for mode, theme in THEMES.items():
        (odir / f"bitrates-coverage-{mode}.svg").write_text(
            build_bitrates_svg(ftq_rates, metal_qwen["rows"], theme), encoding="utf-8"
        )

    if cuda_qwen_path.exists() and cuda_ink_path.exists():
        cuda_qwen = parse_bench_file(cuda_qwen_path)
        cuda_ink = parse_bench_file(cuda_ink_path)
        cuda_4090_qwen = parse_bench_file(cuda_4090_qwen_path) if cuda_4090_qwen_path.exists() else None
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
            (odir / f"speedup-vs-gguf-{mode}.svg").write_text(
                build_speedup_svg(
                    cuda_qwen,
                    cuda_4090_qwen,
                    metal_qwen,
                    theme,
                    "Latency ratio (GGUF / FTQ) across matched-bpw pairs on PRO 6000 CUDA, RTX 4090 CUDA, and M5 Ultra Metal.",
                ),
                encoding="utf-8",
            )
    elif metal_ink_path.exists():
        print("Notice: CUDA raw outputs not yet present; generated bitrates-coverage only.")


if __name__ == "__main__":
    main()
