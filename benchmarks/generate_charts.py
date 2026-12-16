#!/usr/bin/env python3
"""Generate light and dark SVG benchmark charts for the FTQ README from raw results."""

from __future__ import annotations

import argparse
import html
import re
from math import log10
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


# Bytes per 256 weights, including per-block metadata. A mixture of types
# must never be published under the label of a single native format.
NATIVE_BYTES_256 = {
    "IQ1_S": 50, "IQ1_M": 56, "IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82,
    "Q2_K": 84, "IQ3_XXS": 98, "IQ3_S": 110, "Q3_K": 110, "IQ4_XS": 136,
    "Q4_0": 144, "IQ4_NL": 144, "Q4_K": 144, "Q5_0": 176, "Q5_K": 176,
    "Q6_K": 210, "Q8_0": 272,
}


def parse_bench_file(path: Path) -> Dict:
    """Split archived paired logs into independent series before plotting."""
    series = {"ftq": {}, "gguf": {}}
    header = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Benchmark:"):
            header = line
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if cols[0] in ("GGUF", "Format"):
            continue
        if len(cols) == 15:
            # Only the GGUF side of legacy Inkling logs could change format.
            samples = [[cols[i] for i in (1, 3, 5, 8, 10, 13)]]
            if not ("Inkling" in header and cols[0] in INKLING_FALLBACKS):
                samples.append([cols[i] for i in (0, 2, 4, 7, 9, 12)])
        elif len(cols) == 6:
            samples = [cols]
        else:
            raise ValueError(f"Unknown row layout in {path}")
        for name, bpw, sqnr, err, decode, prefill in samples:
            family = "ftq" if name.startswith("FTQ_") else "gguf"
            row = dict(name=name, bpw=float(bpw), sqnr=float(sqnr), err=float(err),
                       decode=float(decode.split()[0]), prefill=float(prefill.split()[0]))
            if series[family].setdefault(name, row) != row:
                raise ValueError(f"Conflicting measurements for {name}")
    expected = INKLING_NATIVE if "Inkling" in header else INKLING_NATIVE | set(INKLING_FALLBACKS)
    if not header or set(series["gguf"]) != expected or len(series["ftq"]) != 13:
        raise ValueError(f"Unexpected native format list in {path}")
    for name, row in series["gguf"].items():
        # BPW is printed to three decimal places in the logs.
        if not abs(row["bpw"] - NATIVE_BYTES_256[name] / 32) <= 0.00050001:
            raise ValueError(f"{path}: {name} storage cost does not match the native type")
    return {k: sorted(v.values(), key=lambda r: r["bpw"]) for k, v in series.items()}


def svg_header(width: int, height: int, theme: Dict[str, str], title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
        f'  <rect width="{width}" height="{height}" rx="12" fill="{theme["bg"]}"/>',
    ]


def drawing_tools(out, theme):
    def text(x, y, value, size=13, weight=500, anchor="start", color="text", mono=False):
        font = FONT_MONO if mono else FONT_SANS
        out.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}" fill="{theme[color]}">{esc(value)}</text>')

    def rect(x, y, w, h, color, opacity=1, radius=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                   f'fill="{theme[color]}" opacity="{opacity}"/>')

    return text, rect


def build_bitrates_svg(ftq_rates: List[Tuple[float, int, int, int]], qwen_rows: List[Dict], theme: Dict[str, str]) -> str:
    rates = [rate for rate, _, _, _ in ftq_rates]
    if rates != [q / 8 for q in range(8, 65)]:
        raise ValueError("Expected all 57 FTQ payload rates")
    # Round the printed GGUF bpw back to whole bytes per 256 weights.
    formats = {r["name"]: round(r["bpw"] * 32) / 32 for r in qwen_rows}
    if set(formats) != INKLING_NATIVE | set(INKLING_FALLBACKS):
        raise ValueError("Unexpected GGUF type list")
    title = "Bitrate choices by tensor width"
    out = svg_header(1080, 604, theme, title)
    text, rect = drawing_tools(out, theme)
    text(26, 36, title, 25, 750)
    text(26, 63, "FTQ offers 57 payload rates from 1 to 8 bpw in 0.125 steps. All 57 fit both widths without padding.", 15, 500, color="muted")
    x0, x1 = 226, 1030
    def sx(v):
        return x0 + (v-1) * (x1-x0) / 7.5

    text(26, 104, "Effective bpw", 14, 700)
    for value in [1, 2, 3, 4, 5, 6, 7, 8, 8.5]:
        x = sx(value)
        text(x, 104, str(value), 13, 600, "middle", "muted", True)
        rect(x, 114, 1, 290, "border")
    for y, width in [(123, 2048), (273, 1152)]:
        valid = {k: v for k, v in formats.items() if width == 2048 or k in INKLING_NATIVE}
        points = sorted(set(valid.values()))
        rect(16, y, 1048, 33, "badge_bg", radius=5)
        text(26, y+22, f"K = {width:,}", 16, 700, color="badge_text")
        text(226, y+22, f"FTQ  57 rates      /      GGUF  {len(valid)} native types at {len(points)} distinct rates", 14, 650, color="badge_text")
        text(26, y+67, "FTQ", 16, 750, color="prefill")
        text(26, y+109, "GGUF types", 15, 700, color="iq")
        rect(x0, y+61, x1-x0, 1, "border")
        rect(x0, y+103, x1-x0, 1, "border")
        for rate in rates:
            h = 24 if rate.is_integer() else 15
            rect(round(sx(rate + 16/width)-3.5, 2), y+61-h/2, 7, h, "prefill", radius=2)
        for v in points:
            x = round(sx(v), 2)
            types = [k for k, bpw in valid.items() if bpw == v]
            radius = 3.0 if v in (2.5625, 2.625) else 4.7
            for n, name in enumerate(types):
                cy = y + 103 + (n-(len(types)-1)/2)*11
                out.append(f'<circle cx="{x}" cy="{cy}" r="{radius}" fill="{theme["iq"]}"><title>{name} · {v:g} bpw</title></circle>')
            if width == 1152:
                text(x, y+132, " / ".join(types), 12, 600, "middle", "muted", True)
    rect(20, 426, 1040, 1, "border")
    text(26, 454, "Within one FTQ tensor", 16, 700)
    text(26, 479, "Assign a rate to each 16-row tile band.", 13, 500, color="muted")
    for i, rate in enumerate([2, 2.375, 3.5]):
        y = 448 + 23*i
        text(325, y+12, f"{rate:.3f} bpw", 13, 600, mono=True)
        rect(425, y, 183, 15, "border", radius=3)
        rect(425, y, rate * 48, 15, "prefill", 0.68 + 0.15*i, 3)
    rect(657, 440, 1, 76, "border")
    text(683, 454, "Codebooks & row scales", 16, 700)
    text(683, 479, "INT8 or FP16 lookup tables · 512 or 1,024 entries", 13)
    text(683, 502, "FP16 or FP32 scales · Custom codebooks supported", 13)
    rect(20, 530, 1040, 1, "border")
    text(26, 555, "Each bar is one FTQ rate. Each dot is one of the 17 tested GGUF types. Stacked dots share the same storage cost.", 13, 600)
    text(26, 580, "K is the number of weights per row. Rates include FP16 row scales for FTQ and block metadata for GGUF. File headers are excluded.", 13, color="muted")
    out.append("</svg>")
    return "\n".join(out)


# llama.cpp fallback_type_for on the K=1152 expert down projection.
INKLING_FALLBACKS = {
    **{name: ("IQ4_NL", 4.5) for name in sorted(IQ_TYPES - {"IQ4_NL"})},
    "Q2_K": ("Q4_0", 4.5), "Q3_K": ("Q4_0", 4.5), "Q4_K": ("Q5_0", 5.5),
    "Q5_K": ("Q5_1", 6.0), "Q6_K": ("Q8_0", 8.5),
}
INKLING_NATIVE = {"Q4_0", "IQ4_NL", "Q5_0", "Q8_0"}


def irregular_table() -> str:
    lines = [
        "| Requested GGUF type | Native at `K=1152` | llama.cpp fallback | Fallback bpw on this tensor |",
        "| :--- | :--- | :--- | ---: |",
    ]
    for actual, bpw in dict.fromkeys(INKLING_FALLBACKS.values()):
        names = ", ".join(f"`{name}`" for name, (fallback, _) in INKLING_FALLBACKS.items() if fallback == actual)
        lines.append(f"| {names} | Unsupported | `{actual}` | {bpw:.3f} |")
    return "\n".join(lines)


def update_readme(path: Path, qwen: Dict, ink: Dict) -> None:
    summary = []
    for model, data in [("Qwen4-35B-A3B", qwen), ("Inkling-2-Mini", ink)]:
        summary.append(f"- **{model}** · {len(data['ftq'])} FTQ rates and {len(data['gguf'])} native GGUF types measured.")
    doc = path.read_text(encoding="utf-8")
    for key, content in [("quality-summary", "\n".join(summary)), ("irregular-table", irregular_table())]:
        start, end = f"<!-- {key} -->", f"<!-- /{key} -->"
        if doc.count(start) != 1 or doc.count(end) != 1:
            raise ValueError(f"Missing or duplicate README markers for {key}")
        left = doc.index(start) + len(start)
        right = doc.index(end, left)
        doc = doc[:left] + "\n" + content + "\n" + doc[right:]
    path.write_text(doc, encoding="utf-8")


def build_quality_svg(qwen_data: Dict, ink_data: Dict, theme: Dict[str, str]) -> str:
    title = "Quality at measured storage costs"
    out = svg_header(1080, 790, theme, title)
    text, rect = drawing_tools(out, theme)
    text(24, 36, title, 24, 750)
    text(24, 62, "Further left uses fewer bits per weight. Lower points have less error. Both error axes are logarithmic.", 14, color="muted")
    rect(780, 21, 13, 13, "prefill", radius=2)
    text(802, 34, "FTQ", 15, 700)
    out.append(f'<circle cx="880" cy="27" r="6" fill="none" stroke="{theme["ftq"]}" stroke-width="2"/>')
    text(895, 34, "Native GGUF types", 15, 700)
    for i, (model, data) in enumerate([("Qwen4-35B-A3B", qwen_data), ("Inkling-2-Mini", ink_data)]):
        top = 84 + i*305
        rect(16, top, 1048, 35, "badge_bg", radius=5)
        text(26, top+24, model, 17, 700, color="badge_text")
        text(1047, top+23, f'{len(data["ftq"])} FTQ rates    /    {len(data["gguf"])} native GGUF types', 14, 600, "end", "badge_text")
        for j, (label, low, high, ticks) in enumerate([
            ("Weight NMSE (%)", 0.001, 100, [0.001, 0.01, 0.1, 1, 10, 100]),
            ("Decode output L2 error (%)", 0.4, 160, [0.5, 1, 3, 10, 30, 100]),
        ]):
            x0, y0 = 78 + j*525, top + 74
            text(x0, y0-14, label, 14, 700)
            text(x0+444, y0-14, "Effective bpw", 13, 600, "end", "muted")

            def sy(value):
                if not low <= value <= high:
                    raise ValueError(f"Error outside plot bounds: {value}")
                return round(y0 + 185 * log10(high/value) / log10(high/low), 3)

            for tick in ticks:
                y = sy(tick)
                rect(x0, y, 444, 1, "border")
                text(x0-9, y+4, str(tick), 12, 500, "end", "muted", True)
            for tick in [1, 2, 3, 4, 5, 6, 7, 8, 8.5]:
                x = x0 + 58*(tick-1)
                rect(x, y0, 1, 185, "grid")
                text(x, y0+205, str(tick), 12, 500, "middle", "muted", True)
            for fmt in ("ftq", "gguf"):
                for r in data[fmt]:
                    bpw = r["bpw"]
                    error = r["err"] if j else 100 * 10**(-r["sqnr"]/10)
                    x, y = round(x0 + 58*(bpw-1), 3), sy(error)
                    tip = f'<title>{esc(r["name"])} · {bpw:.3f} bpw · {error:.5g}%</title>'
                    if fmt == "ftq":
                        out.append(f'<rect x="{x-5}" y="{y-5}" width="10" height="10" rx="1" fill="{theme["prefill"]}">{tip}</rect>')
                    else:
                        out.append(f'<circle cx="{x}" cy="{y}" r="5" fill="none" stroke="{theme["ftq"]}" stroke-width="2">{tip}</circle>')
    text(24, 714, "Inkling · 13 of 17 GGUF types lack native support at K=1152. No substitute formats are plotted.", 14, 700)
    text(24, 741, "Each point uses its own measured bpw including scales and block metadata. Repeated formats appear once.", 13, color="muted")
    text(24, 767, "RTX 4090 · Gaussian weights · Seed 42 · GPU-EXACT · 32 passes · Hadamard off · M=1 against FP32 · DeltaNet / loop block", 13)
    out.append("</svg>")
    return "\n".join(out)


def build_latency_svg(model: str, panels: List[Tuple[str, Dict]], theme: Dict[str, str]) -> str:
    """Keep timings in milliseconds and separate formats by family."""
    ink = model == "Inkling-2-Mini"
    height = 750 if ink else 1101
    title = f"{model} · Core-layer latency"
    out = svg_header(1080, height, theme, title)
    text, rect = drawing_tools(out, theme)
    text(24, 35, title, 23, 750)
    text(24, 61, "Milliseconds per synthetic forward pass   /   Decode M=1   /   Prefill M=512   /   Lower is faster", 14, color="muted")
    step = 820 / len(panels)
    text(24, 118, "Format", 14, 700)
    text(223, 118, "bpw", 14, 700, "end")
    for n, (label, _) in enumerate(panels):
        center = 242 + step*(n+0.5)
        text(center, 92, label, 14, 700, "middle")
        for k, phase in enumerate(["Decode", "Prefill"]):
            text(center+(k-0.5)*step/2, 118, phase, 13, 600, "middle", "muted")
    y = 132
    for fmt, caption, color in [("ftq", "FTQ", "prefill"), ("gguf", "Native GGUF types", "ftq")]:
        groups = [{(r["name"], r["bpw"]): r for r in data[fmt]} for _, data in panels]
        if any(g.keys() != groups[0].keys() for g in groups):
            raise ValueError("Inconsistent format or storage costs between devices")
        rect(16, y, 1048, 32, "badge_bg", radius=4)
        text(24, y+22, caption, 15, 750, color=color)
        y += 34
        for i, key in enumerate(groups[0]):
            if i % 2 == 0:
                rect(16, y, 1048, 27, "panel_bg")
            text(24, y+18, key[0], 13, 650, mono=True)
            text(223, y+18, f"{key[1]:.3f}", 13, 600, "end", "muted", True)
            for n, group in enumerate(groups):
                for k, phase in enumerate(["decode", "prefill"]):
                    value = f"{group[key][phase]:.{2-k}f}"
                    text(242 + step*(n+0.25+k/2), y+18, value, 13, 600, "middle", mono=True)
            y += 27
    y += 22
    if ink:
        text(24, y, "13 GGUF types require fallback at K=1152 and are excluded.", 14, 700)
        y += 24
    text(24, y, "Each format is timed independently. Effective bpw includes quantization metadata.", 13, color="muted")
    text(24, y+23, "GPU-EXACT · 2 passes · Gaussian weights · 256 MiB cold cache · minimum of 20 runs · Prefill accuracy was not measured.", 13)
    text(24, y+46, "RTX 4090 and both M5 Ultra runs use llama.cpp e5832c6df.   * Historical PRO 6000 run uses 227485738 and 10 iterations.", 13, color="muted")
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--update-readme", type=Path, help="Refresh marked quality summaries and the irregular-shape table")
    args = parser.parse_args()

    rdir = args.results_dir
    odir = args.out_dir
    odir.mkdir(parents=True, exist_ok=True)

    ftq_rates = parse_ftq_cli_info(rdir / "ftq_cli_info.txt")
    metal_qwen = parse_bench_file(rdir / "metal_m5ultra_qwen4.txt")

    quality_qwen = parse_bench_file(rdir / "quality32_4090_qwen4.txt")
    quality_ink = parse_bench_file(rdir / "quality32_4090_inkling2.txt")

    for mode, theme in THEMES.items():
        (odir / f"bitrates-coverage-{mode}.svg").write_text(
            build_bitrates_svg(ftq_rates, metal_qwen["gguf"], theme), encoding="utf-8"
        )

        (odir / f"quality-mse-bpw-{mode}.svg").write_text(
            build_quality_svg(quality_qwen, quality_ink, theme), encoding="utf-8"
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
                build_latency_svg(model, panels, theme), encoding="utf-8"
            )

    if args.update_readme:
        update_readme(args.update_readme, quality_qwen, quality_ink)


if __name__ == "__main__":
    main()
