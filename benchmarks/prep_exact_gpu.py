#!/usr/bin/env python3
"""Generate model-specific GPU-EXACT FTQ blobs and source float32 weights for bench_vs_gguf."""

import argparse
import pathlib
import time
import numpy as np
import torch
import ftq

UNIQUE_RATES_Q3 = [12, 14, 16, 18, 20, 21, 24, 27, 34, 36, 44, 52, 64]

MODEL_SHAPES: dict[str, list[tuple[int, int]]] = {
    "qwen4": [
        (8192, 2048),
        (4096, 2048),
        (2048, 4096),
        (512, 2048),
        (2048, 512),
        (1024, 2048),
    ],
    "inkling2-mini": [
        (3072, 2304),
        (1024, 2304),
        (2304, 3072),
        (2304, 2304),
        (2304, 1152),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare GPU-EXACT FTQ blobs for model core benchmarks")
    ap.add_argument("--model", required=True, choices=tuple(MODEL_SHAPES.keys()), help="Target model preset")
    ap.add_argument("--out-dir", required=True, help="Output directory for meta.txt, w_<r>x<c>.f32, and ftq_r<q3>_<r>x<c>.ftq")
    ap.add_argument("--dist", choices=("gaussian", "outlier"), default="gaussian")
    ap.add_argument("--hadamard", "--rot", action="store_true", help="Enable dual FWHT-128 Hadamard rotation (disabled by default)")
    ap.add_argument("--no-hadamard", "--no-rot", action="store_false", dest="hadamard", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_flag = 1 if args.hadamard else 0
    (out_dir / "meta.txt").write_text(
        f"model={args.model}\ndist={args.dist}\nhadamard={h_flag}\nrot={h_flag}\n",
        encoding="utf-8",
    )

    t_all = time.perf_counter()
    shapes = MODEL_SHAPES[args.model]
    for rows, cols in shapes:
        shape_seed = args.seed ^ ((rows * 1000003 + cols * 9176) & 0xFFFFFFFF)
        rng = np.random.default_rng(shape_seed)
        w_np = (rng.standard_normal((rows, cols), dtype=np.float32) / np.sqrt(float(cols))).astype(np.float32)
        if args.dist == "outlier":
            n_out = max(1, cols // 100)
            out_cols = rng.choice(cols, size=n_out, replace=False)
            w_np[:, out_cols] *= 10.0

        w_path = out_dir / f"w_{rows}x{cols}.f32"
        w_np.tofile(w_path)
        w_dev = torch.from_numpy(w_np).to("cuda")

        print(f"=== {args.model} shape ({rows}, {cols}) ===", flush=True)
        for q3 in UNIQUE_RATES_Q3:
            out_path = out_dir / f"ftq_r{q3}_{rows}x{cols}.ftq"
            t0 = time.perf_counter()
            ten = ftq.encode_torch(
                w_dev,
                rate_q3=q3,
                hadamard=args.hadamard,
                lut_kind=ftq.FTQ_LUT_DEFAULT,
            )
            raw = ten.to_bytes()
            out_path.write_bytes(raw)
            print(
                f"  r={q3:2d} ({q3 / 8.0:.3f} bpw) | {len(raw):10d} B | {time.perf_counter() - t0:5.2f} s -> {out_path.name}",
                flush=True,
            )

    print(f"Done ({len(shapes)} shapes x {len(UNIQUE_RATES_Q3)} rates) in {time.perf_counter() - t_all:.1f} s")


if __name__ == "__main__":
    main()
