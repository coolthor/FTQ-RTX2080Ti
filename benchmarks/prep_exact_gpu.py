#!/usr/bin/env python3
"""Generate model-specific GPU-EXACT FTQ blobs and source float32 weights for bench_vs_gguf."""

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
import numpy as np
import torch
import ftq

MODEL_RATES_Q3 = {
    "qwen4": [12, 14, 16, 18, 20, 21, 24, 27, 34, 36, 44, 52, 64],
    "inkling2-mini": [12, 14, 16, 18, 20, 21, 24, 27, 34, 36, 44, 52, 64],
}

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


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_cache_key(args: argparse.Namespace, shapes: list[tuple[int, int]]) -> str:
    script_path = pathlib.Path(__file__).resolve()
    ftq_file = getattr(ftq, "__file__", None)
    payload = {
        "version": 2,
        "refine_iters": args.refine_iters,
        "model": args.model,
        "shapes": shapes,
        "rates_q3": MODEL_RATES_Q3[args.model],
        "dist": args.dist,
        "seed": args.seed,
        "hadamard": bool(args.hadamard),
        "script_sha256": _sha256_file(script_path),
        "ftq_module_sha256": _sha256_file(pathlib.Path(ftq_file).resolve()) if ftq_file and pathlib.Path(ftq_file).is_file() else "",
        "torch_version": getattr(torch, "__version__", ""),
        "numpy_version": getattr(np, "__version__", ""),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verify_manifest(out_dir: pathlib.Path, cache_key: str) -> bool:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if manifest.get("cache_key") != cache_key:
        return False
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        return False
    for entry in files:
        rel = entry.get("path")
        if not isinstance(rel, str) or pathlib.Path(rel).is_absolute():
            return False
        fpath = out_dir / rel
        if not fpath.is_file():
            return False
        if fpath.stat().st_size != entry.get("size"):
            return False
        if _sha256_file(fpath) != entry.get("sha256"):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare GPU-EXACT FTQ blobs for model core benchmarks")
    ap.add_argument("--model", required=True, choices=tuple(MODEL_SHAPES.keys()), help="Target model preset")
    ap.add_argument("--out-dir", default="", help="Output directory (defaults to benchmarks/.cache/<model>/<digest>)")
    ap.add_argument("--dist", choices=("gaussian", "outlier"), default="gaussian")
    ap.add_argument("--hadamard", "--rot", action="store_true", help="Enable dual FWHT-128 Hadamard rotation (disabled by default)")
    ap.add_argument("--no-hadamard", "--no-rot", action="store_false", dest="hadamard", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refine-iters", type=int, default=ftq.FTQ_DEFAULT_REFINE_ITERS,
                    help="Scale and fine-step passes (default: %(default)s)")
    ap.add_argument("--force", action="store_true", help="Regenerate blobs even when manifest.json matches")
    args = ap.parse_args()

    if not 1 <= args.refine_iters <= 0xFFFFFFFF:
        ap.error("--refine-iters must be a positive uint32")
    shapes = MODEL_SHAPES[args.model]
    cache_key = _compute_cache_key(args, shapes)
    if args.out_dir:
        out_dir = pathlib.Path(args.out_dir)
    else:
        cache_root = pathlib.Path(__file__).resolve().parent / ".cache"
        out_dir = cache_root / args.model / cache_key[:16]

    if not args.force and _verify_manifest(out_dir, cache_key):
        print(f"[cache hit] {args.model} key={cache_key[:16]} -> {out_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    h_flag = 1 if args.hadamard else 0
    meta_path = out_dir / "meta.txt"
    meta_path.write_text(
        f"model={args.model}\ndist={args.dist}\nhadamard={h_flag}\nrot={h_flag}\n",
        encoding="utf-8",
    )

    generated_files: list[pathlib.Path] = [meta_path]
    t_all = time.perf_counter()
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
        generated_files.append(w_path)
        w_dev = torch.from_numpy(w_np).to("cuda")

        print(f"=== {args.model} shape ({rows}, {cols}) ===", flush=True)
        for q3 in MODEL_RATES_Q3[args.model]:
            out_path = out_dir / f"ftq_r{q3}_{rows}x{cols}.ftq"
            t0 = time.perf_counter()
            ten = ftq.encode_torch(
                w_dev,
                rate_q3=q3,
                refine_iters=args.refine_iters,
                hadamard=args.hadamard,
                lut_kind=ftq.FTQ_LUT_DEFAULT,
            )
            raw = ten.to_bytes()
            out_path.write_bytes(raw)
            generated_files.append(out_path)
            print(
                f"  r={q3:2d} ({q3 / 8.0:.3f} bpw) | {len(raw):10d} B | {time.perf_counter() - t0:5.2f} s -> {out_path.name}",
                flush=True,
            )

    manifest = {
        "cache_key": cache_key,
        "refine_iters": args.refine_iters,
        "model": args.model,
        "dist": args.dist,
        "seed": args.seed,
        "hadamard": h_flag,
        "files": [
            {
                "path": p.name,
                "size": p.stat().st_size,
                "sha256": _sha256_file(p),
            }
            for p in generated_files
        ],
    }
    tmp_manifest = out_dir / "manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, out_dir / "manifest.json")

    print(f"Done ({len(shapes)} shapes x {len(MODEL_RATES_Q3[args.model])} rates) in {time.perf_counter() - t_all:.1f} s")


if __name__ == "__main__":
    main()
