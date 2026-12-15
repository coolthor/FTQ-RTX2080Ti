#!/usr/bin/env python3
"""Generate GPU-EXACT FTQ blobs and source float32 weights for bench_rowtile_moe_vs_gguf."""

import argparse
import hashlib
import json
import os
import pathlib
import time
import numpy as np
import torch
import ftq

UNIQUE_RATES_Q3 = [12, 14, 16, 18, 20, 21, 24, 27, 34, 36, 44, 52, 64]


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _compute_cache_key(args: argparse.Namespace) -> str:
    script_path = pathlib.Path(__file__).resolve()
    ftq_file = getattr(ftq, "__file__", None)
    payload = {
        "version": 1,
        "preset": args.preset,
        "rates_q3": UNIQUE_RATES_Q3,
        "dist": args.dist,
        "seed": args.seed,
        "rot_in": bool(args.rot_in),
        "script_sha256": _sha256_file(script_path),
        "ftq_module_sha256": (
            _sha256_file(pathlib.Path(ftq_file).resolve())
            if ftq_file and pathlib.Path(ftq_file).is_file()
            else ""
        ),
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


def _make_weights(rows: int, cols: int, dist: str, seed: int) -> np.ndarray:
    shape_seed = seed ^ ((rows * 1000003 + cols * 9176) & 0xFFFFFFFF)
    rng = np.random.default_rng(shape_seed)
    w_np = (rng.standard_normal((rows, cols), dtype=np.float32) / np.sqrt(float(cols))).astype(np.float32)
    if dist == "outlier":
        n_out = max(1, cols // 100)
        out_cols = rng.choice(cols, size=n_out, replace=False)
        w_np[:, out_cols] *= 10.0
    return w_np


def _encode_and_save(
    w_dev: torch.Tensor,
    rows: int,
    cols: int,
    q3: int,
    *,
    rot_in: bool,
    rot_out: bool,
    row_tile: bool,
    sign_seed: int,
    out_path: pathlib.Path,
    generated_files: list[pathlib.Path],
) -> None:
    t0 = time.perf_counter()
    ten = ftq.encode_torch(
        w_dev,
        rate_q3=q3,
        rot_in=rot_in,
        rot_out=rot_out,
        row_tile=row_tile,
        lut_kind=ftq.FTQ_LUT_DEFAULT,
        sign_seed=sign_seed,
    )
    raw = ten.to_bytes()
    out_path.write_bytes(raw)
    generated_files.append(out_path)
    print(
        f"  r={q3:2d} ({q3 / 8.0:.3f} bpw) | {len(raw):10d} B | {time.perf_counter() - t0:5.2f} s -> {out_path.name}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare GPU-EXACT FTQ blobs for row-tile & MoE benchmarks")
    ap.add_argument("--preset", required=True, choices=("embed", "ngram", "moe"), help="Target benchmark preset")
    ap.add_argument("--out-dir", default="", help="Output directory (defaults to benchmarks/.cache/<preset>/<digest>)")
    ap.add_argument("--dist", choices=("gaussian", "outlier"), default="gaussian")
    ap.add_argument("--rot-in", action="store_true", help="Enable ROT_IN_128 for embed/ngram (disabled by default)")
    ap.add_argument("--no-rot-in", action="store_false", dest="rot_in", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="Torch device (auto|cuda|mps|cpu)")
    ap.add_argument("--force", action="store_true", help="Regenerate blobs even when manifest.json matches")
    args = ap.parse_args()

    cache_key = _compute_cache_key(args)
    if args.out_dir:
        out_dir = pathlib.Path(args.out_dir)
    else:
        cache_root = pathlib.Path(__file__).resolve().parent / ".cache"
        out_dir = cache_root / args.preset / cache_key[:16]

    if not args.force and _verify_manifest(out_dir, cache_key):
        print(f"[cache hit] {args.preset} key={cache_key[:16]} -> {out_dir}")
        return

    dev = _pick_device(args.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    r_flag = 1 if args.rot_in else 0
    meta_path = out_dir / "meta.txt"
    meta_path.write_text(
        f"preset={args.preset}\ndist={args.dist}\nrot_in={r_flag}\ndevice={dev}\n",
        encoding="utf-8",
    )

    generated_files: list[pathlib.Path] = [meta_path]
    t_all = time.perf_counter()

    if args.preset in ("embed", "ngram"):
        rows, cols = (1024, 2048) if args.preset == "embed" else (1024, 512)
        w_np = _make_weights(rows, cols, args.dist, args.seed)
        w_path = out_dir / f"w_{rows}x{cols}.f32"
        w_np.tofile(w_path)
        generated_files.append(w_path)
        w_dev = torch.from_numpy(w_np).to(dev)
        print(f"=== {args.preset} ({rows}, {cols}) on {dev} ===", flush=True)
        for q3 in UNIQUE_RATES_Q3:
            _encode_and_save(
                w_dev, rows, cols, q3,
                rot_in=args.rot_in, rot_out=False, row_tile=False,
                sign_seed=0x243F6A8885A308D3,
                out_path=out_dir / f"ftq_16_r{q3}_{rows}x{cols}.ftq",
                generated_files=generated_files,
            )
            _encode_and_save(
                w_dev, rows, cols, q3,
                rot_in=args.rot_in, rot_out=False, row_tile=True,
                sign_seed=0x243F6A8885A308D3,
                out_path=out_dir / f"ftq_rt_r{q3}_{rows}x{cols}.ftq",
                generated_files=generated_files,
            )
    else:
        for rows, cols, variants in (
            (1024, 2048, (("unrot", False, False, 0x1111), ("rotin", True, False, 0xDEAD1111))),
            (2048, 1024, (("unrot", False, False, 0x2222), ("rotout", False, True, 0xDEAD2222))),
        ):
            w_np = _make_weights(rows, cols, args.dist, args.seed)
            w_path = out_dir / f"w_{rows}x{cols}.f32"
            w_np.tofile(w_path)
            generated_files.append(w_path)
            w_dev = torch.from_numpy(w_np).to(dev)
            print(f"=== moe ({rows}, {cols}) on {dev} ===", flush=True)
            for q3 in UNIQUE_RATES_Q3:
                for tag, ri, ro, sseed in variants:
                    _encode_and_save(
                        w_dev, rows, cols, q3,
                        rot_in=ri, rot_out=ro, row_tile=False,
                        sign_seed=sseed,
                        out_path=out_dir / f"ftq_{tag}_r{q3}_{rows}x{cols}.ftq",
                        generated_files=generated_files,
                    )

    manifest = {
        "cache_key": cache_key,
        "preset": args.preset,
        "dist": args.dist,
        "seed": args.seed,
        "rot_in": r_flag,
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

    print(f"Done ({args.preset}) in {time.perf_counter() - t_all:.1f} s -> {out_dir}")


if __name__ == "__main__":
    main()
