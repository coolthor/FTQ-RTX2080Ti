#!/usr/bin/env python3
"""Measure weight quantization error on real Qwen4-35B-A3B BF16 weights.

Compares 4 FTQ FWHT-128 rotation modes across 13 bitrates (32 refinement passes)
against all 17 native GGUF quantization types on a stratified 22-tensor sample
covering the exact 33.6B Qwen4-35B-A3B core schedule (dense + routed MoE).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

import ftq
import ftq.torch_encode as te


RATES_Q3: List[int] = [12, 14, 16, 18, 20, 21, 24, 27, 34, 36, 44, 52, 64]

ROT_MODES: List[Tuple[str, bool, bool]] = [
    ("ftq_none", False, False),
    ("ftq_rot_out", False, True),
    ("ftq_rot_in", True, False),
    ("ftq_rot_both", True, True),
]

GGUF_TYPES: List[Tuple[str, int]] = [
    ("IQ1_S", 19),
    ("IQ1_M", 29),
    ("IQ2_XXS", 16),
    ("IQ2_XS", 17),
    ("IQ2_S", 22),
    ("Q2_K", 10),
    ("IQ3_XXS", 18),
    ("IQ3_S", 21),
    ("Q3_K", 11),
    ("IQ4_XS", 23),
    ("Q4_0", 2),
    ("IQ4_NL", 20),
    ("Q4_K", 12),
    ("Q5_0", 6),
    ("Q5_K", 13),
    ("Q6_K", 14),
    ("Q8_0", 8),
]

EXPECTED_FULL_ELEMS = 33_617_346_560
EXPECTED_DENSE_ELEMS = 1_405_091_840


@dataclass(frozen=True)
class TensorSpec:
    key: str
    tensor_name: str
    expert_idx: Optional[int]
    expected_shape: Tuple[int, int]
    mult: float
    is_dense: bool


def build_tensor_specs() -> List[TensorSpec]:
    specs: List[TensorSpec] = [
        TensorSpec("dn20_qkv", "model.language_model.layers.20.linear_attn.in_proj_qkv.weight", None, (8192, 2048), 30.0, True),
        TensorSpec("at19_q", "model.language_model.layers.19.self_attn.q_proj.weight", None, (8192, 2048), 10.0, True),
        TensorSpec("dn20_z", "model.language_model.layers.20.linear_attn.in_proj_z.weight", None, (4096, 2048), 30.0, True),
        TensorSpec("dn20_out", "model.language_model.layers.20.linear_attn.out_proj.weight", None, (2048, 4096), 40.0, True),
        TensorSpec("at19_k", "model.language_model.layers.19.self_attn.k_proj.weight", None, (512, 2048), 10.0, True),
        TensorSpec("at19_v", "model.language_model.layers.19.self_attn.v_proj.weight", None, (512, 2048), 10.0, True),
        TensorSpec("sh20_gate", "model.language_model.layers.20.mlp.shared_expert.gate_proj.weight", None, (512, 2048), 40.0, True),
        TensorSpec("sh20_up", "model.language_model.layers.20.mlp.shared_expert.up_proj.weight", None, (512, 2048), 40.0, True),
        TensorSpec("sh20_down", "model.language_model.layers.20.mlp.shared_expert.down_proj.weight", None, (2048, 512), 40.0, True),
    ]
    exp_mult = (40.0 * 256.0) / 6.0
    for layer in (0, 20, 39):
        for exp in (0, 128):
            specs.append(TensorSpec(
                f"exp{layer}_gu_e{exp}",
                f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj",
                exp,
                (1024, 2048),
                exp_mult,
                False,
            ))
            specs.append(TensorSpec(
                f"exp{layer}_dn_e{exp}",
                f"model.language_model.layers.{layer}.mlp.experts.down_proj",
                exp,
                (2048, 512),
                exp_mult,
                False,
            ))
    full_elems = round(sum(s.mult * s.expected_shape[0] * s.expected_shape[1] for s in specs))
    dense_elems = round(sum(s.mult * s.expected_shape[0] * s.expected_shape[1] for s in specs if s.is_dense))
    if full_elems != EXPECTED_FULL_ELEMS:
        raise ValueError(f"Full schedule element mismatch: {full_elems} != {EXPECTED_FULL_ELEMS}")
    if dense_elems != EXPECTED_DENSE_ELEMS:
        raise ValueError(f"Dense schedule element mismatch: {dense_elems} != {EXPECTED_DENSE_ELEMS}")
    return specs


def ftq_format_name(rate_q3: int) -> str:
    lut_tag = "I8" if rate_q3 < 44 else "F16"
    return f"FTQ_{rate_q3 / 8.0:.3f}_{lut_tag}"


TO_FLOAT_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)
FROM_FLOAT_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64)


class GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", TO_FLOAT_FN),
        ("from_float_ref", FROM_FLOAT_FN),
    ]


def load_ggml(lib_dir: pathlib.Path) -> ctypes.CDLL:
    base_path = lib_dir / "libggml-base.so"
    cpu_path = lib_dir / "libggml-cpu.so"
    if not base_path.is_file() or not cpu_path.is_file():
        raise FileNotFoundError(f"Missing libggml-base.so or libggml-cpu.so in {lib_dir}")
    ggml = ctypes.CDLL(str(base_path), mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL(str(cpu_path), mode=ctypes.RTLD_GLOBAL)
    ggml.ggml_get_type_traits.argtypes = [ctypes.c_int]
    ggml.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)
    ggml.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    ggml.ggml_row_size.restype = ctypes.c_size_t
    ggml.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
    ggml.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
    ggml.ggml_quantize_init.argtypes = [ctypes.c_int]
    ggml.ggml_quantize_init.restype = None
    ggml.ggml_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    ggml.ggml_quantize_chunk.restype = ctypes.c_size_t
    # ggml_quantize_init is not thread-safe; initialize all types once on the main thread.
    for _, tid in GGUF_TYPES:
        ggml.ggml_quantize_init(tid)
    return ggml


def load_checkpoint(ckpt_path: pathlib.Path) -> Dict[Tuple[str, str, str], dict]:
    records: Dict[Tuple[str, str, str], dict] = {}
    if not ckpt_path.is_file():
        return records
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            k = (rec["tensor_key"], rec["series"], rec["format"])
            records[k] = rec
    return records


def append_checkpoint(ckpt_file, rec: dict) -> None:
    ckpt_file.write(json.dumps(rec, sort_keys=True) + "\n")
    ckpt_file.flush()


def compute_sig_err(ref_np: np.ndarray, approx_np: np.ndarray) -> Tuple[float, float]:
    ref64 = ref_np.astype(np.float64)
    diff64 = ref64 - approx_np.astype(np.float64)
    sig = float(np.sum(ref64 * ref64))
    err = float(np.sum(diff64 * diff64))
    if not (math.isfinite(sig) and math.isfinite(err) and sig > 0.0 and err >= 0.0):
        raise ValueError(f"Non-finite or invalid sig/err: sig={sig}, err={err}")
    return sig, err


def format_report(
    specs: List[TensorSpec],
    records: Dict[Tuple[str, str, str], dict],
    refine_iters: int,
) -> str:
    lines: List[str] = [
        "Benchmark: Qwen4-35B-A3B real BF16 weights | Source: safetensors (L19/L20 dense + L0/L20/L39 MoE experts) "
        f"| Tensors: {len(specs)} | Actual weights: {sum(s.expected_shape[0] * s.expected_shape[1] for s in specs):,} "
        f"| Refine passes: {refine_iters}",
        f"Schedule weights: full={EXPECTED_FULL_ELEMS:,} elements (95.8% MoE experts), dense={EXPECTED_DENSE_ELEMS:,} elements (Attention + DeltaNet + Shared).",
    ]
    series_order: List[Tuple[str, List[str]]] = [
        (mode_name, [ftq_format_name(q3) for q3 in RATES_Q3]) for mode_name, _, _ in ROT_MODES
    ]
    series_order.append(("gguf", [name for name, _ in GGUF_TYPES]))

    for scope in ("full", "dense"):
        scope_specs = specs if scope == "full" else [s for s in specs if s.is_dense]
        lines.append("")
        lines.append(f"[scope: {scope}]")
        lines.append("| Series | Format | BPW | SQNR | NMSE |")
        for series_name, formats in series_order:
            for fmt_name in formats:
                tot_elems = 0.0
                tot_bytes = 0.0
                tot_sig = 0.0
                tot_err = 0.0
                for sp in scope_specs:
                    rec = records[(sp.key, series_name, fmt_name)]
                    tot_elems += sp.mult * float(rec["numel"])
                    tot_bytes += sp.mult * float(rec["blob_bytes"])
                    tot_sig += sp.mult * float(rec["sig"])
                    tot_err += sp.mult * float(rec["err"])
                bpw = 8.0 * tot_bytes / tot_elems
                nmse = tot_err / tot_sig
                sqnr = 10.0 * math.log10(tot_sig / max(tot_err, 1e-300))
                lines.append(f"| {series_name} | {fmt_name} | {bpw:.3f} | {sqnr:.2f} | {nmse:.6e} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark FTQ (4 FWHT-128 modes) vs 17 GGUF types on real Qwen4-35B-A3B weights")
    ap.add_argument("--model-dir", type=pathlib.Path, default=pathlib.Path("/home/feiteng/GEEK/models/Qwen/Qwen4-35B-A3B"))
    ap.add_argument("--ggml-lib-dir", type=pathlib.Path, default=pathlib.Path("/home/feiteng/GEEK/github/llama.cpp/build-ftq-linux-x64-cuda-dev/bin"))
    ap.add_argument("--refine-iters", type=int, default=32)
    ap.add_argument("--tile-batch-size", type=int, default=65536)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fast-viterbi", action="store_true", help="Require FTQStar SMEM CUDA Viterbi kernel (fail-fast if unavailable)")
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True, help="JSONL checkpoint file for resume")
    ap.add_argument("--merge-checkpoints", type=pathlib.Path, nargs="*", default=[], help="Additional JSONL checkpoints to merge when writing --out")
    ap.add_argument("--tensors", default="", help="Optional comma-separated subset of tensor keys to run on this worker")
    ap.add_argument("--merge-only", action="store_true", help="Only merge checkpoints and write --out without running GPU work")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Output snapshot path (optional for shard workers)")
    args = ap.parse_args()

    specs = build_tensor_specs()
    records = load_checkpoint(args.checkpoint)
    for extra_ckpt in args.merge_checkpoints:
        records.update(load_checkpoint(extra_ckpt))

    if args.merge_only:
        if args.out is None:
            raise ValueError("--out is required with --merge-only")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = format_report(specs, records, args.refine_iters)
        args.out.write_text(report, encoding="utf-8")
        print(f"Merged {len(records)} records -> {args.out}", flush=True)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for this benchmark")

    # Install fast SMEM Viterbi hook when available or explicitly requested.
    try:
        from ftqstar.quant.ftq_viterbi_cuda import install_fast_viterbi
        ok = install_fast_viterbi(te)
    except Exception as exc:
        if args.fast_viterbi:
            raise RuntimeError(f"--fast-viterbi requested but failed to install: {exc}") from exc
        ok = False
    if args.fast_viterbi and not ok:
        raise RuntimeError("--fast-viterbi requested but install_fast_viterbi returned False")
    print(f"fast_viterbi installed: {ok} | device: {torch.cuda.get_device_name(0)}", flush=True)

    run_specs = specs
    if args.tensors:
        wanted = {k.strip() for k in args.tensors.split(",") if k.strip()}
        known = {s.key for s in specs}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Unknown --tensors keys: {sorted(unknown)}")
        run_specs = [s for s in specs if s.key in wanted]

    idx_path = args.model_dir / "model.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    ggml = load_ggml(args.ggml_lib_dir)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(records)} existing checkpoint records from {args.checkpoint}; running {len(run_specs)} tensors", flush=True)

    t_all = time.perf_counter()
    pool = ftq.ThreadPool(args.threads)
    try:
        with args.checkpoint.open("a", encoding="utf-8") as ckpt_f:
            for idx_sp, sp in enumerate(run_specs, start=1):
                need_gguf = any((sp.key, "gguf", gname) not in records for gname, _ in GGUF_TYPES)
                need_ftq = any(
                    (sp.key, mode_name, ftq_format_name(q3)) not in records
                    for mode_name, _, _ in ROT_MODES
                    for q3 in RATES_Q3
                )
                if not need_gguf and not need_ftq:
                    print(f"[{idx_sp:2d}/{len(run_specs)}] {sp.key} (cached)", flush=True)
                    continue

                shard = weight_map[sp.tensor_name]
                with safe_open(args.model_dir / shard, framework="pt") as sf:
                    t_raw = sf.get_tensor(sp.tensor_name)
                    if sp.expert_idx is not None:
                        t_raw = t_raw[sp.expert_idx]
                    w_cpu = t_raw.to(torch.float32).contiguous()
                if tuple(w_cpu.shape) != sp.expected_shape:
                    raise ValueError(f"{sp.key}: shape {tuple(w_cpu.shape)} != expected {sp.expected_shape}")
                if not bool(torch.isfinite(w_cpu).all()):
                    raise ValueError(f"{sp.key}: non-finite weights detected")

                w_np = np.ascontiguousarray(w_cpu.numpy())
                rows, cols = w_np.shape
                numel = int(rows * cols)
                sig_ref = float(np.sum(w_np.astype(np.float64) ** 2))
                print(
                    f"[{idx_sp:2d}/{len(run_specs)}] {sp.key} shape=({rows},{cols}) "
                    f"dense={int(sp.is_dense)} mult={sp.mult:.2f}",
                    flush=True,
                )

                # GGUF types (CPU)
                if need_gguf:
                    ima = np.ones((cols,), dtype=np.float32)
                    t0 = time.perf_counter()
                    for gname, tid in GGUF_TYPES:
                        if (sp.key, "gguf", gname) in records:
                            continue
                        tr = ggml.ggml_get_type_traits(tid).contents
                        if (cols % int(tr.blck_size)) != 0:
                            raise ValueError(f"Shape ({rows},{cols}) incompatible with {gname}")
                        rbytes = int(ggml.ggml_row_size(tid, cols))
                        qbuf = np.empty((rows, rbytes), dtype=np.uint8)
                        dec = np.empty((rows, cols), dtype=np.float32)
                        ima_ptr = (
                            ima.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                            if ggml.ggml_quantize_requires_imatrix(tid)
                            else None
                        )
                        ggml.ggml_quantize_chunk(
                            tid,
                            w_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            qbuf.ctypes.data,
                            0,
                            rows,
                            cols,
                            ima_ptr,
                        )
                        tr.to_float(
                            qbuf.ctypes.data,
                            dec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            rows * cols,
                        )
                        sig, err = compute_sig_err(w_np, dec)
                        rec = {
                            "tensor_key": sp.key,
                            "series": "gguf",
                            "format": gname,
                            "numel": numel,
                            "blob_bytes": rows * rbytes,
                            "sig": sig,
                            "err": err,
                        }
                        records[(sp.key, "gguf", gname)] = rec
                        append_checkpoint(ckpt_f, rec)
                    print(f"  gguf (17 types) done in {time.perf_counter() - t0:.2f}s", flush=True)

                # FTQ 4 rotation modes x 13 rates (GPU)
                if need_ftq:
                    w_dev = w_cpu.to("cuda")
                    for mode_name, rot_in, rot_out in ROT_MODES:
                        t_mode = time.perf_counter()
                        mode_sqnrs: List[str] = []
                        for q3 in RATES_Q3:
                            fmt_name = ftq_format_name(q3)
                            if (sp.key, mode_name, fmt_name) in records:
                                continue
                            ten = ftq.encode_torch(
                                w_dev,
                                rate_q3=q3,
                                refine_iters=args.refine_iters,
                                rot_in=rot_in,
                                rot_out=rot_out,
                                lut_kind=ftq.FTQ_LUT_DEFAULT,
                                tile_batch_size=args.tile_batch_size,
                            )
                            raw_bytes = ten.to_bytes()
                            dec = ten.decode(pool=pool)
                            sig, err = compute_sig_err(w_np, dec)
                            rec = {
                                "tensor_key": sp.key,
                                "series": mode_name,
                                "format": fmt_name,
                                "numel": numel,
                                "blob_bytes": len(raw_bytes),
                                "sig": sig,
                                "err": err,
                            }
                            records[(sp.key, mode_name, fmt_name)] = rec
                            append_checkpoint(ckpt_f, rec)
                            if q3 in (12, 36, 64):
                                sqnr = 10.0 * math.log10(sig_ref / max(err, 1e-300))
                                mode_sqnrs.append(f"r{q3}={sqnr:.2f}")
                        print(
                            f"  {mode_name:12s} done in {time.perf_counter() - t_mode:6.2f}s"
                            + (f" ({', '.join(mode_sqnrs)})" if mode_sqnrs else ""),
                            flush=True,
                        )
                    del w_dev
                    torch.cuda.empty_cache()

        if args.out is not None:
            report = format_report(specs, records, args.refine_iters)
            args.out.write_text(report, encoding="utf-8")
            print(f"Wrote report to {args.out} in {time.perf_counter() - t_all:.1f}s", flush=True)
        else:
            print(f"Shard complete ({len(run_specs)} tensors) in {time.perf_counter() - t_all:.1f}s", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
