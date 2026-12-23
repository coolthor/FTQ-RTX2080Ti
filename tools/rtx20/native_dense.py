#!/usr/bin/env python3
"""Rewrite the dense layers of an FTQ GGUF as llama.cpp's own 8-bit type (Q8_0). The expert layers stay in FTQ.

  python3 native_dense.py --llama-cpp /path/to/llama.cpp --ftq /path/to/FTQ in.gguf out.gguf

Every generated token passes through all dense layers, and on a Turing card llama.cpp's Q8_0 kernels run them faster than FTQ's.
The values are taken from the FTQ file itself, so no other download is needed. token_embd becomes Q8_0 too, but it is looked up on
the CPU and uses no VRAM. The 10.7 GB Qwen4-35B-A3B file grows to 11.9 GB.

Needs numpy and pyyaml, a llama.cpp build with libggml-base.so in build/bin, and FTQ_LIB_PATH pointing at libftq.so."""
import argparse
import ctypes
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--llama-cpp", required=True, help="source tree with a build in build/bin")
ap.add_argument("--ftq", required=True, help="source tree of this repo")
ap.add_argument("--threads", type=int, default=os.cpu_count())
a = ap.parse_args()
if os.path.exists(a.dst):
    sys.exit(f"{a.dst} already exists")

sys.path[:0] = [a.llama_cpp + "/gguf-py", a.ftq + "/bindings/python"]
import ftq  # noqa: E402
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as T, GGUFReader, GGUFWriter  # noqa: E402

lib = ctypes.CDLL(a.llama_cpp + "/build/bin/libggml-base.so")
lib.ggml_row_size.restype = ctypes.c_size_t
lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
Q8 = int(T.Q8_0)


def rewrite(x):
    return x.tensor_type == T.FTQ and "exps" not in x.name


r = GGUFReader(a.src)
w = GGUFWriter(a.dst, arch=r.fields["general.architecture"].contents())
for f in r.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)

for x in r.tensors:
    dims = [int(d) for d in x.shape]
    if not rewrite(x):
        w.add_tensor_info(x.name, list(reversed(dims)) if x.tensor_type == T.FTQ else x.data.shape, x.data.dtype, x.data.nbytes, x.tensor_type)
        continue
    if dims[0] % gguf.GGML_QUANT_SIZES[T.Q8_0][0]:
        sys.exit(f"{x.name}: row length {dims[0]} does not fit Q8_0")
    row = lib.ggml_row_size(Q8, dims[0])
    w.add_tensor_info(x.name, (dims[1], row), np.dtype(np.uint8), row * dims[1], T.Q8_0)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()

lib.ggml_quantize_init(Q8)
pool, workers, t0, done = ftq.ThreadPool(a.threads), ThreadPoolExecutor(a.threads), time.time(), 0
for x in r.tensors:
    if not rewrite(x):
        w.write_tensor_data(x.data)
        continue
    n0, n1 = int(x.shape[0]), int(x.shape[1])
    values = ftq.Tensor.from_buffer(np.ascontiguousarray(x.data).reshape(-1).view(np.uint8)).decode(pool=pool)
    values = np.ascontiguousarray(values, dtype=np.float32)
    if values.shape != (n1, n0) or not np.isfinite(values).all():
        sys.exit(f"{x.name}: unexpected values")
    row = lib.ggml_row_size(Q8, n0)
    out = np.empty((n1, row), np.uint8)
    step = max(1, -(-n1 // 64))
    size = sum(workers.map(lambda i: lib.ggml_quantize_chunk(Q8, values.ctypes.data, out.ctypes.data, i * n0, min(step, n1 - i), n0, None),
                           range(0, n1, step)))
    if size != row * n1:
        sys.exit(f"{x.name}: wrote {size} bytes, expected {row * n1}")
    w.write_tensor_data(out)
    done += 1
w.close()
print(f"{a.dst}: {done} tensors rewritten as Q8_0, {time.time() - t0:.0f} s")
