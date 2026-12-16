"""Run from the repository root after building build/closure/bench."""
import concurrent.futures
import itertools
import json
import random
import struct
import subprocess
import sys
from pathlib import Path

out = Path("build/closure")
def collect():
    rng = random.Random(42)
    samples = []
    for model, revision, prefix in [
        ("Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "model"),
        ("Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "model.language_model"),
    ]:
        root = Path.home() / ".cache/huggingface/hub" / f"models--Qwen--{model}/snapshots" / revision
        tensors = {}
        for shard in root.glob("*.safetensors"):
            with shard.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                for name, meta in json.loads(f.read(n)).items():
                    tensors[name] = shard, n + 8, meta
        for layer, proj in itertools.product([3, 15, 31], ["self_attn.q_proj", "mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]):
            shard, offset, meta = tensors[f"{prefix}.layers.{layer}.{proj}.weight"]
            assert meta["dtype"] == "BF16"
            rows, cols = meta["shape"]
            r, c = rng.randrange(rows // 16) * 16, rng.randrange(cols // 128) * 128
            path = out / f"{model}_{layer}_{proj}_{r}_{c}.bin"
            with shard.open("rb") as f, path.open("wb") as w:
                for i in range(16):
                    f.seek(offset + meta["data_offsets"][0] + 2 * ((r + i) * cols + c))
                    w.write(struct.pack("<128I", *(v << 16 for v in struct.unpack("<128H", f.read(256)))))
            samples.append(path)
    return samples


def measure(args):
    exe, path, rate, layout = args
    return subprocess.check_output([exe, path, str(rate), str(layout)], text=True)


if __name__ == "__main__":
    samples = collect()
    deep = "--deep" in sys.argv
    if deep:
        samples = [samples[i] for i in (0, 5, 12, 17)]
    exe = out / ("bench32" if deep else "bench")
    rates = [8, 16, 32, 64] if deep else [8, 12, 16, 17, 20, 24, 32, 48, 64]
    target = out / ("deep.csv" if deep else "results.csv")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool, target.open("w") as f:
        f.write("sample,q3,row,tile,base,multi,adaptive,nbase,nmulti,nadaptive,passes,cert,base_ms,multi_ms,adaptive_ms\n")
        for result in pool.map(measure, itertools.product([exe], samples, rates, [1, 0])):
            f.write(result)
            f.flush()
