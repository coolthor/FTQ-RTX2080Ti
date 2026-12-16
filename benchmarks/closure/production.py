"""Pair the public EXACT and budgeted CPU encoders on the prototype samples."""
import argparse
import concurrent.futures
import csv
import itertools
import time

import numpy as np

import ftq
from run import collect, out


def measure(job):
    path, rate, row, budget = job
    w = np.fromfile(path, dtype=np.float32).reshape(16, 128)

    def encode(limit):
        start = time.perf_counter()
        t = ftq.encode(w, rate_q3=rate, row_tile=row, scale_kind=ftq.FTQ_SCALE_FP32,
                       closure_budget=limit)
        elapsed = time.perf_counter() - start
        e = (t.decode().astype(np.float64) - w) ** 2
        tiles = e.sum(axis=1) if row else e.reshape(16, 8, 16).sum(axis=(0, 2))
        return t, elapsed, tiles

    candidate, seconds, errors = encode(budget)
    base, base_seconds, reference = encode(0)
    if not np.array_equal(base.scales, candidate.scales) or base.fmt.fine_delta != candidate.fmt.fine_delta:
        raise AssertionError(f"refinement changed for {job}")
    if not np.all(errors <= reference + 1e-15):
        raise AssertionError(f"decoded tile regressed for {job}")
    return (path, rate, int(row), reference.sum(), errors.sum(),
            np.count_nonzero(errors < reference * (1 - 1e-7)), seconds, base_seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=range(2, 33), default=6)
    args = parser.parse_args()
    jobs = itertools.product(collect(), [8, 12, 16, 17, 20, 24, 32, 48, 64], [True, False], [args.budget])
    totals = np.zeros(5)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool, (out / f"cpu-{args.budget}.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "q3", "row", "base_sse", "adaptive_sse", "wins", "adaptive_s", "base_s"])
        for record in pool.map(measure, jobs):
            writer.writerow(record)
            totals += record[3:]
    base, errors, wins, seconds, base_seconds = totals
    print(f"Decoded MSE reduction {1-errors/base:.3%}, improved tiles {int(wins)}, encode time {seconds/base_seconds:.2f}x")
