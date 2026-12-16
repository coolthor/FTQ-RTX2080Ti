"""Aggregate paired public decode errors and measured encoding costs."""
import csv
import sys
from pathlib import Path

with Path(sys.argv[1]).open() as f:
    rows = list(csv.DictReader(f))
for row in rows:
    row["model"] = Path(row["sample"]).stem.split("_")[0]
    for k in row.keys() - {"sample", "model"}:
        row[k] = float(row[k])
    assert row["nmulti"] <= row["nbase"] + 2e-10
    assert row["nadaptive"] <= row["nbase"] + 2e-10
    if row["cert"]:
        assert row["nadaptive"] <= row["nmulti"] + 2e-10


def report(label, group):
    def total(k):
        return sum(r[k] for r in group)

    n = len(group)
    print(label, n, f'{total("cert")/n:.1%}', f'{total("passes")/n:.2f}', end=" ")
    for key in ["multi", "adaptive"]:
        gain = 1 - total(key) / total("base")
        norm = 1 - total("n" + key) / total("nbase")
        time = 1 + total(key + "_ms") / total("base_ms")
        wins = sum(r[key] < r["base"] * (1 - 1e-7) for r in group)
        losses = sum(r[key] > r["base"] * (1 + 1e-7) for r in group)
        print(f"{gain:.3%} {norm:.3%} {time:.2f}x {wins}/{losses}", end=" ")
    print()


print("group tiles certified passes | multi: raw norm cost wins/losses | adaptive: same")
report("pooled", rows)
for key in ["model", "row", "q3"]:
    for value in sorted({r[key] for r in rows}):
        report(f"{key}={value}", [r for r in rows if r[key] == value])
for key in ["multi", "adaptive"]:
    guarded = sum(min(r[key], r["base"]) for r in rows)
    print(key, "gain with raw SSE fallback", f'{1-guarded/sum(r["base"] for r in rows):.3%}')
for layout in [0, 1]:
    for key in ["multi", "adaptive"]:
        group = [r for r in rows if r["row"] == layout]
        guarded = sum(min(r[key], r["base"]) for r in group)
        print(layout, key, "guarded", f'{1-guarded/sum(r["base"] for r in group):.3%}')

if len(sys.argv) == 3:
    def identity(row):
        return row["sample"], int(row["q3"]), int(row["row"]), int(row["tile"])

    with Path(sys.argv[2]).open() as f:
        reference = {identity(r): r for r in csv.DictReader(f)}
    paired = []
    for r in rows:
        other = reference[identity(r)]
        item = {k: float(v) for k, v in other.items() if k != "sample"}
        assert item["base"] == r["base"] and item["multi"] == r["multi"]
        assert item["nadaptive"] + 2e-10 >= r["nadaptive"]
        assert item["cert"] <= r["cert"]
        paired.append(item)
    report("same tiles at original budget", paired)
    print("adaptive time ratio including baseline",
          sum(r["adaptive_ms"] + r["base_ms"] for r in rows)
          / sum(r["adaptive_ms"] + r["base_ms"] for r in paired))
