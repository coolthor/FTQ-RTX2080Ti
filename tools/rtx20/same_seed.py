#!/usr/bin/env python3
"""Check whether two servers write the same text for the same seeds. Run it after any change to graph reuse, sampling or speculative decoding.

  python3 same_seed.py save a.json --url http://127.0.0.1:8080   # server A
  python3 same_seed.py save b.json --url http://127.0.0.1:8080   # stop A, start B with the same model and flags
  python3 same_seed.py diff a.json b.json

Set GGML_CUDA_DISABLE_GRAPHS=1 for both servers. Captured CUDA graphs and direct execution round differently, which is enough
to change sampled text and mask the difference you are looking for."""
import argparse
import json
import sys
import urllib.request

PROMPTS = [
    "Write a short story about a lighthouse keeper who collects clocks.",
    "Write a Python function that merges overlapping intervals, with two tests.",
    "List 12 uncommon uses for a paperclip, one line each.",
    "用繁體中文寫一段 200 字的故事，主角是一隻會修腳踏車的貓。",
    "用條列說明為什麼夏天的午後容易下雷陣雨。",
    "Return a JSON array with five planets, each with name, radius_km and moons.",
]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("mode", choices=["save", "diff"])
ap.add_argument("files", nargs="+")
ap.add_argument("--url", default="http://127.0.0.1:8080")
a = ap.parse_args()
if a.mode == "diff":
    x, y = (json.load(open(f)) for f in a.files)
    same = sum(p == q for p, q in zip(x, y))
    print(f"identical: {same}/{len(x)}")
    sys.exit(same != len(x) or len(x) != len(y))
out = []
for seed in (11, 12):
    for p in PROMPTS:
        body = dict(messages=[dict(role="user", content=p)], seed=seed, max_tokens=400, temperature=0.7, top_p=0.8, top_k=20,
                    cache_prompt=False, chat_template_kwargs=dict(enable_thinking=False))
        req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as f:
            out.append(json.load(f)["choices"][0]["message"]["content"])
json.dump(out, open(a.files[0], "w"), ensure_ascii=False)
print(f"saved {len(out)} replies")
