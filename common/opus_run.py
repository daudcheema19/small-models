"""The Opus comparison, in blocks. Run: uv run python -m common.opus_run tune|test

tune: three prompts on the same 200 validation items per task. Rule, fixed before any of it ran: use the prompt with the
      best validation accuracy; on a tie, the cheaper one.
test: the chosen prompt on the frozen test sets.
Stops at a usage limit or above --max-usd (list prices, everything so far). The same command carries on."""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

from common.opus import UsageLimit, run

VARIANTS = [("zero", "low"), ("few", "low"), ("few", "high")]
TUNE_N = 200
TESTS = {"headline": ["test"], "dialect": ["test", "news", "besstie"]}
GOLD = {"headline": "label", "dialect": "country"}
RUNS = Path("runs/opus")


def spent():
    return sum(json.loads(l)["cost_usd"] for f in RUNS.glob("*.jsonl") for l in f.read_text().splitlines())


def work(task, split, variant, effort, a, n=None):
    mod = importlib.import_module(f"{task}.opus")
    d, items, system = mod.job(split, variant, n)
    out = RUNS / f"{task}-{split}-{variant}-{effort}.jsonl"
    while True:
        have = len(out.read_text().splitlines()) if out.exists() else 0
        if have >= len(items):
            break
        if a.max_new is not None and a.max_new <= 0:
            sys.exit("PAUSED: enough for this usage window")
        if spent() > a.max_usd:
            sys.exit(f"STOPPED: ${spent():.2f} spent, above the ${a.max_usd} guard")
        t = time.time()
        try:
            n_new = a.block if a.max_new is None else min(a.block, a.max_new)
            run(items, system, out, effort, a.workers, n_new)
            if a.max_new is not None:
                a.max_new -= n_new
        except UsageLimit as e:
            sys.exit(f"STOPPED at a limit: {e}")
        print(f"{time.strftime('%H:%M')} {out.name} {len(out.read_text().splitlines())}/{len(items)} block {time.time() - t:.0f}s total ${spent():.2f}", flush=True)
    got = {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}
    rows = [got[i] for i in d.id]
    pred = [mod.parse(r["answer"]) for r in rows]
    return {"variant": variant, "effort": effort, "n": len(rows), "correct": sum(p == y for p, y in zip(pred, d[GOLD[task]])),
            "unusable": sum(p not in set(d[GOLD[task]]) for p in pred), "usd_per_call": sum(r["cost_usd"] for r in rows) / len(rows),
            "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "test"])
    ap.add_argument("--block", type=int, default=250)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-usd", type=float, default=60)
    ap.add_argument("--max-new", type=int, help="stop after this many new calls")
    a = ap.parse_args()
    path = Path("results/opus-tuning.json")
    if a.stage == "tune":
        res = {}
        for task in TESTS:
            v = [work(task, "val", *x, a, TUNE_N) for x in VARIANTS]
            res[task] = {"tried": v, "chosen": max(v, key=lambda r: (r["correct"], -r["usd_per_call"]))}
            print(task, json.dumps(res[task]), flush=True)
        path.write_text(json.dumps(res, indent=1) + "\n")
    else:
        for task, splits in TESTS.items():
            c = json.loads(path.read_text())[task]["chosen"]
            for s in splits:
                r = work(task, s, c["variant"], c["effort"], a)
                print(task, s, "finished", r["n"], "unusable", r["unusable"], flush=True)
    print("STAGE DONE", flush=True)


if __name__ == "__main__":
    main()
