"""Headline test for Opus. Prompts are developed on validation pairs only.
uv run python -m headline.opus --set val --variant few --n 5"""
import argparse
import json

import pandas as pd

from common.opus import run
from common.score import accuracy, bootstrap
from common.text import stable_hash
from headline.baselines import read

SYSTEM = """You judge headline A/B tests run by Upworthy, a US site known for viral stories, between 2013 and 2015. \
In each test, visitors to the site were randomly shown one of two headlines for the same story with the same picture. \
Pick the headline that got the higher click rate. Many results are close, so always give your best guess. \
Answer with one letter, A or B, and nothing else."""


def show(r):
    return f"A: {r.a}\nB: {r.b}"


def few_shot(train, n=16):
    """Clear results (p < 0.001) from training tests, half A and half B, one per test."""
    t = train[(train.p < 0.001) & ~train.bad_window]
    t = t.assign(k=[stable_hash("few", i) for i in t.id]).sort_values("k").drop_duplicates("test")
    t = pd.concat([t[t.label == c].head(n // 2) for c in "AB"]).sort_values("k")
    return "Examples from other tests, with the winner:\n\n" + "\n\n".join(f"{show(r)}\nWinner: {r.label}" for r in t.itertuples())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="val", choices=["val", "test"])
    ap.add_argument("--variant", default="few", choices=["zero", "few"])
    ap.add_argument("--effort", default="low")
    ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args()
    d = read(a.set)
    d = d.assign(k=[stable_hash("opus", i) for i in d.id]).sort_values("k").head(a.n)
    system = SYSTEM + ("\n\n" + few_shot(read("train")) if a.variant == "few" else "")
    out = f"runs/opus/headline-{a.set}-{a.variant}-{a.effort}.jsonl"
    rows = {r["id"]: r for r in run([(r.id, show(r) + "\nWinner:") for r in d.itertuples()], system, out, a.effort)}
    pred = [rows[i]["answer"].strip().strip(".*").upper()[:1] for i in d.id]
    print(out, "unusable answers:", sum(p not in "AB" or not p for p in pred), bootstrap(accuracy, d.label, pred))
    print(json.dumps(rows[d.id.iloc[0]]))


if __name__ == "__main__":
    main()
