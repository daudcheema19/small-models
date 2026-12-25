"""Dialect guess for Opus. Prompts are developed on validation passages only.
uv run python -m dialect.opus --set val --variant few --n 5"""
import argparse
import json

import pandas as pd

from common.opus import run
from common.score import accuracy, bootstrap
from common.text import stable_hash
from dialect.baselines import read
from dialect.common import COUNTRIES, NAMES

SYSTEM = f"""You guess which country a piece of English writing comes from, using only how it is written: spelling, \
vocabulary, grammar and phrasing. The passages come from websites based in one of eight countries, each equally likely. \
Names, places, numbers, money and links are hidden as [NAME], [NUM], [MONEY] and [LINK]. Many passages have few clues, \
so always give your best guess. Answer with one code and nothing else: \
{", ".join(f"{c} ({NAMES[c]})" for c in COUNTRIES)}."""


def few_shot(train):
    """Two passages per country, 40 to 70 words, from training websites."""
    t = train[train.text.str.split().str.len().between(40, 70)]
    t = t.assign(k=[stable_hash("few", i) for i in t.id]).sort_values("k").groupby("country").head(2)
    return "Examples:\n\n" + "\n\n".join(f"Passage: {r.text}\nCountry: {r.country}" for r in t.itertuples())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="val", choices=["val", "test", "news", "besstie"])
    ap.add_argument("--variant", default="few", choices=["zero", "few"])
    ap.add_argument("--effort", default="low")
    ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args()
    d = read(a.set)
    d = d.assign(k=[stable_hash("opus", i) for i in d.id]).sort_values("k").head(a.n)
    system = SYSTEM + ("\n\n" + few_shot(read("train")) if a.variant == "few" else "")
    out = f"runs/opus/dialect-{a.set}-{a.variant}-{a.effort}.jsonl"
    rows = {r["id"]: r for r in run([(r.id, f"Passage: {r.text}\nCountry:") for r in d.itertuples()], system, out, a.effort)}
    pred = [rows[i]["answer"].strip().strip(".*").upper()[:2] for i in d.id]
    print(out, "unusable answers:", sum(p not in COUNTRIES for p in pred), bootstrap(accuracy, d.country, pred))
    print(json.dumps(rows[d.id.iloc[0]]["usage"]))


if __name__ == "__main__":
    main()
