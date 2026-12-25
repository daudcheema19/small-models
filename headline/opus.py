"""Headline test for Opus. Prompts are developed on validation pairs only.
Run with common/opus_run.py."""
import pandas as pd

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


def job(split, variant, n=None):
    """(rows in a fixed random order, prompts, system prompt)"""
    d = read(split)
    d = d.assign(k=[stable_hash("opus", i) for i in d.id]).sort_values("k").head(n or len(d))
    system = SYSTEM + ("\n\n" + few_shot(read("train")) if variant == "few" else "")
    return d, [(r.id, show(r) + "\nWinner:") for r in d.itertuples()], system


def parse(answer):
    return answer.strip().strip(".*").upper()[:1]
