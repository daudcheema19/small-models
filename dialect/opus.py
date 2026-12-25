"""Dialect guess for Opus. Prompts are developed on validation passages only.
Run with common/opus_run.py."""
import pandas as pd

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


def job(split, variant, n=None):
    """(rows in a fixed random order, prompts, system prompt)"""
    d = read(split)
    d = d.assign(k=[stable_hash("opus", i) for i in d.id]).sort_values("k").head(n or len(d))
    system = SYSTEM + ("\n\n" + few_shot(read("train", ["id", "country", "text"])) if variant == "few" else "")
    return d, [(r.id, f"Passage: {r.text}\nCountry:") for r in d.itertuples()], system


def parse(answer):
    return answer.strip().strip(".*").upper()[:2]
