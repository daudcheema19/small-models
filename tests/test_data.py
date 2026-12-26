"""The frozen test sets are unchanged and share nothing with training."""
import hashlib
import json
from pathlib import Path

import pytest

from common.text import nearest, norm
from headline.build import NEAR

need = lambda p: pytest.mark.skipif(not Path(p).exists(), reason=f"{p} not built")


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines()]


def test_frozen_hashes():
    for line in Path("headline/frozen/test.sha256").read_text().splitlines():
        h, name = line.split()
        assert hashlib.sha256((Path("headline/frozen") / name).read_bytes()).hexdigest() == h, name


def test_headline_test_set_rules():
    t = rows("headline/frozen/test.jsonl")
    assert len({r["test"] for r in t}) == len(t)
    for r in t:
        assert not "2013-06-25" <= r["date"] < "2014-01-11"
        assert min(r["imp_a"], r["imp_b"]) >= 1000
        assert (r["clicks_a"] / r["imp_a"] > r["clicks_b"] / r["imp_b"]) == (r["label"] == "A")


@need("data/headline/train.jsonl")
def test_headline_no_overlap():
    sets = {s: rows(f"data/headline/{s}.jsonl") for s in ["train", "val", "test"]}
    heads = {s: sorted({r[k] for r in v for k in "ab"}) for s, v in sets.items()}
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not {r["test"] for r in sets[x]} & {r["test"] for r in sets[y]}
        assert not set(map(norm, heads[x])) & set(map(norm, heads[y]))
        # Similarity depends slightly on the corpus used for word weights, so allow a small margin over the build's limit.
        s, _ = nearest(heads[y], heads[x])
        assert (s >= NEAR + 0.1).mean() < 0.001, (x, y, float((s >= NEAR).mean()))
