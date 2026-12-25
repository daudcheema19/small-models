"""The run driver on CPU with the tiny model: a stop starts nothing new, and a rerun finishes the plan."""
import argparse
import json

import numpy as np
import pytest

import gpu_jobs as G
import train as T
from tests.test_train import tiny  # noqa: F401


def test_full_plan_stops_and_carries_on(tiny, tmp_path, monkeypatch):  # noqa: F811
    for k, v in {"QWEN": tiny, "S360": tiny, "S135": tiny, "REV": {tiny: "main"}, "RUNS": tmp_path,
                 "EPOCHS": {"headline": 0.4, "dialect": 0.4}, "SETS": {"headline": ["test"], "dialect": ["news"]}}.items():
        monkeypatch.setattr(G, k, v)
    load, small = T.load, {}

    def load_some(task, split, soft=False):  # the driver is tested here, not the data
        if (task, split, soft) not in small:
            small[task, split, soft] = load(task, split, soft)
        d, items, y = small[task, split, soft]
        return (d, items, y) if split in ("test", "news") else (d[:800], items[:800], y[:800])

    monkeypatch.setattr(T, "load", load_some)
    a, real, calls = argparse.Namespace(allow_gpu=False), T.main, []

    def main(argv):
        calls.append(argv)
        if len(calls) == 3:
            T.STOP.append(1)  # as SIGTERM would, while the third run is starting
        return real(argv)

    monkeypatch.setattr(T, "main", main)
    with pytest.raises(SystemExit):
        G.full(a)
    assert len(calls) == 3 and len(list(tmp_path.glob("*/summary.json"))) == 2
    T.STOP.clear()
    G.full(a)
    assert len(list(tmp_path.glob("*/summary.json"))) == 2 * 9
    assert len(calls) == 3 + 16
    p = [json.loads(l)["p"] for l in open(next(tmp_path.glob("dialect-*/predictions-news.jsonl")))]
    assert len(p) == 800 and np.allclose(np.sum(p, 1), 1, atol=1e-3)


def test_batches_cover_everything_once_and_are_repeatable():
    n = np.random.default_rng(0).integers(1, 500, 1003)
    b = T.batches(n, 32, 0, 1)
    assert sorted(np.concatenate(b)) == list(range(1003)) and len(b) == 32
    assert all((x == y).all() for x, y in zip(b, T.batches(n, 32, 0, 1)))
