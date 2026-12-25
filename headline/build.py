"""Turn the Upworthy archive into headline pairs. Run: uv run python -m headline.build

A pair is two headlines from one A/B test shown with the same image. Rules, all fixed before training:
- test set: the archive's holdout file, one pair per test, outside the window with broken randomisation
- train and validation: the exploratory and confirmatory files, minus any test that shares a headline,
  image or article text, or has a near-identical headline, with a test-set test
- at least 1,000 impressions per headline; exact ties dropped
"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm as gauss

from common.text import clean, nearest, norm, stable_hash

RAW = Path("data/upworthy")
OUT = Path("data/headline")
FROZEN = Path("headline/frozen")
SHA = {
    "exploratory": "8368313b060f4015a0c6fb34e6d788163cee29554144aba9390b14922eb9d8ce",
    "confirmatory": "b2a88288c88f2b67d40413c9bdbebe79a1c0b5d9a9354180549f59f3bfff685f",
    "holdout": "93832660b831aca16bbe314c60dba4a6815b0a5f9cdded1217671cfbfa5186ea",
}
BAD_START, BAD_END = "2013-06-25", "2014-01-11"  # authors' correction, Sci Data 2024
MIN_IMPRESSIONS = 1000
NEAR = 0.6  # character n-gram cosine above which two headlines count as the same story
VAL_TESTS = 1500


def load():
    parts = []
    for name, sha in SHA.items():
        raw = (RAW / f"{name}.csv").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, f"{name}.csv is not the published file"
        parts.append(pd.read_csv(RAW / f"{name}.csv", low_memory=False).assign(file=name))
    d = pd.concat(parts, ignore_index=True).rename(columns={"clickability_test_id": "test"})
    d = d.dropna(subset=["headline", "eyecatcher_id"])
    d["headline"] = d.headline.map(clean)
    d["key"] = d.headline.map(norm)
    d["lede_key"] = d.lede.fillna("").map(norm)
    # A test's date is that of its first package.
    first = pd.to_datetime(d.created_at, format="ISO8601").groupby(d.test).transform("min")
    d["date"] = first.dt.strftime("%Y-%m-%d")
    d["bad_window"] = (d.date >= BAD_START) & (d.date < BAD_END)
    return d[d.key != ""]


def usable_arms(d):
    """One row per test, image and headline (repeats summed), where the image had two or more headlines."""
    g = d.groupby(["file", "test", "eyecatcher_id", "key"], sort=True)
    a = g.agg(headline=("headline", "first"), clicks=("clicks", "sum"), impressions=("impressions", "sum"),
              lede_key=("lede_key", "first"), date=("date", "first"), bad_window=("bad_window", "first")).reset_index()
    a = a[a.impressions >= MIN_IMPRESSIONS]
    return a[a.groupby(["test", "eyecatcher_id"]).key.transform("size") >= 2]


def make_pairs(a):
    rows = []
    for (test, img), g in a.groupby(["test", "eyecatcher_id"], sort=True):
        recs = g.sort_values("key").to_dict("records")
        for x, y in itertools.combinations(recs, 2):
            if stable_hash("order", test, x["key"], y["key"]) % 2:
                x, y = y, x
            rows.append((f"{test}-{stable_hash(img, *sorted([x['key'], y['key']])) % 10**8:08d}", test, x["date"],
                         x["headline"], y["headline"], x["clicks"], x["impressions"], y["clicks"], y["impressions"],
                         x["bad_window"]))
    p = pd.DataFrame(rows, columns="id test date a b clicks_a imp_a clicks_b imp_b bad_window".split())
    ra, rb = p.clicks_a / p.imp_a, p.clicks_b / p.imp_b
    pool = (p.clicks_a + p.clicks_b) / (p.imp_a + p.imp_b)
    se = np.sqrt(pool * (1 - pool) * (1 / p.imp_a + 1 / p.imp_b))
    p["z"] = ((ra - rb) / se.where(se > 0)).round(4)
    p["p"] = (2 * gauss.sf(p.z.abs())).round(6)
    p["rel_diff"] = ((np.maximum(ra, rb) - np.minimum(ra, rb)) / np.minimum(ra, rb).where(np.minimum(ra, rb) > 0)).round(4)
    p["label"] = np.where(ra > rb, "A", "B")
    return p[(ra != rb) & p.z.notna()].reset_index(drop=True)


def one_per_test(p):
    pick = p.assign(k=[stable_hash("pick", i) for i in p.id]).sort_values("k").drop_duplicates("test")
    return pick.drop(columns="k").sort_values("id").reset_index(drop=True)


def related(a, test_ids, others):
    """Tests in `others` that share a headline, image or article with test_ids, or have a near-identical headline."""
    t, o = a[a.test.isin(test_ids)], a[a.test.isin(others)]
    hit = {}
    for col in ["key", "eyecatcher_id", "lede_key"]:
        s = set(t[col]) - {""}
        hit[col] = set(o[o[col].isin(s)].test)
    corpus = t.headline.drop_duplicates().tolist()
    q = o.headline.drop_duplicates().tolist()
    s, _ = nearest(q, corpus)
    near = {h for h, v in zip(q, s) if v >= NEAR}
    hit["near_headline"] = set(o[o.headline.isin(near)].test)
    return hit


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FROZEN.mkdir(parents=True, exist_ok=True)
    a = usable_arms(load())
    hold = a[(a.file == "holdout") & ~a.bad_window]
    test = one_per_test(make_pairs(hold))
    rest = a[a.file != "holdout"]
    hit = related(a, set(test.test), set(rest.test))
    drop = set().union(*hit.values())
    pool = rest[~rest.test.isin(drop)]
    clean_tests = sorted(set(pool[~pool.bad_window].test), key=lambda t: stable_hash("val", t))
    val_tests = set(clean_tests[:VAL_TESTS])
    val = one_per_test(make_pairs(pool[pool.test.isin(val_tests)]))
    hit_val = related(a, val_tests, set(pool.test) - val_tests)
    train = make_pairs(pool[~pool.test.isin(val_tests | set().union(*hit_val.values()))])
    for name, p in [("train", train), ("val", val), ("test", test)]:
        p.to_json(OUT / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    test.to_json(FROZEN / "test.jsonl", orient="records", lines=True, force_ascii=False)
    digest = hashlib.sha256((FROZEN / "test.jsonl").read_bytes()).hexdigest()
    (FROZEN / "test.sha256").write_text(f"{digest}  test.jsonl\n")
    stats = {
        "pairs": {"train": len(train), "train_outside_bad_window": int((~train.bad_window).sum()), "val": len(val), "test": len(test)},
        "tests": {"train": train.test.nunique(), "val": val.test.nunique(), "test": test.test.nunique()},
        "removed_from_train_for_overlap_with_test": {**{k: len(v) for k, v in hit.items()}, "total_tests": len(drop)},
        "removed_from_train_for_overlap_with_val": len(set().union(*hit_val.values())),
        "test_label_A_share": round(float((test.label == "A").mean()), 4),
        "test_share_p_below_0.05": round(float((test.p < 0.05).mean()), 4),
        "test_sha256": digest,
    }
    (FROZEN / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
