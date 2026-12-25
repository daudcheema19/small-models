"""Masked passages with country labels, split by website. Run: uv run python -m dialect.build

Outputs data/dialect/{train,val,test,news}.jsonl and besstie.jsonl, plus dialect/frozen/ with the test sets as FineWeb
ids, labels and text hashes. The texts themselves are not committed: the pages belong to their authors."""
import hashlib
import json
import re
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common.text import clean, stable_hash
from dialect.common import COUNTRIES, label, name_of, site_of, tld_country
from dialect.mask import mask

OUT, FROZEN = Path("data/dialect"), Path("dialect/frozen")
SITES_PER_COUNTRY = 9000
PAGES = {"web": 3, "news": 12}  # most pages from one site
TEST_PER, VAL_PER, NEWS_PER, BESSTIE_PER = 250, 150, 100, 300


def index():
    """Labelled pages of every shard, without their text."""
    table = pd.read_csv("dialect/sites.csv").set_index("site")
    tc, tk = table.country.to_dict(), table.kind.to_dict()
    parts = []
    for f in sorted(Path("data/fineweb").glob("*.parquet")):
        d = pq.read_table(f, columns=["id", "url"], use_threads=False).to_pandas()
        d["shard"], d["row"] = f.stem, range(len(d))
        d["site"] = d.url.map(site_of)
        lab = {s: label(s, tc.get(s), tk.get(s)) for s in d.site.unique() if s}
        d["lab"] = d.site.map(lab)
        d = d.dropna(subset=["lab"]).drop(columns="url")
        # At most 12 pages a site are ever used, so the rest can go before the shards are joined.
        d["order"] = [stable_hash("page", i) for i in d.id]
        parts.append(d.sort_values("order").groupby("site").head(max(PAGES.values())))
    d = pd.concat(parts, ignore_index=True)
    d["country"], d["kind"] = d.lab.str[0], d.lab.str[1]
    # huffingtonpost.ca, .in and .co.uk: one name in several countries is a multinational or a coincidence.
    seen = defaultdict(set)
    for s, c in zip(d.site, d.country):
        if tld_country(s):
            seen[name_of(s)].add(c)
    multi = {n for n, c in seen.items() if len(c) > 1}
    d = d[~d.site.map(name_of).isin(multi)]
    d = d.sort_values("order")
    d = d[d.groupby("site").cumcount() < d.kind.map(PAGES)]
    keep = set()
    for (_, kind), g in d.groupby(["country", "kind"]):
        keep.update(sorted(g.site.unique(), key=lambda s: stable_hash("site", s))[:SITES_PER_COUNTRY])
    return d[d.site.isin(keep)].drop(columns=["lab", "order"]), len(multi)


def passage(text, key):
    """40 to 150 words of consecutive full sentences from a random place in the page, masked. None if poor."""
    lines = [l.strip() for l in text.split("\n")]
    lines = [l for l in lines if len(l.split()) >= 8 and l[-1] in ".!?\"'”’)"]
    sents = [s for l in lines for s in re.split(r"(?<=[.!?])\s+", clean(l)) if s]
    if len(sents) < 2:
        return None
    want = 40 + stable_hash("len", key) % 111
    start = stable_hash("start", key) % max(1, len(sents) * 2 // 3)
    got, n = [], 0
    for s in sents[start:]:
        got.append(s)
        n += len(s.split())
        if n >= want:
            break
    if n < 40 or n > 250:
        return None
    raw = " ".join(got)
    m = mask(raw)
    w = m.split()
    if sum("[" in x for x in w) > 0.25 * len(w) or sum(c.isalpha() or c.isspace() for c in m) < 0.88 * len(m):
        return None
    return raw, m


def extract(job):
    shard, rows = job
    pa.set_cpu_count(1)
    f = pq.ParquetFile(f"data/fineweb/{shard}.parquet")
    rows, out, base = sorted(rows), [], 0
    for g in range(f.num_row_groups):
        b = f.read_row_group(g, columns=["id", "text"], use_threads=False)
        take = [r - base for r in rows if base <= r < base + len(b)] if rows and rows[0] < base + len(b) else []
        rows = rows[len(take):]
        if take:
            t = b.take(pa.array(take))
            for i, x in zip(t.column(0).to_pylist(), t.column(1).to_pylist()):
                p = passage(x, i)
                if p:
                    out.append((i, *p))
        base += len(b)
    return out


def shingles(m, k=8):
    """One 64-bit number per run of k words."""
    w = np.array([zlib.crc32(x.encode()) * 2654435761 % 2**64 for x in re.findall(r"[a-zà-ÿ']+", m.lower())], dtype=np.uint64)
    if len(w) < k:
        return np.empty(0, np.uint64)
    h = np.zeros(len(w) - k + 1, np.uint64)
    for j in range(k):  # wraps around at 64 bits on purpose
        h = h * np.uint64(1099511628211) + w[j:len(w) - k + 1 + j]
    return np.unique(h)


def drop_copies(d):
    """Remove passages that share any run of 8 words with another: syndicated news, boilerplate, spam.
    If all copies are from one country the first is kept; otherwise none, since the label would be a guess."""
    runs = [shingles(m) for m in d.text]
    h, i = np.concatenate(runs), np.repeat(np.arange(len(runs)), [len(r) for r in runs])
    o = np.lexsort((i, h))
    h, i = h[o], i[o]
    starts = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
    ends = np.r_[starts[1:], len(h)]
    country, bad = d.country.to_numpy(), set()
    for a, b in zip(starts[ends - starts > 1], ends[ends - starts > 1]):
        ids = i[a:b].tolist()
        bad.update(ids if len({country[j] for j in ids}) > 1 else ids[1:])
    return d[[j not in bad for j in range(len(d))]], len(bad)


def besstie():
    parts = [pd.read_csv(f).assign(split=f.stem) for f in sorted(Path("data/besstie").glob("*.csv"))]
    d = pd.concat(parts, ignore_index=True)
    d["country"] = d.variety.map({"en-UK": "UK", "en-AU": "AU", "en-IN": "IN"})
    d["raw"] = d.text.astype(str).map(clean)
    d["text"] = d.raw.map(mask)
    d = d[d.text.str.split().str.len().between(20, 250)].drop_duplicates("text")
    d["id"] = [f"besstie-{stable_hash(t) % 10**10:010d}" for t in d.raw]
    d["k"] = [stable_hash("besstie", i) for i in d.id]
    d = d.sort_values("k").groupby(["country", "source"]).head(BESSTIE_PER)
    return d[["id", "country", "source", "text", "raw"]].sort_values("id")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FROZEN.mkdir(parents=True, exist_ok=True)
    idx, multi = index()
    print("pages chosen", len(idx), flush=True)
    jobs = [(s, g.row.tolist()) for s, g in idx.groupby("shard")]
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as ex:  # fresh, small processes
        rows = [r for part in ex.map(extract, jobs) for r in part]
    d = pd.DataFrame(rows, columns=["id", "raw", "text"]).merge(idx, on="id").sort_values("id").reset_index(drop=True)
    good = len(d)
    d, copies = drop_copies(d)
    d["k"] = [stable_hash("split", s) for s in d.site]
    d["site_no"] = [stable_hash("site_no", s) % 10**10 for s in d.site]
    web, news = d[d.kind == "web"].sort_values(["k", "id"]), d[d.kind == "news"]
    firsts = web.drop_duplicates("site").groupby("country").site
    test_sites, val_sites = set(firsts.head(TEST_PER)), set(web[~web.site.isin(set(firsts.head(TEST_PER)))].drop_duplicates("site").groupby("country").site.head(VAL_PER))
    sets = {
        "test": web[web.site.isin(test_sites)].drop_duplicates("site"),
        "val": web[web.site.isin(val_sites)].drop_duplicates("site"),
        "train": web[~web.site.isin(test_sites | val_sites)],
    }
    n = news.assign(o=[stable_hash("news", i) for i in news.id]).sort_values("o")
    n = n.assign(r=n.groupby("site").cumcount()).sort_values(["r", "o"])  # every site once before any site twice
    sets["news"] = n.groupby("country").head(NEWS_PER)
    for name, s in sets.items():
        s = s.sort_values("id")[["id", "shard", "country", "site", "site_no", "text", "raw"]]
        s.to_json(OUT / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        sets[name] = s
    b = besstie()
    b.to_json(OUT / "besstie.jsonl", orient="records", lines=True, force_ascii=False)
    hashes = {}
    for name, s in [("test", sets["test"]), ("news", sets["news"]), ("besstie", b)]:
        s = s.assign(text_sha256=[hashlib.sha256(t.encode()).hexdigest()[:32] for t in s.text])
        cols = [c for c in ["id", "shard", "country", "source", "site_no", "text_sha256"] if c in s]
        s[cols].to_json(FROZEN / f"{name}.jsonl", orient="records", lines=True)
        hashes[name] = hashlib.sha256((FROZEN / f"{name}.jsonl").read_bytes()).hexdigest()
    (FROZEN / "SHA256SUMS").write_text("".join(f"{h}  {n}.jsonl\n" for n, h in hashes.items()))
    stats = {
        "pages_chosen": len(idx), "good_passages": good, "dropped_as_copies": copies, "multi_country_names_dropped": multi,
        "passages": {n: s.country.value_counts().reindex(COUNTRIES, fill_value=0).to_dict() for n, s in sets.items()},
        "sites": {n: s.groupby("country").site.nunique().reindex(COUNTRIES, fill_value=0).to_dict() for n, s in sets.items()},
        "besstie": {f"{c}/{s}": int(k) for (c, s), k in b.groupby(["country", "source"]).size().items()},
        "median_words": float(sets["train"].text.str.split().str.len().median()), "sha256": hashes,
    }
    (FROZEN / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
