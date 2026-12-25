"""Keep FineWeb pages whose website belongs to one of the eight countries. Resumable: one output per shard.
Run: uv run python -m dialect.fetch 0 1 2 3 4"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from dialect.common import SHARED_HOSTS, name_of, site_of, tld_country

REV = "9bb295ddab0e05d785b879661af7260fed5140fc"
URL = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/{REV}/sample/10BT/{{:03d}}_00000.parquet"
OUT = Path("data/fineweb")


def fetch(shard):
    out = OUT / f"{shard:03d}.parquet"
    if out.exists():
        return f"{shard}: already done"
    pa.set_cpu_count(1)
    table = pd.read_csv("dialect/sites.csv").set_index("site")
    country, kind = table.country.to_dict(), table.kind.to_dict()
    tmp = OUT / f"{shard:03d}.download"
    with requests.get(URL.format(shard), stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(2**22):
                f.write(chunk)
        assert tmp.stat().st_size == int(r.headers["Content-Length"]), "short download"
    p = pq.ParquetFile(tmp)
    keep = []
    for g in range(p.num_row_groups):
        t = p.read_row_group(g, columns=["url"])
        rows = []
        for i, u in enumerate(t.column("url").to_pylist()):
            s = site_of(u)
            if not s or name_of(s) in SHARED_HOSTS:
                continue
            by_tld, by_table = tld_country(s), country.get(s)
            if (by_tld or by_table) and not (by_tld and by_table and by_tld != by_table):
                rows.append((i, s, by_tld or by_table, kind.get(s, "web"), "tld" if by_tld else "wikidata"))
        if rows:
            i, s, c, k, src = map(list, zip(*rows))
            full = p.read_row_group(g, columns=["id", "text", "url", "date", "language_score"]).take(pa.array(i))
            keep.append(full.append_column("site", pa.array(s)).append_column("country", pa.array(c))
                        .append_column("kind", pa.array(k)).append_column("label_from", pa.array(src)))
    t = pa.concat_tables(keep)
    part = out.with_suffix(".part")
    pq.write_table(t, part, compression="zstd", row_group_size=2000)  # small blocks keep later reads small
    part.rename(out)
    tmp.unlink()
    return f"{shard}: kept {len(t)} {pc.value_counts(t.column('country')).to_pylist()}"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as ex:
        for line in ex.map(fetch, map(int, sys.argv[1:])):
            print(line, flush=True)
    print("ALL DONE", flush=True)
