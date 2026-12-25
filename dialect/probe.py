"""How many FineWeb pages sit on each country's domains. Reads only the URL column of a few row groups."""
import collections, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
import fsspec
import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/sample/10BT/{:03d}_00000.parquet"
TLDS = "uk au ca in ie nz za us ng sg ph ke gh pk my jm".split()

def probe(shard, groups=40):
    with fsspec.open(URL.format(shard), block_size=2**20) as f:
        p = pq.ParquetFile(f); n = p.num_row_groups
        idx = list(range(0, n, max(1, n // groups)))
        c = collections.Counter(); sites = collections.defaultdict(set); rows = 0
        for u in p.read_row_groups(idx, columns=["url"]).column("url").to_pylist():
            h = (urlsplit(u).hostname or "").lower(); t = h.rsplit(".", 1)[-1]; rows += 1
            if t in TLDS: c[t] += 1; sites[t].add(h)
        return n, p.metadata.num_rows, rows, c, {k: len(v) for k, v in sites.items()}, p.schema_arrow.names, p.metadata.row_group(0).total_byte_size

for r in ThreadPoolExecutor(2).map(probe, map(int, sys.argv[1:])): print(r)
