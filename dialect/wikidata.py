"""Website -> country table from Wikidata (CC0), for sites whose domain does not show the country.
Run: uv run python -m dialect.wikidata    Writes dialect/sites.csv (site, country, kind)."""
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from dialect.common import COUNTRIES, site_of

QID = {"US": "Q30", "UK": "Q145", "CA": "Q16", "AU": "Q408", "NZ": "Q664", "IE": "Q27", "IN": "Q668", "ZA": "Q258"}
NEWS = {"newspaper": "Q11032", "daily newspaper": "Q1110794", "news website": "Q17232649", "magazine": "Q41298", "online newspaper": "Q1153191"}
OTHER = {"radio station": "Q14350", "television station": "Q1616075", "museum": "Q33506", "nonprofit": "Q163740",
         "business": "Q4830453", "public library": "Q28564", "theatre": "Q24354", "school": "Q3914", "high school": "Q9826",
         "university": "Q3918", "charity": "Q708676", "sports club": "Q847017", "brewery": "Q131734", "church": "Q16970",
         "hospital": "Q16917", "blog": "Q30849", "organization": "Q43229", "festival": "Q132241", "zoo": "Q43501",
         "library": "Q7075", "art gallery": "Q1007870", "restaurant": "Q11707", "enterprise": "Q6881511"}


def query(job):
    kind, cls, country = job
    q = f"SELECT DISTINCT ?u WHERE {{ ?x wdt:P31 wd:{cls}; wdt:P17|wdt:P495 wd:{QID[country]}; wdt:P856 ?u. }} LIMIT 40000"
    for attempt in range(5):
        r = requests.get("https://query.wikidata.org/sparql", params={"query": q, "format": "json"}, timeout=90,
                         headers={"User-Agent": "dialect-corpus-builder/1.0 (python-requests)"})
        if r.ok:
            return [(site_of(b["u"]["value"]), country, kind) for b in r.json()["results"]["bindings"]]
        time.sleep(int(r.headers.get("Retry-After", 5 * (attempt + 1))))
    print("failed", job, r.status_code)
    return []


def main():
    jobs = [(k, q, c) for group, name in ((NEWS, "news"), (OTHER, "org")) for q in group.values() for k in [name] for c in COUNTRIES]
    with ThreadPoolExecutor(3) as ex:
        rows = [r for part in ex.map(query, jobs) for r in part if r[0]]
    seen = {}
    for site, country, kind in rows:
        s = seen.setdefault(site, [set(), set()])
        s[0].add(country)
        s[1].add(kind)
    # A site claimed by two countries is ambiguous. One that is ever a news outlet counts as news.
    out = sorted((s, next(iter(c)), "news" if "news" in k else "org") for s, (c, k) in seen.items() if len(c) == 1)
    with open(Path("dialect/sites.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["site", "country", "kind"])
        w.writerows(out)
    import collections
    print(len(out), sorted(collections.Counter((c, k) for _, c, k in out).items()))


if __name__ == "__main__":
    main()
