"""How many usable pairs there are, and how often stories repeat across the official files."""
import pandas as pd
from common.text import norm, nearest
from headline.build import load, usable_arms

d = load()
print(d.groupby("file").test.nunique())
a = usable_arms(d)
print("usable tests", a.groupby(["file", "bad_window"]).test.nunique())
h = a[a.file == "holdout"]; t = a[a.file != "holdout"]
for k in ["key", "eyecatcher_id", "lede_key"]:
    s = set(t[k].dropna()) - {""}
    print("holdout tests sharing", k, h.groupby("test")[k].apply(lambda x: x.isin(s).any()).mean().round(3))
corpus = t.headline.drop_duplicates().tolist(); q = h.headline.drop_duplicates().tolist()
s, i = nearest(q, corpus)
print(pd.Series(s).describe(percentiles=[.5, .75, .9, .95]))
for lo, hi in [(.5, .55), (.6, .65), (.7, .75), (.8, .85)]:
    for j in [j for j in range(len(q)) if lo <= s[j] < hi][:3]:
        print(round(float(s[j]), 2), "|", q[j], "|", corpus[i[j]])
