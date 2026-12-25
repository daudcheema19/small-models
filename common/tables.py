"""The write-up's result tables, made from the result files. Run: uv run python -m common.tables
Replaces the text between the <!-- name --> and <!-- end --> markers in WRITEUP.md; a test checks it is up to date."""
import json
import re
from pathlib import Path


def f(a):
    return f"{a['value'] * 100:.1f}% ({a['lo'] * 100:.1f}-{a['hi'] * 100:.1f})"


def headline():
    r = json.loads(Path("headline/results/baselines.json").read_text())
    names = {"all": "All", "p<0.05": "p < 0.05", "p<0.01": "p < 0.01", "p<0.001": "p < 0.001", "p>=0.05": "p >= 0.05",
             "diff<10%": "Click rates under 10% apart", "diff 10-25%": "10-25% apart", "diff 25-50%": "25-50% apart", "diff>=50%": "50% or more apart"}
    top = r["ceiling"]["by_group_given_outcomes"]
    out = ["| Pairs | Number | Longer headline | Bag of words | Estimated limit |", "|---|---|---|---|---|"]
    out += [f"| {n} | {r['group_sizes'][g]:,} | {f(r['longer_headline'][g])} | {f(r['bag_of_words_logreg'][g])} | {top[g] * 100:.1f}% |" for g, n in names.items()]
    return "\n".join(out) + f"\n\nAlways answering A gets {r['always_A']['all']['value'] * 100:.1f}%."


def dialect():
    r = json.loads(Path("dialect/results/baselines.json").read_text())
    names = {"words+chars, masked": "Words and letter groups, masked", "words, masked": "Words, masked",
             "grammar and spelling only, masked": "Grammar and spelling only, masked", "words, not masked": "Words, **not** masked"}
    out = ["| Baseline | New websites | News sites | BESSTIE, best of its 3 countries |", "|---|---|---|---|", "| Chance | 12.5% | 12.5% | 33.3% |"]
    out += [f"| {n} | {f(r[k]['test']['accuracy'])} | {f(r[k]['news']['accuracy'])} | {f(r[k]['besstie']['accuracy_3way'])} |" for k, n in names.items()]
    t = r["words+chars, masked"]["test"]
    return "\n".join(out) + (f"\n\nOn new websites, the first baseline has the right country in its top two {t['top2'] * 100:.0f}% of the time, and the right one "
        f"of five wider regions (such as Britain and Ireland) {f(t['region_accuracy'])} of the time. Its stated confidence is off by "
        f"{t['ece'] * 100:.0f} points on average, so percentages in the demo will need calibrating.")


def fill(text):
    for name, fn in [("headline", headline), ("dialect", dialect)]:
        text = re.sub(rf"<!-- {name} -->.*?<!-- end -->", lambda _: f"<!-- {name} -->\n{fn()}\n<!-- end -->", text, flags=re.S)
    return text


if __name__ == "__main__":
    p = Path("WRITEUP.md")
    p.write_text(fill(p.read_text()))
