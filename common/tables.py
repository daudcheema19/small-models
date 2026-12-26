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


SHOWN = [("qwen", "Qwen3-0.6B"), ("smol360", "SmolLM2-360M"), ("smol135", "SmolLM2-135M")]


def final():
    return json.loads(Path("results/final.json").read_text())


def chosen(task, res):
    """{size: run name} for the setting chosen on validation, without the repeat seeds."""
    small = [n for n in res[task]["validation"] if n.startswith(f"{task}-smol360-") and "seed" not in n]
    setting = small[0].split("smol360-")[1] if small else None
    return {k: f"{task}-{k}-{setting}" for k, _ in SHOWN if f"{task}-{k}-{setting}" in res[task]["validation"]}


def headline_final():
    res = final()
    t, best = res["headline"]["test"], chosen("headline", res)
    base = json.loads(Path("headline/results/baselines.json").read_text())
    cols = ["all", "p<0.05", "p>=0.05"]
    top = base["ceiling"]["by_group_given_outcomes"]
    row = lambda n, a: f"| {n} | " + " | ".join(f(a[c]) for c in cols) + " |"
    out = ["| | All 2,055 pairs | p < 0.05 (573) | p >= 0.05 (1,482) |", "|---|---|---|---|"]
    out += [row(n, t[best[k]]["accuracy"]) for k, n in SHOWN if k in best]
    q = f"{best['smol135']}/q4"
    if q in t:
        out.append(row("SmolLM2-135M shrunk to 87 MB (the demo)", t[q]["accuracy"]))
    out += [row("Claude Opus 5.6", t["opus"]["accuracy"]), row("Bag of words", base["bag_of_words_logreg"]),
            "| Estimated limit | " + " | ".join(f"{top[c] * 100:.1f}%" for c in cols) + " |"]
    d = lambda a: f"{a['value'] * 100:+.1f} points ({a['lo'] * 100:+.1f} to {a['hi'] * 100:+.1f})"
    out += ["", "Accuracy minus that of Opus on the same pairs:", "", "| | All pairs | p < 0.05 |", "|---|---|---|"]
    out += [f"| {n} | {d(t['minus_opus'][best[k]])} | {d(t['minus_opus_p<0.05'][best[k]])} |" for k, n in SHOWN if k in best]
    seeds = {k: [v["accuracy"]["all"]["value"] * 100 for r, v in t.items() if (r == best[k] or r.startswith(best[k] + "-seed")) and "/" not in r] for k in best}
    many = [f"{n} {', '.join(f'{x:.1f}%' for x in seeds[k])}" for k, n in SHOWN if len(seeds.get(k, [])) > 1]
    o = t["opus"]
    return "\n".join(out) + (f"\n\nThe same training with other random seeds, all pairs: {'; '.join(many)}." if many else "") + (
        f"\n\nOpus cost ${o['usd_per_1000']:.2f} per 1,000 pairs at list prices and took {o['median_seconds_with_cli']:.1f} s per pair (median), which includes "
        f"starting the command-line tool; the API part was {o['median_api_seconds']:.1f} s.")


def fill(text):
    for name, fn in [("headline", headline), ("dialect", dialect), ("headline-final", headline_final)]:
        if f"<!-- {name} -->" not in text:
            continue
        text = re.sub(rf"<!-- {name} -->.*?<!-- end -->", lambda _: f"<!-- {name} -->\n{fn()}\n<!-- end -->", text, flags=re.S)
    return text


if __name__ == "__main__":
    p = Path("WRITEUP.md")
    p.write_text(fill(p.read_text()))
