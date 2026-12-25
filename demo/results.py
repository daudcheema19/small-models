"""The "How good is it?" panel of each page, from results/final.json. Run: .venv/bin/python -m demo.results
Needs the demo model to be scored: evaluate.py after shrink_eval.py on the test sets."""
import json
from pathlib import Path


def pc(a):
    return f"{a['value'] * 100:.0f}%"


def table(head, rows):
    r = lambda t, c: "<tr>" + "".join(f"<{t}>{x}</{t}>" for x in c) + "</tr>"
    return "<table><thead>" + r("th", head) + "</thead><tbody>" + "".join(r("td", x) for x in rows) + "</tbody></table>"


def headline(res, base, name):
    t, b = res["headline"]["test"], base["bag_of_words_logreg"]
    m, o, top = t[name]["accuracy"], t["opus"]["accuracy"], base["ceiling"]["by_group_given_outcomes"]
    rows = [["This model", pc(m["all"]), pc(m["p<0.05"])], ["Claude Opus 5.6", pc(o["all"]), pc(o["p<0.05"])],
            ["Counting words", pc(b["all"]), pc(b["p<0.05"])], ["Estimated limit", f"{top['all'] * 100:.0f}%", f"{top['p<0.05'] * 100:.0f}%"], ["Coin flip", "50%", "50%"]]
    return (f"<p>Winners picked, on {m['all']['n']:,} tests the model never saw. Many tests ended close to a tie, so nobody could get them all right.</p>"
            + table(["", "All tests", "Clear winners"], rows))


def dialect(res, base, name):
    d, b = res["dialect"], base["words+chars, masked"]
    m, o = {s: d[s][name]["accuracy"] for s in ["test", "news", "besstie"]}, {s: d[s]["opus"]["accuracy"] for s in ["test", "news", "besstie"]}
    rows = [["This model", *(pc(m[s]) for s in m)], ["Claude Opus 5.6", *(pc(o[s]) for s in o)], ["Counting words", *(pc(b[s]["accuracy"]) for s in m)], ["Chance", "13%", "13%", "13%"]]
    return ("<p>Right country out of eight, on websites the model never saw. Reviews and Reddit posts are closest to everyday writing.</p>"
            + table(["", "Websites", "News", "Reviews and posts"], rows))


if __name__ == "__main__":
    res = json.loads(Path("results/final.json").read_text())
    for task, fn in [("headline", headline), ("dialect", dialect)]:
        name = json.loads(Path(f"demo/{task}/model/manifest.json").read_text())["name"]
        try:
            html = fn(res, json.loads(Path(f"{task}/results/baselines.json").read_text()), name)
        except KeyError as e:
            print(task, "not ready:", e)
            continue
        Path(f"demo/{task}/results.html").write_text(html + "\n")
        print(html)
