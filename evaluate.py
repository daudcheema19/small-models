"""Scores for every finished model and for Opus on the frozen test sets. Run: .venv/bin/python evaluate.py
First copies new predictions and Opus answers from runs/ (not in git) to results/runs/ and results/opus/, then scores those copies,
so the scores can be reproduced from the repo alone. Writes results/final.json.
Works while runs are unfinished: what is missing is listed under "missing"."""
import hashlib
import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from common.score import accuracy, bootstrap, ece, log_loss, macro_f1, paired_diff
from dialect.baselines import BESSTIE3, region
from dialect.common import COUNTRIES, REGION
from headline.groups import groups
from train import COUNTRIES as ORDER

SETS = {"headline": ["test"], "dialect": ["test", "news", "besstie"]}
assert ORDER == COUNTRIES


def check_frozen():
    for sums in ["headline/frozen/test.sha256", "dialect/frozen/SHA256SUMS"]:
        for line in Path(sums).read_text().splitlines():
            h, name = line.split()
            assert hashlib.sha256((Path(sums).parent / name).read_bytes()).hexdigest() == h, f"{name} changed"


def gold(task, split):
    if task == "headline":
        from headline.baselines import read
    else:
        from dialect.baselines import read
    return read(split)


def lines(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def collect():
    """Copy what the scores need out of runs/. Speed tests and stand-in models are left out."""
    for r in Path("runs/gpu").glob("*"):
        if "speed" in r.name or not (r / "summary.json").exists():
            continue
        for f in [r / "summary.json", *r.glob("predictions-*.jsonl"), *r.glob("onnx/q?-*.jsonl")]:
            to = Path("results/runs") / f.relative_to("runs/gpu")
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, to)
    Path("results/opus").mkdir(exist_ok=True)
    for f in Path("runs/opus").glob("*.jsonl"):
        shutil.copyfile(f, Path("results/opus") / f.name)


def score(task, split, d, pred, P=None):
    if task == "headline":
        out = {"accuracy": {g: bootstrap(accuracy, d.label[m], pred[m]) for g, m in groups(d).items() if m.any()}}
        if P is not None:
            y = (d.label == "A").astype(int).to_numpy()
            two = np.stack([1 - P, P], 1)
            out |= {"log_loss": round(log_loss(y, two), 4), "ece": round(ece(y, two), 4)}
        return out
    y, g = d.country.to_numpy(), d.site_no.to_numpy() if "site_no" in d else None
    out = {"accuracy": bootstrap(accuracy, y, pred, groups=g)}
    if split != "besstie":
        out |= {"macro_f1": bootstrap(macro_f1, y, pred, groups=g), "recall": {c: round(float((pred[y == c] == c).mean()), 3) for c in COUNTRIES if (y == c).any()},
                "region_accuracy": bootstrap(accuracy, [REGION[c] for c in y], region(P, COUNTRIES) if P is not None else [REGION.get(p, "") for p in pred], groups=g)}
    if P is not None:
        yi = np.array([COUNTRIES.index(c) for c in y])
        out |= {"log_loss": round(log_loss(yi, P), 4), "ece": round(ece(yi, P), 4), "top2": round(float((np.argsort(-P, 1)[:, :2] == yi[:, None]).any(1).mean()), 4)}
        if split == "besstie":
            out["accuracy_3way"] = bootstrap(accuracy, y, np.array(BESSTIE3)[P[:, [COUNTRIES.index(c) for c in BESSTIE3]].argmax(1)])
    return out


def temperature(task, rows, d):
    """One number that makes validation confidence match accuracy, by log loss."""
    P = np.array([r["p"] for r in rows])
    if task == "headline":
        P, y = np.stack([P, 1 - P], 1), (d.label == "B").astype(int).to_numpy()
    else:
        y = np.array([COUNTRIES.index(c) for c in d.country])
    L = np.log(np.clip(P, 1e-6, 1))
    soft = lambda t: np.exp(L / t) / np.exp(L / t).sum(1, keepdims=True)
    return round(float(min(np.arange(0.5, 4.01, 0.05), key=lambda t: log_loss(y, soft(t)))), 2)


def main():
    check_frozen()
    collect()
    res, missing = {}, []
    tuning = json.loads(Path("results/opus-tuning.json").read_text())
    for task, sets in SETS.items():
        mod, c = importlib.import_module(f"{task}.opus"), tuning[task]["chosen"]
        runs = [r for r in sorted(Path("results/runs").glob(f"{task}-*")) if (r / "summary.json").exists()]
        res[task] = {"validation": {r.name: json.loads((r / "summary.json").read_text())["best"] for r in runs}}
        for split in sets:
            d = gold(task, split)
            key = "label" if task == "headline" else "country"
            files = {r.name: r / f"predictions-{split}.jsonl" for r in runs}
            files |= {f"{f.parent.parent.name}/{f.name.split('-')[0]}": f for r in runs for f in r.glob(f"onnx/q?-{split}.jsonl")}
            preds, out = {}, {}
            for name, f in files.items():
                got = {x["id"]: x["p"] for x in lines(f)}
                P = np.array([got[i] for i in d.id])
                pred = np.where(P > 0.5, "A", "B") if task == "headline" else np.array(COUNTRIES)[P.argmax(1)]
                preds[name], out[name] = pred, score(task, split, d, pred, P)
            o = Path(f"results/opus/{task}-{split}-{c['variant']}-{c['effort']}.jsonl")
            rows = lines(o) if o.exists() else []
            got = {x["id"]: x for x in rows}
            if len(got) < len(d):
                missing.append(f"opus {task} {split}: {len(got)}/{len(d)}")
            else:
                rows = [got[i] for i in d.id]
                p = np.array([mod.parse(x["answer"]) for x in rows])
                out["opus"] = score(task, split, d, p) | {
                    "unusable": int((~np.isin(p, d[key].unique())).sum()), "usd_total": round(sum(x["cost_usd"] for x in rows), 2),
                    "usd_per_1000": round(1000 * sum(x["cost_usd"] for x in rows) / len(rows), 2),
                    "median_seconds_with_cli": float(np.median([x["seconds"] for x in rows])), "median_api_seconds": float(np.median([x["api_seconds"] for x in rows]))}
                g = d.site_no.to_numpy() if "site_no" in d else None
                out["minus_opus"] = {n: paired_diff(d[key], q, p, groups=g) for n, q in preds.items()}
                if task == "headline":
                    m = (d.p < 0.05).to_numpy()
                    out["minus_opus_p<0.05"] = {n: paired_diff(d[key][m], q[m], p[m]) for n, q in preds.items()}
            res[task][split] = out
        val = gold(task, "val")
        res[task]["temperature"] = {f"{f.parent.parent.name}/{f.name.split('-')[0]}": temperature(task, lines(f), val) for r in runs for f in r.glob("onnx/q?-val.jsonl")}
    res["missing"] = missing
    Path("results/final.json").write_text(json.dumps(res, indent=1) + "\n")
    for task, sets in SETS.items():
        print("\n" + task, "validation", {k: (v["accuracy"].__round__(3), v["log_loss"].__round__(3)) for k, v in res[task]["validation"].items()})
        for s in sets:
            for n, r in res[task][s].items():
                if not n.startswith("minus"):
                    a = r["accuracy"]
                    print(f"{s:8}{n:34}", {k: f"{v['value']:.3f} ({v['lo']:.3f}-{v['hi']:.3f})" for k, v in (a if "all" in a else {"all": a}).items() if k in ("all", "p<0.05", "p<0.01")}, r.get("ece", ""))
    print("missing:", missing)


if __name__ == "__main__":
    main()
