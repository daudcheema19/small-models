"""Simple baselines and the ceiling. Run: uv run python -m headline.baselines    Writes headline/results/baselines.json
Settings are chosen on validation pairs; the test set is scored once with the chosen settings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common.score import accuracy, bootstrap
from headline.build import one_per_test
from headline.ceiling import TAUS, effect, fit, oracle_given_outcome, oracle_overall
from headline.groups import groups


def read(name):
    path = "headline/frozen/test.jsonl" if name == "test" else f"data/headline/{name}.jsonl"
    return pd.read_json(path, lines=True, dtype={"id": str, "test": str})


def report(p, pred):
    return {g: bootstrap(accuracy, p.label[m], pred[m]) for g, m in groups(p).items()}


def main():
    train, val, test = read("train"), read("val"), read("test")
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[?!.\"']")
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=20, sublinear_tf=True)
    heads = pd.concat([train.a, train.b]).drop_duplicates()
    words.fit(heads), chars.fit(heads)

    def feats(p, kind):
        w = words.transform(p.a) - words.transform(p.b)
        return w if kind == "words" else hstack([w, chars.transform(p.a) - chars.transform(p.b)]).tocsr()

    # The features are a difference, so with no intercept, swapping the headlines flips the answer exactly.
    tuned = []
    for kind in ["words", "words+chars"]:
        X, V = feats(train, kind), feats(val, kind)
        for window in ["all", "clean"]:
            for minz in [0, 1]:
                keep = ((train.z.abs() >= minz) & ((window == "all") | ~train.bad_window)).to_numpy()
                size = train[keep].groupby("test").id.transform("size").to_numpy()
                for C in [0.03, 0.3, 3]:
                    m = LogisticRegression(C=C, fit_intercept=False, max_iter=300)
                    m.fit(X[keep], train.label[keep], sample_weight=1 / np.sqrt(size))
                    tuned.append((accuracy(val.label, m.predict(V)), kind, window, minz, C, m))
    best = max(tuned, key=lambda t: t[0])
    lr = best[-1]
    longer = np.where(test.a.str.len() >= test.b.str.len(), "A", "B")

    fitset = pd.concat([one_per_test(train[~train.bad_window]), val])
    w = fit(*effect(fitset))
    d, s = effect(test)
    per_pair = oracle_given_outcome(d, s, w)
    out = {
        "test_pairs": len(test),
        "group_sizes": {g: int(m.sum()) for g, m in groups(test).items()},
        "always_A": report(test, np.full(len(test), "A")),
        "longer_headline": report(test, longer),
        "bag_of_words_logreg": report(test, lr.predict(feats(test, best[1]))),
        "logreg_settings": dict(zip(["val_accuracy", "features", "train_tests", "min_abs_z", "C"], best[:-1])),
        "val_all_settings": [t[:-1] for t in tuned],
        "ceiling": {
            "expected_overall_from_sample_sizes": round(oracle_overall(s, w), 4),
            "by_group_given_outcomes": {g: round(float(per_pair[m].mean()), 4) for g, m in groups(test).items()},
            "effect_mixture": {str(t): round(float(x), 4) for t, x in zip(TAUS, w)},
        },
    }
    Path("headline/results").mkdir(exist_ok=True)
    Path("headline/results/baselines.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in ["always_A", "longer_headline", "bag_of_words_logreg", "logreg_settings", "ceiling", "group_sizes"]:
        print(k, json.dumps(out[k]))
    print([round(t[0], 3) for t in tuned])


if __name__ == "__main__":
    main()
