"""Bag-of-words baselines and checks for topic leaks. Run: uv run python -m dialect.baselines
Writes dialect/results/baselines.json. One process at a time; settings are chosen on validation."""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common.score import accuracy, bootstrap, ece, log_loss, macro_f1
from dialect.common import COUNTRIES, REGION

VOCAB_SAMPLE = 20_000
BESSTIE3 = ["UK", "AU", "IN"]
# Grammar words, common verbs and spelling endings: little topic, so a cleaner (but weaker) view of dialect.
FUNCTION = r"(?i)\b(?:the|a|an|and|or|but|if|of|to|in|on|at|by|for|from|with|as|is|are|was|were|be|been|being|am|do|does|did|done|have|has|had|having|will|would|shall|should|can|could|may|might|must|not|no|nor|n't|this|that|these|those|it|its|he|she|they|we|you|i|me|us|them|him|her|my|our|your|their|his|who|whom|which|what|when|where|why|how|there|here|than|then|so|such|very|too|also|just|only|even|still|yet|already|whilst|while|amongst|among|towards|toward|upon|into|onto|out|up|down|off|over|under|again|more|most|much|many|few|less|least|own|same|each|every|all|any|some|both|either|neither|about|around|before|after|since|until|till|per|via|got|gotten|get|gets|getting|\w+(?:our|ours|oured|or|ors|ored|ise|ised|ising|isation|ize|ized|izing|ization|yse|ysed|yze|yzed|tre|ter|ence|ense|ogue|og|elled|eled|elling|eling|mme|ment|lt|ed))\b|[,;:!?.()'\"-]"


def read(name, cols=None):
    parts = pd.read_json(f"data/dialect/{name}.jsonl", lines=True, dtype={"id": str, "shard": str}, chunksize=5000)
    return pd.concat([p[cols] if cols else p for p in parts], ignore_index=True)


def features(kind):
    if kind == "function":
        return [TfidfVectorizer(token_pattern=FUNCTION, ngram_range=(1, 1), min_df=5, sublinear_tf=True)]
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=150_000, dtype=np.float32, token_pattern=r"(?u)\[?\b\w+(?:['’]\w+)?\b\]?")
    if kind == "words":
        return [w]
    return [w, TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=10, sublinear_tf=True, max_features=60_000, dtype=np.float32)]


def region(P, classes):
    """Most likely region after adding up its countries' probabilities."""
    names = sorted(set(REGION.values()))
    R = np.stack([P[:, [REGION[c] == r for c in classes]].sum(1) for r in names], 1)
    return np.array(names)[R.argmax(1)]


def one(job):
    name, col, kind, Cs = job
    train, val = read("train", ["country", col]), read("val")
    vs = features(kind)
    # Counting every word pair in all passages takes several GB, so the vocabulary and weights come from a sample.
    sample = train[col].sample(VOCAB_SAMPLE, random_state=0)
    X = hstack([v.fit(sample).transform(train[col]) for v in vs], dtype=np.float32).tocsr()
    f = lambda d: hstack([v.transform(d[col]) for v in vs]).tocsr()
    V = f(val)
    models = [LogisticRegression(C=C, max_iter=150, class_weight="balanced").fit(X, train.country) for C in Cs]
    accs = [accuracy(val.country, m.predict(V)) for m in models]
    m = models[int(np.argmax(accs))]
    idx = {c: i for i, c in enumerate(m.classes_)}
    out = {"text": col, "features": kind, "val_accuracy": {str(C): round(a, 4) for C, a in zip(Cs, accs)}}
    for s in ["test", "news", "besstie"]:
        d = read(s)
        P = m.predict_proba(f(d))
        y = d.country.to_numpy()
        pred = m.classes_[P.argmax(1)]
        g = d.site_no if "site_no" in d else None
        out[s] = {"accuracy": bootstrap(accuracy, y, pred, groups=g)}
        if s == "besstie":
            p3 = np.array(BESSTIE3)[P[:, [idx[c] for c in BESSTIE3]].argmax(1)]
            out[s]["accuracy_3way"] = bootstrap(accuracy, y, p3)
            for src in ["google", "reddit"]:
                k = (d.source == src).to_numpy()
                out[s][f"accuracy_3way_{src}"] = bootstrap(accuracy, y[k], p3[k])
        else:
            yi = np.array([idx[c] for c in y])
            top2 = np.argsort(-P, 1)[:, :2]
            out[s] |= {"macro_f1": bootstrap(macro_f1, y, pred, groups=g), "log_loss": round(log_loss(yi, P), 4),
                       "ece": round(ece(yi, P), 4), "region_accuracy": bootstrap(accuracy, [REGION[c] for c in y], region(P, m.classes_), groups=g),
                       "top2": round(float((top2 == yi[:, None]).any(1).mean()), 4),
                       "recall": {c: round(float((pred[y == c] == c).mean()), 3) for c in COUNTRIES}}
    names = np.concatenate([v.get_feature_names_out() for v in vs])
    n = len(vs[0].vocabulary_)
    out["top_features"] = {c: names[:n][np.argsort(-m.coef_[idx[c], :n])[:40]].tolist() for c in COUNTRIES}
    return name, out


def main():
    # C=1 was also tried for words+chars: 0.390 on validation against 0.398 for C=3.
    jobs = [("words+chars, masked", "text", "words+chars", [3]), ("words, masked", "text", "words", [0.3, 1]),
            ("words, not masked", "raw", "words", [5]), ("grammar and spelling only, masked", "text", "function", [1])]
    with ProcessPoolExecutor(1, max_tasks_per_child=1) as ex:  # one at a time to stay under 3 GB
        res = dict(ex.map(one, jobs))
    res["majority"] = {"accuracy_8way": 1 / len(COUNTRIES), "accuracy_3way": 1 / 3, "note": "the test sets are balanced"}
    Path("dialect/results").mkdir(exist_ok=True)
    Path("dialect/results/baselines.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    for k, v in res.items():
        if "test" in v:
            print(k, v["val_accuracy"], {s: v[s]["accuracy"] for s in ["test", "news", "besstie"]}, "3way", v["besstie"]["accuracy_3way"], v["test"]["ece"], v["test"]["top2"], "region", v["test"]["region_accuracy"])
    for c, t in res["words, masked"]["top_features"].items():
        print(c, ", ".join(t[:28]))
    print(res["words, masked"]["test"]["recall"], res["words, masked"]["besstie"])


if __name__ == "__main__":
    main()
