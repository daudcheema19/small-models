"""Text helpers shared by both projects."""
import hashlib
import html
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def clean(s: str) -> str:
    """Unescape HTML, drop tags, tidy whitespace. Keeps spelling and punctuation."""
    s = html.unescape(html.unescape(str(s)))
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm(s: str) -> str:
    """Key for exact-duplicate checks: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]+", " ", clean(s).lower()).strip()


def stable_hash(*parts) -> int:
    """The same number on every machine and run, unlike hash()."""
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big")


def nearest(queries, corpus, batch=500, ngram=(4, 5), min_df=2):
    """Best character n-gram cosine similarity in `corpus` for each query: (scores, indices)."""
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=min_df, dtype=np.float32, sublinear_tf=True)
    c = v.fit_transform(corpus).T.tocsc()
    scores, idx = [], []
    for i in range(0, len(queries), batch):
        s = (v.transform(queries[i:i + batch]) @ c).tocsr()
        top = s.argmax(axis=1)
        idx.append(np.asarray(top).ravel())
        scores.append(s.max(axis=1).toarray().ravel())
    return np.concatenate(scores), np.concatenate(idx)
