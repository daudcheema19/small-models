"""Accuracy, macro F1, log loss and calibration, with bootstrap 95% confidence intervals."""
import numpy as np


def bootstrap(fn, *arrays, groups=None, n=2000, seed=0):
    """fn(*arrays) with a 95% interval. Resamples whole groups when given (e.g. all texts of one site)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    size = len(arrays[0])
    if groups is None:
        draws = (rng.integers(0, size, size) for _ in range(n))
    else:
        _, inv = np.unique(np.asarray(groups), return_inverse=True)
        order = np.argsort(inv, kind="stable")
        members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
        draws = (np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(n))
    vals = [fn(*(a[i] for a in arrays)) for i in draws]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"value": round(float(fn(*arrays)), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4), "n": size}


def accuracy(y, pred):
    return float(np.mean(np.asarray(y) == np.asarray(pred))) if len(y) else float("nan")


def macro_f1(y, pred, labels=None):
    y, pred = np.asarray(y), np.asarray(pred)
    labels = np.unique(y) if labels is None else labels
    f = []
    for c in labels:
        tp = np.sum((y == c) & (pred == c))
        d = np.sum(y == c) + np.sum(pred == c)
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


def log_loss(y_idx, probs):
    p = np.clip(np.asarray(probs)[np.arange(len(y_idx)), y_idx], 1e-9, 1)
    return float(-np.log(p).mean())


def ece(y_idx, probs, bins=10):
    """Expected calibration error of the top guess."""
    probs = np.asarray(probs)
    conf, hit = probs.max(1), probs.argmax(1) == np.asarray(y_idx)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[b == k].mean() - conf[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def paired_diff(y, pred_a, pred_b, groups=None, n=2000, seed=0):
    """Accuracy of A minus accuracy of B on the same items, with a 95% interval."""
    a = (np.asarray(y) == np.asarray(pred_a)).astype(float)
    b = (np.asarray(y) == np.asarray(pred_b)).astype(float)
    return bootstrap(lambda x, z: float(np.mean(x - z)), a, b, groups=groups, n=n, seed=seed)
