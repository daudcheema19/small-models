"""Best score anyone could expect, given that the recorded winner is itself a noisy measurement.

Model: the true log ratio of click rates in a pair is drawn from a mixture of zero-centred normals, and the measured
one adds known sampling noise. The mixture is fitted by EM on training and validation tests, never on the test set.
An oracle that always knows the truly better headline agrees with the recorded winner with probability
1/2 + atan(tau/s)/pi for each component. Reported overall and for each group of pairs."""
import numpy as np
from scipy.stats import norm

TAUS = np.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.9])


def effect(p):
    """Measured log rate ratio and its standard error (0.5 added so zero clicks work)."""
    ca, cb = p.clicks_a + 0.5, p.clicks_b + 0.5
    return (np.log(ca / p.imp_a) - np.log(cb / p.imp_b)).to_numpy(), np.sqrt(1 / ca + 1 / cb).to_numpy()


def fit(d, s, iters=2000):
    lik = norm.pdf(d[:, None], 0, np.sqrt(TAUS**2 + s[:, None] ** 2))
    w = np.full(len(TAUS), 1 / len(TAUS))
    for _ in range(iters):
        r = lik * w
        w = (r / r.sum(1, keepdims=True)).mean(0)
    return w


def oracle_overall(s, w):
    """Expected oracle accuracy before seeing the outcomes; uses only sample sizes."""
    return float(((0.5 + np.arctan2(TAUS, s[:, None]) / np.pi) * w).sum(1).mean())


def oracle_given_outcome(d, s, w):
    """Per pair: probability that the recorded winner is truly the better headline."""
    var = TAUS**2 + s[:, None] ** 2
    r = norm.pdf(d[:, None], 0, np.sqrt(var)) * w
    r /= r.sum(1, keepdims=True)
    return (r * norm.cdf(np.abs(d)[:, None] * TAUS / (s[:, None] * np.sqrt(var)))).sum(1)
