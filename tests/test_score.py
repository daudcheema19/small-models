import numpy as np
from common.score import accuracy, bootstrap, ece, macro_f1, paired_diff
from headline.ceiling import TAUS, fit, oracle_given_outcome, oracle_overall


def test_metrics():
    assert accuracy(["A", "B"], ["A", "A"]) == 0.5
    assert abs(macro_f1([0, 0, 1, 1], [0, 1, 1, 1]) - (2 / 3 + 0.8) / 2) < 1e-9
    assert ece([0, 0], [[1, 0], [1, 0]]) == 0


def test_interval_covers_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(0)
    hits = 0
    for s in range(200):
        x = rng.random(300) < 0.6
        r = bootstrap(lambda a: float(a.mean()), x, n=400, seed=s)
        hits += r["lo"] <= 0.6 <= r["hi"]
    assert 180 <= hits <= 199


def test_groups_widen_the_interval():
    y = np.repeat(np.random.default_rng(0).integers(0, 2, 50), 10)
    f = lambda a: float(a.mean())
    one, grouped = bootstrap(f, y), bootstrap(f, y, groups=np.repeat(np.arange(50), 10))
    assert grouped["hi"] - grouped["lo"] > 2 * (one["hi"] - one["lo"])


def test_paired_difference():
    y = np.array([1] * 100)
    r = paired_diff(y, [1] * 100, [1] * 50 + [0] * 50)
    assert r["value"] == 0.5 and r["lo"] > 0.35


def test_ceiling_recovers_a_simulated_oracle():
    rng = np.random.default_rng(1)
    true, s = rng.normal(0, 0.3, 20000), np.full(20000, 0.2)
    d = true + rng.normal(0, s)
    w = fit(d[:5000], s[:5000])
    real = np.mean(np.sign(true) == np.sign(d))
    assert abs(oracle_overall(s, w) - real) < 0.015
    assert abs(oracle_given_outcome(d, s, w).mean() - real) < 0.015
    assert abs(w.sum() - 1) < 1e-6 and len(w) == len(TAUS)
