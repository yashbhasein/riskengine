import numpy as np

from volengine.riskhist import _tests


def test_kupiec_accepts_five_percent_and_rejects_fifteen():
    rng = np.random.default_rng(0)
    ok = rng.random(2000) < 0.05
    bad = rng.random(2000) < 0.15
    assert _tests(ok)["kupiec_p"] > 0.05
    r = _tests(bad)
    assert r["kupiec_p"] < 0.01 and r["verdict"].startswith("too many")


def test_clustering_detected():
    e = np.zeros(1000, bool)
    for start in range(0, 1000, 100):
        e[start:start + 5] = True          # breaches arrive in runs of five
    assert _tests(e)["clustering_p"] < 0.01
