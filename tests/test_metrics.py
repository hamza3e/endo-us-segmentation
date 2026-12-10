import numpy as np

from eus.metrics import bootstrap_mean, bootstrap_paired_diff, dice, hd95


def sq(x0, y0, s, shape=(50, 50)):
    m = np.zeros(shape, bool)
    m[y0 : y0 + s, x0 : x0 + s] = True
    return m


def test_dice_values():
    assert dice(sq(5, 5, 10), sq(5, 5, 10)) == 1.0
    assert dice(np.zeros((5, 5)), np.zeros((5, 5))) == 1.0
    assert abs(dice(sq(0, 0, 10), sq(5, 0, 10)) - 0.5) < 1e-9


def test_hd95_shift_and_empty():
    assert hd95(sq(5, 5, 10), sq(5, 5, 10)) == 0.0
    assert abs(hd95(sq(5, 5, 10), sq(8, 5, 10)) - 3.0) < 1e-9
    assert hd95(np.zeros((50, 50), bool), sq(5, 5, 10)) == np.hypot(50, 50)


def test_bootstrap_deterministic_and_paired():
    v = np.r_[np.ones(10), np.zeros(10)]
    g = np.repeat(np.arange(10), 2)
    assert bootstrap_mean(v, g, 200, 1) == bootstrap_mean(v, g, 200, 1)
    m, lo, hi = bootstrap_paired_diff(np.ones(20), np.ones(20) * 0.5, g, 200)
    assert m == lo == hi == 0.5
