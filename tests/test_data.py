import numpy as np

from nilm import data


def test_gaps_are_filled_with_the_quiet_level_nearby():
    w = np.full(9000, 500, np.float32)
    w[100:300] = 4000
    w[2000:5000] = np.nan
    out = data.fill(w)
    assert np.isfinite(out).all() and abs(out[3000] - 500) < 1 and out[200] == 4000
    assert np.isnan(w[3000])  # the original keeps its gap


def test_a_gap_at_the_start_is_filled_too():
    w = np.full(9000, 700, np.float32)
    w[:6000] = np.nan
    assert (data.fill(w) == 700).all()
