import numpy as np

from nilm import labels
from nilm.data import History


def test_jumps_overrule_sense():
    n = 86400
    rng = np.random.default_rng(1)
    mains = (400 + rng.normal(0, 6, n)).astype(np.float32)
    sense = np.zeros(n, np.float32)
    mains[10000:12000] += 4540  # Sense gets this one right, at half power
    sense[10000:12000] = 2300
    mains[30000:30400] += 4540  # Sense notices the end of this one late
    sense[30000:32209] = 2300
    mains[50000:50900] += 4540  # Sense misses this one
    sense[70000:70045] = 1500  # Sense invents this one
    mains[74000:77500] += 4540  # Sense gives up on this one after its 2,209 s
    sense[74000:76209] = 2300
    h = History(0, mains, mains * 0, {"wh": sense}, {})
    watts, sure = labels.from_jumps(h)["water_heater"]
    on = watts > 1000
    want = np.zeros(n, bool)
    want[10000:12000] = want[30000:30400] = want[50000:50900] = want[74000:77500] = True
    assert (on != want).sum() < 30
    assert abs(watts[11000] - 4540) < 30
    assert sure.mean() > 0.95
