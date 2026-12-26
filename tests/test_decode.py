import numpy as np

from nilm.decode import Element, decode, levels

HEATER, DRYER, OVEN = Element("wh", 4500, 5), Element("dryer", 5400, 5), Element("oven", 2950, 5)


def home(n=6 * 3600, seed=0):
    rng = np.random.default_rng(seed)
    w = 500 + rng.normal(0, 8, n)
    w[(np.arange(n) // 700) % 3 == 0] += 160  # a fridge
    return w


def test_finds_overlapping_elements_without_any_outside_help():
    w, n = home(), 6 * 3600
    truth = np.zeros((3, n), bool)
    truth[0, 3000:6000] = truth[0, 12000:12400] = True
    for a in range(4000, 9000, 500):
        truth[1, a : a + 300] = True
    for a in range(15000, 17000, 60):
        truth[2, a : a + 30] = True
    w += truth.T @ np.array([4530, 5350, 2990])
    p = decode(w, [HEATER, DRYER, OVEN], np.zeros((3, n)))
    for i in range(3):
        assert ((p[i] > 0.5) == truth[i]).mean() > 0.995, i


def test_physics_beats_a_stuck_label():
    """Sense keeps claiming a heater is on after its power has dropped away."""
    w, n = home(), 6 * 3600
    w[3000:3400] += 4500
    said = np.full((1, n), -1.0)
    said[0, 3000:5209] = 1.0  # and misses its end
    p = decode(w, [HEATER], said)
    assert (p[0, 3010:3390] > 0.9).all() and (p[0, 3410:] < 0.1).all()


def test_ignores_claims_with_no_jump():
    w, n = home(), 6 * 3600
    w[8000:8050] += 550
    said = np.full((1, n), -1.0)
    said[0, 8000:8045] = 1.0
    assert decode(w, [HEATER], said).max() < 0.5


def test_other_appliances_of_other_sizes_are_left_alone():
    w, n = home(), 6 * 3600
    w[5000:7000] += 2200
    w[9000:9900] += 9700
    p = decode(w, [HEATER, DRYER, OVEN], np.zeros((3, n)))
    assert p.max() < 0.5


def test_levels_use_the_measured_jump():
    w = home()
    on = np.zeros(len(w), bool)
    on[4000:4600] = True
    w[4000:4600] += 4610
    out = levels(w, on, 4500)
    assert abs(out[4300] - 4610) < 25 and out[3000] == 0


def test_one_appliance_is_likelier_than_a_coincidence():
    """2,970 + 1,500 W is also a water heater's size."""
    low = Element("low", 1500, 1.5)
    w, n = home(), 6 * 3600
    w[5000:7000] += 4460
    hints = np.zeros((3, n))
    hints[1], hints[2] = 0.05, 0.05
    p = decode(w, [HEATER, OVEN, low], hints)
    assert p[0, 5500] > 0.9 and p[1, 5500] < 0.1


def test_a_machine_changes_setting_in_one_move():
    high, low = Element("dryer", 5350, 5, "dryer"), Element("dryer_low", 1500, 1.5, "dryer")
    w, n = home(), 6 * 3600
    w[5000:5400] += 5350
    w[5400:7400] += 1500
    p = decode(w, [high, low], np.zeros((2, n)))
    assert (p[0, 5010:5390] > 0.9).all() and (p[1, 5410:7390] > 0.9).all()
    assert (p.sum(0) < 1.01).all()


def test_long_runs_need_a_visible_switch():
    w = home()
    w[3000:9000] += 2400  # a heat pump, mistaken for a 1,500 W heater
    on = np.zeros(len(w), bool)
    on[3500:8500] = True
    assert levels(w, on, 1500, unseen=1200).max() == 0
    assert levels(w, on, 1500).max() == 1500


def test_a_change_of_setting_counts_as_a_visible_switch():
    w = home()
    w[3000:4000] += 5350
    w[4000:8000] += 1500  # then fades out, so only its start is visible
    w[8000:9000] += np.linspace(1500, 0, 1000)
    on = np.zeros(len(w), bool)
    on[4000:8000] = True
    assert levels(w, on, 1500, unseen=1200, swaps=[1500 - 5350]).max() >= 1500
    assert levels(w, on, 1500, unseen=1200).max() == 0
