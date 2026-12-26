import time

import numpy as np

from nilm import data, detect, labels


def signal(runs, seconds=20000, base=300, noise=3):
    w = np.full(seconds, float(base)) + np.random.default_rng(0).normal(0, noise, seconds)
    for a, b, watts in runs:
        w[a:b] += watts
    return w.astype(np.float32)


def found(w):
    return sorted((r.start, r.end, round(r.watts, -1)) for r in detect.pair(w, detect.steps(w)))


def close(got, want, slack=4):
    assert len(got) == len(want), got
    for g, w in zip(got, want):
        assert abs(g[0] - w[0]) <= slack and abs(g[1] - w[1]) <= slack and abs(g[2] - w[2]) <= 20


def test_finds_overlapping_runs():
    want = [(1000, 1600, 1500), (1200, 4000, 200), (6000, 6100, 3000)]
    close(found(signal(want)), want)


def test_does_not_pair_across_a_quiet_spell():
    # +500 that never cleanly ends, silence, then an unrelated -500
    w = signal([(1000, 1300, 500), (8000, 9000, 700)])
    w[1300:1420] += np.linspace(500, 0, 120)  # fades out: no switch-off step
    w[8000:8060] -= np.linspace(700, 0, 60)  # fades in: no switch-on step
    assert all(r[1] - r[0] < 5000 for r in found(w))


def test_groups_similar_runs():
    runs = [(500 + i * 900, 500 + i * 900 + 120, 1500) for i in range(20)]
    runs += [(900 + i * 900, 900 + i * 900 + 300, 100) for i in range(20)]
    w = signal(runs)
    groups, _ = detect.group(detect.pair(w, detect.steps(w)), 1, 0)
    assert sorted(round(g.watts, -1) for g in groups) == [100, 1500]


def test_measures_a_half_reported_appliance():
    runs = [(500 + i * 900, 500 + i * 900 + 200, 4500) for i in range(20)]
    sense = np.zeros(20000, np.float32)
    for a, b, _ in runs:
        sense[a:b] = 2250
    t = labels.rate(signal(runs), sense)
    assert abs(t.scale - 2) < 0.02 and t.agreement > 0.95


def test_runs():
    assert data.runs(np.array([1, 1, 0, 1], bool)).tolist() == [[0, 2], [3, 4]]


def test_skips_names_that_say_nothing():
    for name in ("Mystery Device 7", "Device 2", "Heat 6", "Motor 1", "Mystery Heat 17", "Other", "Light 3"):
        assert detect.NOT_A_NAME.match(name), name
    for name in ("Fridge 2", "Washer 2", "Garage Door", "Oven", "Light", "Dehumidifier"):
        assert not detect.NOT_A_NAME.match(name), name


def test_part_suggestions_must_make_sense():
    from nilm.data import History

    n = 200000
    on = np.zeros(n, bool)
    runs = []
    for a in range(1000, 190000, 6000):
        on[a : a + 1500] = True
        runs.append(detect.Run(a + 100, a + 900, 330, 1.0))
    h = History(0, np.zeros(n), np.zeros(n), {}, {})
    make = lambda watts: detect.Group(runs, watts, 13, 5, .3, 1.0, 1.0, [0] * 24)
    known = [("hp", "Heat pump", on, 2000.0, False), ("fridge", "Fridge", on, 150.0, False),
             ("wh", "Water heater", ~on, 4500.0, True)]
    first = detect.suggest(make(330), h, known)[0]
    assert first["merge"] == "hp"
    assert not any(s.get("merge") == "fridge" for s in detect.suggest(make(330), h, known))
    assert detect.suggest(make(4550), h, known)[0]["merge"] == "wh"  # same size


def test_tangled_cooking_is_gathered_into_meals():
    rng = np.random.default_rng(2)
    days = 14
    w = (700 + rng.normal(0, 15, days * 86400)).astype(np.float32)
    for d in range(days):
        a = d * 86400 + (17 - time.localtime(0).tm_hour) % 24 * 3600  # 5 PM local
        for burner in (1800, 2400, 1300):
            for t in range(a, min(a + 1500, len(w)), rng.integers(40, 90)):
                w[t : t + rng.integers(15, 45)] += burner
    g, out = detect.busy(w, [], 0)
    assert days - 2 <= len(g.runs) <= days and g.suggestions[0]["name"].startswith("Cooktop")
    assert max(range(24), key=lambda i: g.by_hour[i]) == 17


def test_a_quiet_home_has_no_tangled_use():
    assert detect.busy(np.full(86400 * 5, 600.0), [], 0) is None
