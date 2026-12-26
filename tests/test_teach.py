import sqlite3

import numpy as np
import pytest

from nilm import teach, track

T0 = 1_700_000_000.0


@pytest.fixture
def record(tmp_path):
    """Write two readings a second of a home, plus devices [(start, end, leg 1, leg 2)]."""
    def make(devices, seconds=400, noise=2.0):
        rng = np.random.default_rng(1)
        t = np.arange(0, seconds, 0.5) + rng.uniform(0, 0.1, seconds * 2)
        legs = np.array([[200.0], [260.0]]) + rng.normal(0, noise, (2, len(t)))
        for a, b, one, two in devices:
            legs[:, (t >= a) & (t < b)] += np.array([[one], [two]])
        path = tmp_path / "sense.db"
        path.unlink(missing_ok=True)
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE frame (t REAL, w REAL, leg1_w REAL, leg2_w REAL)")
        db.executemany("INSERT INTO frame VALUES (?,?,?,?)", zip(T0 + t, legs.sum(0), *legs))
        db.commit()
        db.close()
        return path
    return make


def lesson(start=30.0, end=None):
    return teach.Lesson("Heater", T0 + start, end=None if end is None else T0 + end)


def test_learns_every_setting_and_the_side_it_is_on(record):
    path = record([(60, 90, 700, 0), (90, 130, 1400, 0), (130, 160, 700, 0)])
    s = teach.read(lesson(end=200), path)
    assert [round(x["watts"], -1) for x in s["levels"]] == [700, 1400]
    assert {x["supply"] for x in s["levels"]} == {"120 V, side A"}
    assert s["uses"] == 1 and not s["is_on"]


def test_walks_through_the_steps(record):
    path = record([(60, 100, 500, 500)])
    at = lambda t: teach.read(lesson(), path, now=T0 + t)
    assert at(50)["phase"] == "on" and at(80)["phase"] == "vary" and at(120)["phase"] == "again"
    assert at(80)["levels"][0]["supply"] == "240 V"


def test_leaves_out_something_else_that_stays_on(record):
    # A fridge starts in the middle and is still running at the end.
    path = record([(60, 150, 0, 900), (100, 400, 150, 0)])
    s = teach.read(lesson(end=200), path)
    assert [round(x["watts"], -1) for x in s["levels"]] == [900]
    assert [j["mine"] for j in s["jumps"]] == [True, False, True]


def test_what_you_say_is_final(record):
    path = record([(60, 150, 0, 900), (100, 400, 150, 0)])
    one = lesson(end=200)
    fridge = teach.read(one, path)["jumps"][1]
    one.marks[fridge["t"]] = True
    assert teach.read(one, path)["jumps"][1]["mine"]


def test_small_devices_are_found_in_a_quiet_home(record):
    s = teach.read(lesson(end=200), record([(60, 120, 22, 0)], noise=0.5))
    assert len(s["levels"]) == 1 and abs(s["levels"][0]["watts"] - 22) < 3


def test_nothing_seen_teaches_nothing(record):
    s = teach.read(lesson(end=200), record([]))
    with pytest.raises(ValueError):
        teach.signature("x", s)


def day(runs, base=300.0, n=40000):
    w = np.full(n, base, np.float32) + np.random.default_rng(2).normal(0, 3, n).astype(np.float32)
    for a, b, watts in runs:
        w[a:b] += watts
    return w


def test_a_taught_device_is_followed_through_its_settings():
    w = day([(5000, 5600, 700), (5600, 6200, 1400), (6200, 6500, 700), (6000, 9000, 150), (20000, 20500, 3000)])
    runs, _ = track.follow(track.Signature("h", [700, 1400]), track.events(w))
    assert len(runs) == 1
    assert [round(p[2]) for p in runs[0].parts] == [700, 1400, 700] and abs(runs[0].end - 6500) < 4


def test_a_device_still_on_has_no_end():
    w = day([(39000, 40000, 1200)])
    runs, sure = track.follow(track.Signature("h", [1200]), track.events(w), len(w), float(w[-60:].min()))
    assert runs[-1].end is None and sure > 2


def test_the_side_of_the_supply_tells_twins_apart():
    legs = np.stack([day([(5000, 5600, 1000)]), day([(9000, 9600, 1000)])])
    w = legs.sum(0)
    left = track.Signature("left", [1000], [[1000, 0]])
    runs, _ = track.follow(left, track.events(w, w, legs))
    assert [abs(r.start - 5000) < 4 for r in runs] == [True]


def test_only_one_device_claims_a_jump():
    w = day([(5000, 5600, 1000)])
    found = track.events(w)
    stories = {k: track.follow(track.Signature(k, [x]), found)[0] for k, x in (("a", 1000), ("b", 1025))}
    out = track.share_out(stories)
    assert len(out["a"]) == 1 and out["a"][0][1] == ["b"] and not out["b"]


def test_nothing_runs_below_the_quiet_level():
    # 60 small runs set the quiet level; then something fades out unseen.
    w = day([(1000 + i * 300, 1100 + i * 300, 200) for i in range(60)] + [(30000, 31000, 850)])
    w[30900:31100] += np.r_[np.linspace(0, -850, 100), np.linspace(-0, 0, 100)]
    runs, _ = track.follow(track.Signature("h", [850]), track.events(w), len(w), float(w[-60:].min()))
    assert all(r.end is not None for r in runs)


def halves(n=3000, seed=0):
    r = np.random.default_rng(seed)
    return np.stack([300 + r.normal(0, 4, n), 250 + r.normal(0, 4, n)]).astype(np.float32)


def test_a_120v_device_is_followed_through_240v_switching():
    legs = halves()
    legs[0, 1000:1200] += 750
    legs[0, 1200:1400] += 1450
    legs[:, 900:1100] += 2200  # water heater
    legs[:, 1400:1600] += 340  # starts in the second the heater stops
    sig = track.Signature("h", [750, 1450], [[750, 0], [1450, 0]])
    runs, _ = track.follow(sig, track.side_events(legs, 0), legs.shape[1], side=True)
    assert len(runs) == 1
    assert abs(runs[0].start - 1000) < 5 and abs(runs[0].end - 1400) < 5
    assert [p[2] for p in runs[0].parts] == [750, 1450]


def test_it_is_seen_within_fifteen_seconds_and_not_on_the_other_side():
    legs = halves()
    legs[1, 2985:] += 750
    for side, count in ((0, 0), (1, 1)):
        found = track.side_events(legs, side)
        pair = [[750, 0]] if side == 0 else [[0, 750]]
        runs, _ = track.follow(track.Signature("h", [750], pair), found, 3000,
                               track.low_since(legs[side] - legs[1 - side], found), side=True)
        assert len(runs) == count


def test_240v_appliances_cannot_claim_a_one_sided_jump():
    from nilm.live import correct
    legs = halves()
    legs[0, 1000:2000] += 1450
    legs[:, 2200:2500] += 1500
    est = np.zeros((2, 3000), np.float32)
    est[0, 1000:1040] = 1475  # dryer: wrong
    est[0, 2200:2500] = 3000  # dryer: right
    est[1, 1040:2000] = 1450  # microwave: possible
    correct(est, legs, ["dryer", "microwave"])
    assert est[0, 990:1050].max() == 0
    assert est[0, 2210:2490].min() == 3000
    assert est[1, 1050:1990].min() == 1450


def test_a_look_alike_step_is_let_go_when_power_falls_back():
    legs = halves()
    legs[0, 1000:1015] += 400  # a hair dryer nobody taught
    legs[0, 1015:1030] += 900
    legs[0, 1030:1045] += 1690  # its last step looks like the heater's 765 W
    legs[1, 1500:1700] += 1200  # the other side must not matter
    found = track.side_events(legs, 0)
    runs, _ = track.follow(track.Signature("h", [765, 1450], [[765, 0], [1450, 0]]), found, 3000,
                           track.low_since(legs[0] - legs[1], found), side=True)
    assert all(r.end is not None and r.end < 1060 for r in runs)


def test_a_long_run_survives_the_other_side_switching():
    legs = halves()
    legs[0, 1000:2500] += 765
    for a in range(1100, 2400, 200):
        legs[1, a : a + 90] += 1500
    runs, _ = track.follow(track.Signature("h", [765], [[765, 0]]), track.side_events(legs, 0), 3000, side=True)
    assert len(runs) == 1 and abs(runs[0].end - 2500) < 5
