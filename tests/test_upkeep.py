import datetime as dt
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

from nilm import data, install, live, store, train, update, upkeep
from nilm.data import DAY, History
from nilm.model import Model, Net, Target

START = 1_790_000_000 // DAY * DAY


class Says:
    """A model that answers with prepared watts; it finds its place by the clock in solar."""

    def __init__(self, targets, watts, until):
        self.shown, self.watts, self.notes = targets, watts, {"seen_until": until, "test": {}}

    def estimate(self, mains):
        return self.watts[:, -len(mains):]


def home(days=60, seed=0):
    """A heater at noon and a fridge that cycles all day, labelled by the meter."""
    rng = np.random.default_rng(seed)
    n = days * DAY
    ev, fridge = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for d in range(days):
        a = d * DAY + 43200 + int(rng.integers(-3000, 3000))
        ev[a : a + 5400] = 7000
    for a in range(0, n - 1200, 3600):
        fridge[a : a + 1200] = 150
    targets = [Target("ev", "EV", 7000, 1000), Target("fridge", "Fridge", 150, 30)]
    truth = train.Truth(targets, np.stack([ev, fridge]), np.ones((2, n), bool))
    return History(START, ev + fridge + 200, np.zeros(n), {}, {}), truth


def spoil(watts, share, seed):
    """Forget some of the hours."""
    out, rng = watts.copy(), np.random.default_rng(seed)
    for h in np.flatnonzero(rng.random(watts.shape[1] // 3600) < share):
        out[:, h * 3600 : (h + 1) * 3600] = 0
    return out


def hold(h, truth, old, new, days=14):
    a = len(h) - days * DAY
    (x, scores), (y, _) = (upkeep.judge(Says(truth.targets, w, 0), h, truth, a) for w in (old, new))
    return upkeep.contest(x, y, list(scores))


def test_only_a_clearly_better_model_wins():
    h, truth = home()
    good, bad = spoil(truth.watts, 0.1, 1), spoil(truth.watts, 0.4, 2)
    assert hold(h, truth, bad, good)["wins"]
    assert not hold(h, truth, good, bad)["wins"]
    assert not hold(h, truth, good, good)["wins"]


def test_equally_good_models_rarely_replace_each_other():
    """150 homes with ten appliances, each judged by two models that miss a random fifth."""
    runs, seconds = np.array([1, 4, 1, 2, 30, 24, 20, 15, 2, 3]), np.array([5400, 1200, 2400, 1800, 900, 900, 900, 2400, 120, 600])
    watts = np.array([7000, 4540, 5300, 3000, 150, 120, 100, 1500, 1100, 1000])

    def answer(rng, n, miss):
        hit, extra = rng.binomial(n, 1 - miss), rng.binomial(n, miss / 2)
        per = seconds[:, None]
        return np.stack([hit * per, (hit + extra) * per, n * per, (n - hit + extra) * per * watts[:, None],
                         n * per * watts[:, None]], -1).astype(float)

    def wins(miss_old, miss_new):
        out = 0
        for seed in range(150):
            rng = np.random.default_rng(seed)
            n = rng.poisson(np.tile(runs[:, None], 14))
            out += upkeep.contest(answer(rng, n, miss_old), answer(rng, n, miss_new), range(10))["wins"]
        return out / 150

    assert wins(0.2, 0.2) < 0.10
    assert wins(0.25, 0.15) > 0.75


def test_a_model_that_ruins_one_appliance_loses():
    h, truth = home()
    old = np.stack([spoil(truth.watts, 0.5, 3)[0], truth.watts[1]])
    new = np.stack([truth.watts[0], spoil(truth.watts, 0.3, 4)[1]])
    r = hold(h, truth, old, new)
    assert r["new"] > r["old"] and r["worse"] == ["fridge"] and not r["wins"]


def test_invented_use_costs_points():
    h, truth = home()
    truth.targets.append(Target("cooling", "Cooling", 3000, 500))
    n = len(h)
    truth = train.Truth(truth.targets, np.vstack([truth.watts, np.zeros(n, np.float32)]), np.ones((3, n), bool))
    dream = truth.watts.copy()
    dream[2, ::2] = 3000
    r = hold(h, truth, truth.watts, dream)
    assert r["new"] < r["old"] and not r["wins"]


def test_notices_a_fall_since_installation():
    h, truth = home()
    a = len(h) - 7 * DAY
    tally, _ = upkeep.judge(Says(truth.targets, spoil(truth.watts, 0.4, 5), 0), h, truth, a)
    assert upkeep.fallen(tally, ["ev", "fridge"], {"ev": 0.5, "fridge": 0.98}) == ["fridge"]


def test_tells_a_lost_label_from_an_appliance_that_is_gone_or_resting():
    h, truth = home()
    model = Says(truth.targets, truth.watts.copy(), 0)
    assert upkeep.missing(model, h, truth) == ([], [])
    truth.watts[1, -10 * DAY :] = 0  # the meter forgot the fridge; the model still sees it
    assert upkeep.missing(model, h, truth) == (["fridge"], [])
    truth.watts[0, -10 * DAY :] = model.watts[0, -10 * DAY :] = 0  # nobody sees the charger any more
    assert upkeep.missing(model, h, truth) == (["fridge"], ["ev"])
    truth.watts[0, -40 * DAY :] = model.watts[0, -40 * DAY :] = 0  # out of season, not news
    assert upkeep.missing(model, h, truth) == (["fridge"], [])


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """Model files in a folder of their own, and a contest without real training."""
    for name in ("CURRENT", "PREVIOUS", "CANDIDATE"):
        monkeypatch.setattr(install, name, tmp_path / f"{name.lower()}.pt")
    h, truth = home()
    install.CURRENT.write_text("old")
    said, puts = {}, []

    def contest(old, new, until):
        monkeypatch.setattr(upkeep, "_load", lambda: (h, truth))
        monkeypatch.setattr(upkeep, "Model", SimpleNamespace(load=lambda path: Says(truth.targets, old, until)))

        def learn(h, truth, until, *_):
            said["until"] = until
            return Says(truth.targets, new, h.start + until)

        monkeypatch.setattr(upkeep, "learn", learn)
        monkeypatch.setattr(install, "write", lambda model, path: None)
        monkeypatch.setattr(install, "put", puts.append)
        return upkeep.retrain(log=lambda s: None)

    return SimpleNamespace(h=h, truth=truth, contest=contest, said=said, puts=puts)


def test_retraining_installs_the_winner_and_only_the_winner(desk):
    good, bad = desk.truth.watts, spoil(desk.truth.watts, 0.5, 6)
    until = START + 30 * DAY
    won = desk.contest(bad, good, until)
    assert won["state"] == "installed" and len(desk.puts) == 1
    assert desk.said["until"] == len(desk.h) - 14 * DAY  # it never saw the days it was judged on
    assert desk.puts[0].notes["test"]["ev"]["f1"] > 0.99
    assert desk.contest(good, bad, until)["state"] == "kept" and len(desk.puts) == 1


def test_no_contest_when_it_would_not_be_fair(desk):
    good = desk.truth.watts.copy()
    r = desk.contest(good, good, START + 50 * DAY)
    assert (r["state"], r["why"]) == ("waiting", "days") and "until" not in desk.said
    assert upkeep.due({"check": {"at": 9e9}, "retrain": r}, r["ready"] - DAY) == []
    assert upkeep.due({"check": {"at": 9e9}, "retrain": r}, r["ready"]) == ["retrain"]
    desk.truth.watts[1, -10 * DAY :] = 0
    r = desk.contest(good, good, START + 30 * DAY)
    assert (r["why"], r["unlabelled"]) == ("labels", ["fridge"]) and "until" not in desk.said


def test_jobs_come_round_weekly_and_monthly():
    t = 1.8e9
    assert upkeep.due({}, t) == ["check", "retrain"]
    done = {"check": {"at": t}, "retrain": {"at": t, "state": "kept"}}
    when = {job: next(d for d in range(1, 60) if job in upkeep.due(done, t + d * DAY)) for job in ("check", "retrain")}
    assert when == {"check": 7, "retrain": 28}
    assert "retrain" in upkeep.due(done | {"retrain": {"at": t, "state": "failed"}}, t + 7 * DAY)


def test_one_failing_job_does_not_stop_the_other(desk, monkeypatch):
    monkeypatch.setattr(upkeep, "default_device", lambda: "cuda")
    kept = {}
    monkeypatch.setattr(upkeep, "remember", lambda **news: kept.update(news))
    monkeypatch.setattr(upkeep, "state", lambda db: {})

    def broken():
        raise RuntimeError("no memory")

    monkeypatch.setattr(upkeep, "check", broken)
    monkeypatch.setattr(upkeep, "retrain", lambda: {"at": 1, "state": "kept"})
    upkeep.auto(lambda s: None)
    assert kept["check"]["state"] == "failed" and "no memory" in kept["check"]["why"] and kept["retrain"]["state"] == "kept"


def tiny(name):
    return Model(Net(1, 8), [Target("ev", "EV", 7000, 1000)], 8, {"name": name})


def test_going_back_to_the_earlier_model(desk, monkeypatch):
    install.CURRENT.unlink()
    name = lambda path: Model.load(path, "cpu").notes["name"]
    install.put(tiny("first"))
    assert not install.PREVIOUS.exists()
    install.put(tiny("second"))
    assert (name(install.CURRENT), name(install.PREVIOUS)) == ("second", "first")
    install.back()
    assert (name(install.CURRENT), name(install.PREVIOUS)) == ("first", "second")


def test_the_running_app_switches_to_a_new_model(desk, tmp_path):
    install.CURRENT.unlink()
    follower = live.Live(None, tmp_path / "nilm.db", tmp_path / "none.db", watch=install.CURRENT)
    follower.refresh()
    assert follower.ids == []
    install.put(tiny("first"))
    follower.refresh()
    assert follower.ids == ["ev"] and follower.est.shape == (1, 0)
    model = follower.model
    follower.refresh()
    assert follower.model is model  # nothing changed, nothing loaded


def test_your_marks_outlive_the_model_and_correct_the_labels(tmp_path):
    db = store.connect(tmp_path / "nilm.db")
    h, truth = home(10)
    noon = int(np.flatnonzero(truth.watts[0] > 0)[0])
    wrong, missed = START + noon, START + 3 * DAY + 3600
    store.save_runs(db, "ev", [(wrong, wrong + 5400, 7000.0, 1.0), (missed, missed + 3600, 7000.0, 1.0)])
    store.set_verdict(db, "ev", wrong, "wrong")
    store.set_verdict(db, "ev", missed, "right")
    store.save_runs(db, "ev", [])  # a later model no longer finds either run
    marks = store.marks(db)
    assert [m["verdict"] for m in marks] == ["wrong", "right"]
    for m in marks:
        train.apply_mark(truth, h, m)
    assert not truth.watts[0, noon : noon + 5400].any() and truth.sure[0, noon : noon + 5400].all()
    assert (truth.watts[0, missed - START + 60 : missed - START + 3000] == 7000).all()
    store.save_runs(db, "ev", [(wrong, wrong + 5400, 7000.0, 1.0)])
    store.set_verdict(db, "ev", wrong, None)  # changed your mind
    assert [m["verdict"] for m in store.marks(db)] == ["right"]


def test_the_night_goes_on_after_a_failed_download():
    ran = []

    def run(command, **_):
        ran.append(command)
        if command == ["fetch"]:
            raise subprocess.CalledProcessError(1, command)

    kept = lambda: store.settings(store.connect())["update"]
    assert not update.once(["fetch"], run) and len(ran) == 3
    assert kept()["failed"] == "Downloading new days" and kept()["good"] is None
    assert not update.fresh()
    assert update.once([], run) and kept()["failed"] is None and time.time() - kept()["good"] < 60
    assert update.fresh() and not update.fresh(dt.datetime.now() + dt.timedelta(days=1))
