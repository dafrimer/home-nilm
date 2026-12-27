import sqlite3
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nilm import app, build, live, store
from nilm.model import Target


class Fake:
    """Stands in for the trained model: anything over 1,000 W is the heater."""

    window = 8192
    shown = [Target("heater", "Heater", 2000, 500), Target("fridge", "Fridge", 150, 30)]

    @classmethod
    def load(cls, path):
        return cls()

    def estimate(self, mains):
        m = np.nan_to_num(mains)
        return np.stack([np.where(m > 1000, 2000, 0), np.zeros(len(m))]).astype(np.float32)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An hour of recorded power with the heater on for the last 20 minutes."""
    monkeypatch.setattr(live, "Model", Fake)
    monkeypatch.setattr(build, "TIMELINE", tmp_path / "none")
    now = int(time.time())
    frames, path = tmp_path / "sense.db", tmp_path / "nilm.db"
    db = sqlite3.connect(frames)
    db.execute("CREATE TABLE frame (t REAL, w REAL, leg1_w REAL, leg2_w REAL)")
    db.executemany("INSERT INTO frame VALUES (?,?,?,?)",
                   [(now - s, w, w / 2, w / 2) for s in range(3600, -1, -1) for w in [2300.0 if s < 1200 else 300.0]])
    db.commit()
    db.close()
    db = store.connect(path)
    for id, name, status, source in (("heater", "Heater", "known", "model"), ("fridge", "Fridge", "known", "model"),
                                     ("load_900w", "Toaster", "suggested", "group")):
        store.save_appliance(db, id, name, "guess", status, source, watts=900, minutes=3, per_day=1,
                             kwh_day=.1, by_hour=[0] * 24, suggestions=[{"name": "Toaster", "score": .8, "why": "x"}])
    store.save_runs(db, "load_900w", [(now - 9000.0, now - 8800.0, 900.0, .05)])
    db.commit()
    db.close()
    follower = live.Live("x", path, frames)
    return follower, TestClient(app.create(path, follower)), now


def test_live_power_runs_and_energy(home):
    follower, web, now = home
    assert follower.step(now)["heater"] == 2000
    a = {x["id"]: x for x in web.get("/api/appliances").json()}
    assert a["heater"]["now_watts"] == 2000 and a["heater"]["is_on"] and not a["fridge"]["is_on"]
    run = web.get("/api/appliances/heater/runs").json()[0]
    assert abs(run["end"] - run["start"] - 1180) < 30

    follower.counted -= 300  # pretend the last update was five minutes earlier
    before = a["heater"]["total_kwh"]
    follower.step(now)
    after = {x["id"]: x for x in web.get("/api/appliances").json()}["heater"]["total_kwh"]
    assert after - before == pytest.approx(2000 * 300 / 3.6e6, rel=0.01)
    follower.step(now)  # nothing new, so nothing is counted twice
    assert {x["id"]: x for x in web.get("/api/appliances").json()}["heater"]["total_kwh"] == after


def test_restart_does_not_lose_or_repeat_energy(home):
    follower, web, now = home
    follower.step(now - 200)
    again = live.Live("x", follower.db_path, follower.frames)
    again.step(now)
    kwh = {x["id"]: x for x in web.get("/api/appliances").json()}["heater"]["total_kwh"]
    assert kwh == pytest.approx(2000 * 200 / 3.6e6, rel=0.02)


def test_chart_data(home):
    follower, web, now = home
    follower.step(now)
    d = web.get("/api/power", params={"start": now - 3000, "end": now - 60, "points": 100}).json()
    assert len(d["home"]) >= 100 and d["home"][-1] == 2300 and d["home"][0] == 300
    assert d["appliances"]["heater"][-1] == 2000 and "fridge" not in d["appliances"]
    assert web.get("/api/status").json()["always_on"] == 300
    assert web.get("/api/power", params={"start": 5, "end": 1}).status_code == 400


def test_naming_merging_and_ignoring(home):
    _, web, _ = home
    get = lambda: {x["id"]: x for x in web.get("/api/appliances").json()}
    assert web.post("/api/appliances/load_900w/name", json={"name": " Sandwich press "}).json() == {"ok": True}
    assert (get()["load_900w"]["name"], get()["load_900w"]["status"]) == ("Sandwich press", "known")
    web.post("/api/appliances/load_900w/merge", json={"into": "heater"})
    assert get()["load_900w"]["merged_into"] == "heater"
    web.post("/api/appliances/load_900w/split")
    web.post("/api/appliances/load_900w/ignore")
    assert get()["load_900w"]["status"] == "ignored"
    web.post("/api/appliances/load_900w/restore")
    assert get()["load_900w"]["status"] == "known"
    start = web.get("/api/appliances/load_900w/runs").json()[0]["start"]
    assert web.post("/api/appliances/load_900w/verdict", json={"start": start, "verdict": "wrong"}).status_code == 200
    assert web.get("/api/appliances/load_900w/runs").json()[0]["verdict"] == "wrong"


def test_refuses_bad_requests(home):
    _, web, _ = home
    assert web.post("/api/appliances/nope/name", json={"name": "x"}).status_code == 404
    assert web.post("/api/appliances/heater/name", json={"name": "  "}).status_code == 400
    r = web.post("/api/appliances/heater/name", json={"name": "x"}, headers={"origin": "http://evil.example"})
    assert r.status_code == 403


def test_says_when_the_recorder_stopped(home):
    follower, web, now = home
    assert follower.step(now + 900) is None
    assert "recorder" in web.get("/api/status").json()["problem"]


def test_a_long_run_stays_one_run(home):
    """Longer than the model's window, followed across many updates."""
    follower, web, now = home
    db = sqlite3.connect(follower.frames)
    db.execute("DELETE FROM frame")
    db.executemany("INSERT INTO frame (t, w) VALUES (?,?)",
                   [(now - s, 2300.0 if s < 20000 else 300.0) for s in range(25000, -1, -1)])
    db.commit()
    db.close()
    for at in range(now - 6000, now + 1, 500):
        follower.step(at)
    runs = web.get("/api/appliances/heater/runs").json()
    assert len(runs) == 1 and abs(runs[0]["end"] - runs[0]["start"] - 19980) < 40


def test_history_rebuild_keeps_later_live_runs(home):
    follower, _, now = home
    follower.step(now)
    db = store.connect(follower.db_path)
    store.save_runs(db, "heater", [(now - 90000.0, now - 89000.0, 2000.0, .5)], until=now - 80000)
    db.commit()
    assert db.execute("SELECT count(*) FROM run WHERE appliance_id='heater'").fetchone()[0] == 2
    db.close()


def test_rebuild_while_the_app_has_the_charts_open(tmp_path, monkeypatch):
    from nilm.data import History

    monkeypatch.setattr(build, "TIMELINE", tmp_path)
    for level in (100, 200):
        build.save_timeline(History(1000, np.full(50, level, np.float32), None, {}, {}), np.zeros((1, 50)), ["a"])
        assert live.timeline()[1][0] == level


def add_load(frames, now, runs, one=1.0):
    """Add devices to the recording: (seconds ago from, to, watts), `one` = share on leg 1."""
    db = sqlite3.connect(frames)
    for a, b, w in runs:
        db.execute("UPDATE frame SET w = w + ?, leg1_w = leg1_w + ?, leg2_w = leg2_w + ? WHERE t >= ? AND t < ?",
                   (w, w * one, w * (1 - one), now - a, now - b))
    db.commit()
    db.close()


def test_unnamed_loads_light_up_while_they_are_on(home):
    follower, web, now = home
    db = store.connect(follower.db_path)
    store.save_runs(db, "load_900w", [(now - 90000.0 - i * 3000, now - 89000.0 - i * 3000, 900.0, .25) for i in range(9)])
    store.set_setting(db, "trust", {"load_900w": 0.9})
    db.commit()
    db.close()
    add_load(follower.frames, now, [(2500, 1900, 900), (300, -10, 900)])
    follower.model.estimate = lambda mains: np.stack([np.where(np.arange(len(mains)) >= len(mains) - 1200, 2000, 0),
                                                      np.zeros(len(mains))]).astype(np.float32)
    follower.step(now)
    a = {x["id"]: x for x in web.get("/api/appliances").json()}["load_900w"]
    assert a["seen"]["state"] == "on" and abs(a["seen"]["since"] - (now - 300)) < 5
    assert len(web.get("/api/appliances/load_900w/runs?limit=3").json()) == 3
    assert any(e["id"] == "load_900w" for e in web.get("/api/events").json())


def test_teaching_a_device_from_start_to_finish(home, monkeypatch, tmp_path):
    follower, web, now = home
    monkeypatch.setattr(app.teach, "LESSONS", tmp_path / "lessons")
    add_load(follower.frames, now, [(200, 170, 600), (170, 140, 1200), (100, 70, 600), (70, 40, 1200)])
    follower.step(now)
    post = lambda path, **body: web.post("/api/teach/" + path, json=body)
    assert post("start", name=" ").status_code == 400
    real = time.time
    monkeypatch.setattr(app.time, "time", lambda: real() - 240)
    post("start", name="Fan heater")
    monkeypatch.undo()
    monkeypatch.setattr(app.teach, "LESSONS", tmp_path / "lessons")
    monkeypatch.setattr(build, "TIMELINE", tmp_path / "none")
    state = post("finish").json()
    assert [round(x["watts"], -1) for x in state["levels"]] == [600, 1200] and state["uses"] == 2
    done = post("save", name="Fan heater", settings=[{"watts": state["levels"][0]["watts"], "label": "Low"},
                                                     {"watts": state["levels"][1]["watts"], "label": "High"}]).json()
    a = {x["id"]: x for x in web.get("/api/appliances").json()}[done["id"]]
    assert a["name"] == "Fan heater" and [x["label"] for x in a["settings"]] == ["Low", "High"]
    assert len(list((tmp_path / "lessons").glob("*.npz"))) == 1
    follower.step(now)  # followed from now on, and found in the last hours too
    assert len(web.get(f"/api/appliances/{done['id']}/runs").json()) == 2
    assert web.post(f"/api/appliances/{done['id']}/forget").status_code == 200
    assert done["id"] not in {x["id"] for x in web.get("/api/appliances").json()}
    assert not web.get("/api/teach").json()["active"]


def test_summary_and_price(home):
    follower, web, now = home
    follower.step(now)
    assert web.get("/api/summary").json()["week"]["kwh"] > 0.2
    assert web.post("/api/price", json={"price": 0.18}).status_code == 200
    assert web.get("/api/summary").json()["price"] == 0.18
    assert web.post("/api/price", json={"price": -1}).status_code == 400
    assert len(web.get("/api/meter?seconds=60").json()["watts"]) == 60


def test_model_health(home):
    follower, web, now = home
    d = web.get("/api/model").json()
    assert d["trained"] and not d["late"] and d["next"] == {"check": 0, "retrain": 0}
    db = store.connect(follower.db_path)
    store.set_setting(db, "upkeep", {"check": {"at": now, "state": "good", "worse": []}})
    store.set_setting(db, "update", {"at": now, "good": now - 4 * 86400, "failed": "Downloading new days"})
    db.commit()
    d = web.get("/api/model").json()
    assert d["check"]["state"] == "good" and d["late"] and d["next"]["check"] == now + 7 * 86400
    assert set(web.get("/api/summary").json()) == {"today", "week", "month", "price"}
