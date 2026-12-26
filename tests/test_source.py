import json
import time

import numpy as np
import pytest

from nilm import data, demo, house, live, setup, source, store


def test_an_adapter_is_told_what_is_wrong(tmp_path):
    path, hist = tmp_path / "live.db", tmp_path / "hist"
    assert len(source.problems(path, hist)) == 2
    db, now = source.open_live(path), 1_800_000_000
    for i in range(100):
        source.add(db, now - 500 + 5 * i, 300)
    db.commit()
    source.save_day(now // 86400 * 86400, np.zeros(86400), folder=hist)
    source.save_names({}, hist)
    slow, no_legs = source.problems(path, hist, now)
    assert "every 5.0 s" in slow and "leg1_w" in no_legs
    for i in range(500):
        source.add(db, now - 500 + i, 300, 100, 200)
    db.execute("DELETE FROM frame WHERE leg1_w IS NULL")
    db.commit()
    assert source.problems(path, hist, now) == []


def test_a_saved_day_reads_back(tmp_path):
    w = np.full(86400, 500.0)
    w[1000:1010] = np.nan
    source.save_day(1_800_000_000 // 86400 * 86400, w, {"a": w / 2}, tmp_path)
    source.save_names({"a": "Kettle"}, tmp_path)
    h = data.load(folder=tmp_path)
    assert h.names == {"a": "Kettle"} and h.mains[5] == 500 and np.isnan(h.mains[1005]) and h.devices["a"][5] == 250
    with pytest.raises(ValueError):
        source.save_day(1_800_000_001, w, folder=tmp_path)


def test_the_app_works_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "FOLDER", tmp_path / "demo")
    monkeypatch.setattr(data.load, "__defaults__", (None, None, tmp_path / "demo" / "hist"))
    now = time.time()
    db, start, legs = demo.prepare(days=6, now=now)
    mine = store.connect(store.DB)
    found = {r["id"]: r["watts"] for r in mine.execute("SELECT id, watts FROM appliance WHERE source = 'group'")}
    assert any(abs(w - 135) < 5 for w in found.values()) and any(abs(w - 1500) < 30 for w in found.values())
    runs = mine.execute("SELECT count(*) FROM run WHERE appliance_id = 'water_heater'").fetchone()[0]
    assert runs > 8
    i = int(now - start)
    for k in range(200):  # the kettle that starts 45 s after opening
        source.add(db, start + i + k, float(legs[:, i + k].sum()), float(legs[0, i + k]), float(legs[1, i + k]))
    db.commit()
    follower = live.Live(None, frames=tmp_path / "demo" / "live.db")
    assert follower.step(now + 120) == {} and follower.error is None
    kettle = next(id for id, w in found.items() if abs(w - 1500) < 30)
    assert kettle in follower.seen
    db.close()


def test_house_file(tmp_path):
    path = tmp_path / "house.toml"
    assert house.load(path) == {}
    path.write_text('[kettle]\nwatts = 1500\n')
    assert house.load(path)["kettle"].name == "Kettle"
    path.write_text('[kettle]\nwats = 1500\n')
    with pytest.raises(ValueError, match="wats"):
        house.load(path)
    assert house.load(data.ROOT / "house.example.toml")


def test_setup_measures_the_real_power():
    n, rng = 5 * 86400, np.random.default_rng(0)
    mains, said = 300 + rng.normal(0, 5, n), np.zeros(n)
    for t in range(3000, n - 3000, 9000):
        mains[t : t + 1200] += 4500
        said[t : t + 1200] = 2250  # half, as Sense reports 240 V loads
    h = data.History(0, mains.astype(np.float32), mains * 0, {"x": said.astype(np.float32)}, {"x": "Tank"})
    fields, _ = setup.describe(h, "x")
    assert abs(fields["watts"] - 4500) <= 20 and fields["double"]


def test_no_notebook_is_committed_with_its_outputs():
    """They would show the author's home. Git strips them, see tools/strip_notebook.py."""
    import subprocess

    names = subprocess.run(["git", "ls-files", "notebooks/*.ipynb"], cwd=data.ROOT, capture_output=True, text=True)
    for name in names.stdout.split():
        text = subprocess.run(["git", "show", f":{name}"], cwd=data.ROOT, capture_output=True, encoding="utf-8").stdout
        assert not any(c.get("outputs") for c in json.loads(text)["cells"]), name
