"""Try the app without a meter: a simulated home, live.

    uv run python -m nilm.demo            # http://localhost:8766

Invents two weeks of power for a made-up home, looks for loads in it and then
follows it second by second. Nothing here comes from a real home, no trained
model is used, and your own data and Home Assistant are left alone. It is also
the shortest example of an adapter: see fill() and play().
"""
import argparse
import os
import shutil
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "demo"
if __name__ == "__main__":  # before anything below looks for your own files
    os.environ["NILM_DATA"], os.environ["NILM_HOUSE"] = str(FOLDER), str(FOLDER / "house.toml")

import numpy as np  # noqa: E402

from . import source  # noqa: E402
from .data import DAY  # noqa: E402

# name: watts, half of the supply (0, 1, or 2 for both), minutes per run, runs a day,
# local hours it is used, start-up surge
LOADS = {
    "Water heater": (4500, 2, (6, 28), 4, (6, 23), 1.0),
    "Kettle": (1500, 1, (2, 4), 4, (7, 21), 1.0),
    "Microwave": (1150, 0, (1, 4), 5, (7, 21), 1.0),
    "Space heater": (750, 1, (20, 70), 3, (17, 24), 1.0),
    "Oven": (2900, 2, (0.6, 1.2), 1, (17, 20), 1.0),
    "Well pump": (620, 0, (1, 2.5), 9, (6, 23), 2.1),
}
KNOWN = ("Water heater", "Space heater", "Oven", "Well pump")  # already named when the demo opens; the rest is up to you


def home(start, days, seed=4):
    """Watts on each half of the supply, (2, seconds), for a made-up home."""
    rng = np.random.default_rng(seed)
    n = days * DAY
    legs = np.stack([rng.normal(0, 3, n), rng.normal(0, 3, n)]).astype(np.float32)
    legs += np.array([[95], [130]], np.float32)
    clock = lambda t: time.localtime(start + t).tm_hour

    def run(a, b, watts, side, surge=1.0):
        a, b = max(int(a), 0), min(int(b), n)
        for leg in (0, 1) if side == 2 else (side,):
            legs[leg, a:b] += watts / (2 if side == 2 else 1)
            legs[leg, a : a + 2] += (surge - 1) * watts

    t = 300.0
    while t < n:  # the fridge runs day and night
        on = rng.uniform(13, 18) * 60
        run(t, t + on, 135 + rng.normal(0, 2), 0, 3.0)
        t += on + rng.uniform(24, 36) * 60
    for name, (watts, side, minutes, per_day, hours, surge) in LOADS.items():
        for day in range(days):
            for _ in range(rng.poisson(per_day)):
                t = day * DAY + rng.uniform(0, DAY)
                if not hours[0] <= clock(t) < hours[1]:
                    t = day * DAY + (t + DAY / 2) % DAY
                if not hours[0] <= clock(t) < hours[1]:
                    continue
                for k in range(int(rng.integers(12, 30)) if name == "Oven" else 1):  # an oven pulses
                    begin = t + k * 130
                    run(begin, begin + rng.uniform(*minutes) * 60, watts * (1 + rng.normal(0, 0.004)), side, surge)
    return legs


def fill(start, legs, now, folder=None, live=None):
    """Write history and the last hours of live readings, as an adapter would."""
    folder, live = folder or FOLDER / "hist", live or FOLDER / "live.db"
    mains = legs.sum(0)
    for a in range(0, int(now - start) - DAY + 1, DAY):
        source.save_day(start + a, mains[a : a + DAY], folder=folder)
    source.save_names({}, folder)
    db = source.open_live(live)
    n = int(now - start)
    db.executemany("INSERT OR REPLACE INTO frame (t, w, leg1_w, leg2_w) VALUES (?,?,?,?)",
                   [(float(start + i), float(mains[i]), float(legs[0, i]), float(legs[1, i]))
                    for i in range(max(0, n - 26 * 3600), n)])
    db.commit()
    return db


def play(db, start, legs, stop):
    """Go on in real time, one reading a second."""
    while not stop.is_set() and (i := int(time.time() - start)) < legs.shape[1]:
        source.add(db, time.time(), float(legs[:, i].sum()), float(legs[0, i]), float(legs[1, i]))
        db.commit()
        stop.wait(1 - time.time() % 1)


def prepare(days=14, now=None):
    """(database, start, legs) of a fresh demo home, with its loads already looked for."""
    from . import build, store

    shutil.rmtree(FOLDER, ignore_errors=True)
    now = int(now or time.time())
    start = now // 3600 * 3600 - days * DAY  # so that history ends just before live power begins
    legs = home(start, days + 2)
    soon = now - start  # something to watch while you look around
    for wait, seconds, name in ((-600, 10800, "Space heater"), (45, 150, "Kettle"), (100, 200, "Well pump"), (260, 180, "Microwave"), (420, 900, "Water heater")):
        watts, side, *_ = LOADS[name]
        for leg in (0, 1) if side == 2 else (side,):
            legs[leg, soon + wait : soon + wait + seconds] += watts / (2 if side == 2 else 1)
    db = fill(start, legs, now)
    mine = store.connect(store.DB)
    for name in KNOWN:
        watts, side, minutes, *_ = LOADS[name]
        store.save_appliance(mine, store.slug(name), name, "you", "known", "taught", watts=watts)
        half = [watts / 2, watts / 2] if side == 2 else [watts * (side == 0), watts * (side == 1)]
        store.save_signature(mine, store.slug(name), [{"watts": watts, "legs": half, "label": "On"}],
                             minutes=minutes)
    store.set_setting(mine, "price", 0.17)
    mine.commit()
    mine.close()
    build.build(None)
    return db, start, legs


def main():
    import uvicorn

    from . import app, live

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    db, start, legs = prepare()
    stop = threading.Event()
    threading.Thread(target=play, args=(db, start, legs, stop), daemon=True).start()
    print(f"A made-up home is running at http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        uvicorn.run(app.create(follower=live.Live(None, frames=FOLDER / "live.db")), port=a.port, log_level="warning")
    finally:
        stop.set()


if __name__ == "__main__":
    main()
