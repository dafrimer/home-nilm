"""What any power meter has to deliver, and a check that it does.

    uv run python -m nilm.source             # check what is in data/ now

An adapter is a program that writes two things; the rest of the project never
talks to a meter. docs/adapters.md describes both and sense_logger.py with
sense_history.py is the first adapter. nilm/demo.py, a simulated home, is the
shortest example.
"""
import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from .data import DAY, HIST, NO_DATA

LIVE = Path.home() / ".sense-nilm" / "sense.db"  # where the Sense adapter records
FRAME = """CREATE TABLE IF NOT EXISTS frame (
    t REAL PRIMARY KEY,           -- unix time received
    epoch REAL,                   -- monitor's own timestamp, if sent
    w REAL, leg1_w REAL, leg2_w REAL,
    leg1_v REAL, leg2_v REAL,
    hz REAL, solar_w REAL
) WITHOUT ROWID;"""


def open_live(path):
    """The database an adapter adds live readings to."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")  # lets the app read while you write
    db.execute(FRAME)
    return db


def add(db, t, w, leg1=None, leg2=None):
    """Store one reading: what the home uses, and each half of a 240 V supply if known."""
    db.execute("INSERT OR REPLACE INTO frame (t, w, leg1_w, leg2_w) VALUES (?,?,?,?)", (t, w, leg1, leg2))


def _pairs(watts):
    """Per-second watts as the [lowest, highest] columns history files hold."""
    w = np.asarray(watts, np.float64)
    if w.ndim == 1:
        w = np.stack([w, w], 1)
    return np.where(np.isfinite(w), np.clip(np.nan_to_num(w), -32767, 32767).round(), NO_DATA).astype(np.int16)


def save_day(start, mains, devices=None, folder=HIST):
    """Write one day of history: 86,400 seconds from `start`, which must be on the hour.

    mains: watts per second, or (seconds, 2) with the lowest and highest; NaN where
    unknown. devices: {id: the same}, for a meter with an opinion of its own.
    """
    if start % 3600 or len(mains) != DAY:
        raise ValueError("A day starts on the hour and has 86,400 seconds")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%Y-%m-%d', time.gmtime(start))}.npz"
    fresh = path.with_suffix(".tmp.npz")
    np.savez_compressed(fresh, start=int(start), mains=_pairs(mains),
                        **{f"dev_{id}": _pairs(w) for id, w in (devices or {}).items()})
    fresh.replace(path)


def save_names(names, folder=HIST):
    """What the meter calls its devices: {id: name}, {} when it has none."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "devices.json").write_text(json.dumps([{"id": i, "name": n} for i, n in names.items()], indent=1))


def problems(live=LIVE, folder=HIST, now=None):
    """Everything that would stop the app from using this meter, in plain words."""
    out, now = [], now or time.time()
    if not Path(live).exists():
        out.append(f"live: {live} does not exist")
    else:
        db = sqlite3.connect(f"{Path(live).resolve().as_uri()}?mode=ro", uri=True, timeout=10)
        try:
            rows = np.array(db.execute("SELECT t, w, leg1_w IS NOT NULL AND leg2_w IS NOT NULL FROM frame"
                                       " WHERE t > ? ORDER BY t", (now - 600,)).fetchall(), float).reshape(-1, 3)
            if len(rows) < 10:
                out.append("live: fewer than 10 readings in the last 10 minutes")
            else:
                if (gap := float(np.median(np.diff(rows[:, 0])))) > 1.5:
                    out.append(f"live: a reading every {gap:.1f} s; the app needs one a second")
                if not rows[:, 2].all():
                    out.append("live: no leg1_w and leg2_w; the app works, but devices cannot be taught")
        except sqlite3.OperationalError as err:
            out.append(f"live: {err}")
        finally:
            db.close()
    files = sorted(folder.glob("20??-??-??.npz"))
    if not files:
        out.append(f"history: no days in {folder}; loads cannot be found or a model trained without it")
    elif not (folder / "devices.json").exists():
        out.append("history: devices.json is missing (see source.save_names)")
    starts = set()
    for f in files:
        with np.load(f) as z:
            if "mains" not in z or z["mains"].shape[0] != DAY or z["mains"].dtype != np.int16:
                out.append(f"history: {f.name} needs 'mains' as int16 with 86,400 rows")
                continue
            starts.add(int(z["start"]) % DAY)
            if int(z["start"]) % 3600:
                out.append(f"history: {f.name} does not start on the hour")
    if len(starts) > 1:
        out.append("history: every day must start at the same UTC hour")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", default=LIVE, type=Path)
    found = problems(ap.parse_args().live)
    print("\n".join(found) or "Live readings and history both look right.")
