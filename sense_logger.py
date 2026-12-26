# /// script
# requires-python = ">=3.11"
# dependencies = ["sense-energy==0.15.2", "pandas>=2.2", "pyarrow"]
# ///
"""Log a Sense monitor's realtime stream to SQLite, for NILM training.

    uv run sense_logger.py login     # once: email, password, MFA code if enabled
    uv run sense_logger.py record    # leave running
    uv run sense_logger.py stats     # real sample rate, gaps, devices seen
    uv run sense_logger.py export out.parquet --step 6

The data comes from Sense's unofficial cloud API; the monitor has no usable
local one. Your password is never stored, only the session tokens Sense returns.
"""
import argparse
import asyncio
import getpass
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

import aiohttp
from sense_energy import (
    ASyncSenseable,
    SenseAuthenticationException,
    SenseMFARequiredException,
)

HOME = Path.home() / ".sense-nilm"
AUTH = HOME / "auth.json"
DB = HOME / "sense.db"

COMMIT_EVERY = 5  # seconds
MIN_DEVICE_CHANGE = 0.5  # watts; smaller wobbles are not stored
HEALTHY_AFTER = 60  # seconds connected before the retry delay resets
MAX_BACKOFF = 300
MAX_GAP = 30  # seconds; longer holes in the mains stay empty on export

SCHEMA = """
CREATE TABLE IF NOT EXISTS frame (
    t REAL PRIMARY KEY,           -- unix time received
    epoch REAL,                   -- monitor's own timestamp, if sent
    w REAL, leg1_w REAL, leg2_w REAL,
    leg1_v REAL, leg2_v REAL,
    hz REAL, solar_w REAL
) WITHOUT ROWID;
-- Sense's per-device estimate (or smart plug reading), stored on change only.
CREATE TABLE IF NOT EXISTS device_w (
    device_id TEXT, t REAL, w REAL, PRIMARY KEY (device_id, t)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS device (id TEXT PRIMARY KEY, name TEXT, info TEXT);
-- Power steps Sense detected itself, exactly as sent (JSON list).
CREATE TABLE IF NOT EXISTS delta (t REAL PRIMARY KEY, frame INTEGER, steps TEXT) WITHOUT ROWID;
-- One untouched payload per connection, to see every field Sense sends.
CREATE TABLE IF NOT EXISTS raw_sample (t REAL, payload TEXT);
"""


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def open_db(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    return db


def save_auth(api):
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = AUTH.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "access_token": api.sense_access_token,
                "refresh_token": api.refresh_token,
                "user_id": api.sense_user_id,
                "device_id": api.device_id,
                "monitor_id": api.sense_monitor_id,
            }
        )
    )
    tmp.replace(AUTH)


def load_auth(api):
    if not AUTH.exists():
        sys.exit("Not logged in. Run: uv run sense_logger.py login")
    a = json.loads(AUTH.read_text())
    api.load_auth(a["access_token"], a["user_id"], a["device_id"], a["refresh_token"])
    api.set_monitor_id(a["monitor_id"])


async def refresh_session(api):
    """Renew the login, or adopt one another of our programs already renewed."""
    used = api.sense_access_token
    load_auth(api)
    if api.sense_access_token == used:
        await api.renew_auth()
        save_auth(api)


class Recorder:
    """Writes realtime payloads to the database."""

    def __init__(self, db):
        self.db = db
        self.frames = 0
        self.want_sample = True
        self.last_commit = 0.0
        self.last_t = 0.0
        self.names = dict(db.execute("SELECT id, name FROM device"))
        # Resume from stored state, so a device that switched off while we were
        # not running still gets its 0 W row.
        self.last_w = dict(
            db.execute(
                "SELECT device_id, w FROM device_w d WHERE t ="
                " (SELECT max(t) FROM device_w WHERE device_id = d.device_id)"
            )
        )

    def on_payload(self, p):
        if p.get("w") is None:
            return
        now = time.time()
        if 0 <= self.last_t - now < 1:  # burst within one tick of the Windows clock
            now = self.last_t + 0.001
        self.last_t = now
        legs = list(p.get("channels") or []) + [None, None]
        volts = list(p.get("voltage") or []) + [None, None]
        self.db.execute(
            "INSERT OR REPLACE INTO frame VALUES (?,?,?,?,?,?,?,?,?)",
            (now, p.get("epoch"), p["w"], legs[0], legs[1], volts[0], volts[1],
             p.get("hz"), p.get("solar_w")),
        )
        if p.get("deltas"):
            self.db.execute(
                "INSERT OR REPLACE INTO delta VALUES (?,?,?)",
                (now, p.get("frame"), json.dumps(p["deltas"])),
            )
        if self.want_sample:
            self.db.execute(
                "INSERT INTO raw_sample VALUES (?,?)", (now, json.dumps(p, default=str))
            )
            self.want_sample = False
        if p.get("devices") is not None:
            self.on_devices(now, p["devices"])
        self.frames += 1
        if now - self.last_commit >= COMMIT_EVERY:
            self.db.commit()
            self.last_commit = now

    def on_devices(self, now, devices):
        seen = {}
        for d in devices:
            seen[d["id"]] = float(d.get("w") or 0)
            if self.names.get(d["id"]) != d.get("name"):
                self.names[d["id"]] = d.get("name")
                self.db.execute(
                    "INSERT OR REPLACE INTO device VALUES (?,?,?)",
                    (d["id"], d.get("name"), json.dumps(d, default=str)),
                )
        for id, old in self.last_w.items():  # no longer listed means off
            if id not in seen and old != 0:
                seen[id] = 0.0
        for id, w in seen.items():
            old = self.last_w.get(id)
            if old is None or abs(w - old) >= MIN_DEVICE_CHANGE or (w == 0) != (old == 0):
                self.db.execute(
                    "INSERT OR REPLACE INTO device_w VALUES (?,?,?)", (id, now, w)
                )
                self.last_w[id] = w


def looks_like_auth(exc):
    status = getattr(getattr(exc, "response", None), "status_code", None)
    text = str(exc).lower()
    return (
        isinstance(exc, SenseAuthenticationException)
        or status in (401, 403)
        or "authoriz" in text
        or "token" in text
    )


async def record(db_path, seconds=None):
    db = open_db(db_path)
    newest = db.execute("SELECT max(t) FROM frame").fetchone()[0]
    if newest and time.time() - newest < 10:
        sys.exit("Another recorder is already writing to this database.")
    rec = Recorder(db)
    try:
        async with aiohttp.ClientSession() as session:
            api = ASyncSenseable(client_session=session)
            load_auth(api)
            log(f"recording to {db_path}  (Ctrl+C to stop)")
            loop = stream_forever(api, rec)
            await (asyncio.wait_for(loop, seconds) if seconds else loop)
    except TimeoutError:
        pass
    finally:
        db.commit()
        db.close()
        log(f"stopped after {rec.frames} frames")


async def stream_forever(api, rec):
    backoff, refused = 1, 0
    while True:
        started, before = time.monotonic(), rec.frames
        rec.want_sample = True
        try:
            await api.async_realtime_stream(rec.on_payload)
        except sqlite3.Error:
            raise  # a storage failure must not look like a network blip
        except Exception as exc:
            rec.db.commit()
            log(f"stream ended after {rec.frames - before} frames: {type(exc).__name__}: {exc}")
            if looks_like_auth(exc):
                try:
                    await refresh_session(api)
                    refused = 0
                    log("session renewed")
                except SenseAuthenticationException as err:
                    # The library reports server errors this way too; only a 4xx
                    # is Sense actually refusing us.
                    refused += "Code: 4" in str(err)
                    log(f"renewal failed: {err}")
                    if refused >= 3:
                        sys.exit("Sense refused the saved session. Run login again.")
                except Exception as err:
                    log(f"renewal failed: {type(err).__name__}: {err}")
        if time.monotonic() - started >= HEALTHY_AFTER:
            backoff = 1
        await asyncio.sleep(backoff + random.random())
        backoff = min(backoff * 2, MAX_BACKOFF)


async def login():
    email = input("Sense email: ").strip()
    password = getpass.getpass("Sense password (hidden): ")
    async with aiohttp.ClientSession() as session:
        api = ASyncSenseable(client_session=session)
        try:
            try:
                await api.authenticate(email, password)
            except SenseMFARequiredException:
                await api.validate_mfa(input("Authenticator code: ").strip())
        except SenseAuthenticationException as err:
            sys.exit(f"Login failed: {err}")
        save_auth(api)
        print(f"Logged in. {len(api.devices)} devices known to Sense:")
        for d in sorted(api.devices, key=lambda d: d.name):
            print("  ", d.name)
        print(f"Session saved to {AUTH}")


def stats(db_path):
    import pandas as pd

    db = open_db(db_path)
    f = pd.read_sql("SELECT * FROM frame ORDER BY t", db)
    if len(f) < 2:
        sys.exit("Not enough data yet.")
    dt = f.t.diff().dropna()
    gaps = dt[dt > MAX_GAP]
    hours = (f.t.iloc[-1] - f.t.iloc[0]) / 3600
    print(f"{len(f):,} frames over {hours:.2f} h")
    print(f"interval: median {dt.median():.2f} s, 95th percentile {dt.quantile(.95):.2f} s")
    print(f"gaps over {MAX_GAP} s: {len(gaps)}, {gaps.sum() / 60:.1f} min in total")
    print(f"mains: min {f.w.min():.0f} W, median {f.w.median():.0f} W, max {f.w.max():.0f} W")
    print("per-leg watts:", "yes" if f.leg1_w.notna().any() else "not sent")
    print("\ndevices (changes, peak W):")
    for name, n, peak in db.execute(
        "SELECT coalesce(name, id), count(*), max(w) FROM device_w"
        " LEFT JOIN device ON id = device_id GROUP BY device_id ORDER BY 2 DESC"
    ):
        print(f"  {name:<32} {n:>8,} {peak:>8.0f}")


def to_grid(db, step):
    """Mains and devices on one even time grid; long gaps stay NaN."""
    import pandas as pd

    f = pd.read_sql("SELECT * FROM frame ORDER BY t", db)
    if f.empty:
        sys.exit("No data yet.")
    names, columns = dict(db.execute("SELECT id, name FROM device")), {}
    for id, g in pd.read_sql("SELECT * FROM device_w ORDER BY t", db).groupby("device_id"):
        label = f"dev:{names.get(id) or id}"
        if label in columns:  # Sense allows two devices with one name
            label += f" ({id})"
        at = g.t.searchsorted(f.t, side="right") - 1
        # Before a device's first row it had not been seen, so 0 W.
        columns[label] = pd.Series(g.w.to_numpy()[at.clip(0)]).where(at >= 0, 0.0)
    f = pd.concat([f, pd.DataFrame(columns, index=f.index)], axis=1)
    f.index = pd.to_datetime(f.pop("t"), unit="s", utc=True).rename("time")
    out = f.drop(columns="epoch").resample(f"{step}s").mean()

    # Fill a hole only when all of it is short; a plain ffill(limit=n) would
    # invent data at the start of every long one.
    empty = out.w.isna()
    length = empty.groupby((~empty).cumsum()).transform("sum") * step
    return out.ffill().where(~(empty & (length > MAX_GAP)))


def export(db_path, out, step):
    grid = to_grid(open_db(db_path), step)
    grid.to_csv(out) if out.endswith(".csv") else grid.to_parquet(out)
    print(f"{len(grid):,} rows x {grid.shape[1]} columns -> {out}"
          f"  ({grid.w.isna().mean():.1%} empty)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(DB))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("login")
    r = sub.add_parser("record")
    r.add_argument("--seconds", type=float, help="stop after this long")
    sub.add_parser("stats")
    e = sub.add_parser("export")
    e.add_argument("out")
    e.add_argument("--step", type=int, default=6, help="grid in seconds")
    a = ap.parse_args()
    try:
        if a.cmd == "login":
            asyncio.run(login())
        elif a.cmd == "record":
            asyncio.run(record(a.db, a.seconds))
        elif a.cmd == "stats":
            stats(a.db)
        else:
            export(a.db, a.out, a.step)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
