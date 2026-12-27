"""The database behind the app: appliances, their runs, and what you told us.

Three tables, meant to be easy to read from anywhere (Home Assistant's SQL
sensor, Grafana, a notebook):

    appliance  one row per appliance, known or still unnamed
    run        each time it was on
    answer     every naming or correction you made, never overwritten
"""
import json
import re
import sqlite3
import time
from pathlib import Path

from .data import DATA

DB = DATA / "nilm.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS appliance (
    id TEXT PRIMARY KEY,          -- stable; safe to use as a Home Assistant id
    name TEXT NOT NULL,           -- what to show; yours if you gave one
    named_by TEXT NOT NULL,       -- 'you', 'sense' or 'guess'
    status TEXT NOT NULL,         -- 'known', 'suggested', 'ignored', 'merged'
    source TEXT NOT NULL,         -- 'model', 'group' (found by discovery) or 'taught'
    merged_into TEXT,
    watts REAL, minutes REAL, per_day REAL, kwh_day REAL,
    by_hour TEXT,                 -- JSON: share of runs per local hour
    suggestions TEXT,             -- JSON: [{name, score, why}]
    accuracy TEXT,                -- JSON: test scores, for model appliances
    updated REAL
);
CREATE TABLE IF NOT EXISTS run (
    appliance_id TEXT NOT NULL, start REAL NOT NULL, end REAL NOT NULL,
    watts REAL, kwh REAL,
    verdict TEXT,                 -- NULL, 'right' or 'wrong', set by you
    PRIMARY KEY (appliance_id, start)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS run_time ON run (start);
CREATE TABLE IF NOT EXISTS answer (
    at REAL NOT NULL, appliance_id TEXT NOT NULL,
    action TEXT NOT NULL,         -- name, ignore, restore, merge, verdict
    detail TEXT
);
CREATE TABLE IF NOT EXISTS live (    -- newest estimate; kwh only ever grows
    appliance_id TEXT PRIMARY KEY, at REAL, watts REAL, is_on INTEGER, kwh REAL,
    counted REAL  -- energy up to this moment is in kwh
);
CREATE TABLE IF NOT EXISTS usage (  -- kWh per appliance per hour
    appliance_id TEXT, hour REAL, kwh REAL, PRIMARY KEY (appliance_id, hour)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS signature (  -- what a device you taught looks like
    appliance_id TEXT PRIMARY KEY,
    levels TEXT NOT NULL,         -- JSON: [{watts, legs: [leg 1, leg 2], label}]
    spread REAL, short REAL, long REAL,  -- usual minutes, once known
    trust REAL,                   -- 0 to 1; low when many things look like it
    made REAL
);
CREATE TABLE IF NOT EXISTS setting (key TEXT PRIMARY KEY, value TEXT);
"""
HOME = "_home"  # whole-home energy in the usage table
JSON = ("by_hour", "suggestions", "accuracy")


def connect(path=DB):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    return db


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "appliance"


def read(row):
    out = dict(row)
    for key in JSON:
        if key in out:
            out[key] = json.loads(out[key]) if out[key] else None
    return out


def save_appliance(db, id, name, named_by, status, source, **facts):
    """Add or refresh an appliance. A name, merge or ignore you chose is kept."""
    row = {k: json.dumps(v) if k in JSON else v for k, v in facts.items()}
    old = db.execute("SELECT named_by, status FROM appliance WHERE id = ?", (id,)).fetchone()
    if old is None:
        row |= {"id": id, "name": name, "named_by": named_by, "status": status, "source": source}
        row["updated"] = time.time()
        db.execute(f"INSERT INTO appliance ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                   list(row.values()))
        return
    if old["named_by"] != "you":
        row["name"], row["named_by"] = name, named_by
    if old["status"] in ("known", "suggested") and old["named_by"] != "you":
        row["status"] = status
    row["updated"] = time.time()
    db.execute(f"UPDATE appliance SET {','.join(k + '=?' for k in row)} WHERE id = ?",
               [*row.values(), id])


def save_runs(db, id, rows, since=0.0, until=1e12):
    """Replace the runs that start between two times, keeping your verdicts."""
    verdicts = {r["start"]: r["verdict"] for r in db.execute(
        "SELECT start, verdict FROM run WHERE appliance_id = ? AND verdict IS NOT NULL", (id,))}
    db.execute("DELETE FROM run WHERE appliance_id = ? AND start >= ? AND start < ?", (id, since, until))

    def verdict(start):  # the same run may shift by a few seconds when re-detected
        near = min(verdicts, key=lambda s: abs(s - start), default=None)
        return verdicts[near] if near is not None and abs(near - start) < 60 else None

    db.executemany("INSERT OR REPLACE INTO run VALUES (?,?,?,?,?,?)",
                   [(id, s, e, w, k, verdict(s)) for s, e, w, k in rows])


def _log(db, id, action, detail=""):
    db.execute("INSERT INTO answer VALUES (?,?,?,?)", (time.time(), id, action, detail))


def get(db, id):
    row = db.execute("SELECT * FROM appliance WHERE id = ?", (id,)).fetchone()
    if row is None:
        raise KeyError(id)
    return read(row)


def set_name(db, id, name):
    name = name.strip()
    if not name:
        raise ValueError("A name cannot be empty")
    get(db, id)
    db.execute("UPDATE appliance SET name=?, named_by='you', status='known', updated=? WHERE id=?",
               (name[:80], time.time(), id))
    _log(db, id, "name", name)


def set_ignored(db, id, ignored):
    was = get(db, id)
    back = "known" if was["named_by"] == "you" or was["source"] == "model" else "suggested"
    db.execute("UPDATE appliance SET status=?, updated=? WHERE id=?",
               ("ignored" if ignored else back, time.time(), id))
    _log(db, id, "ignore" if ignored else "restore")


def merge(db, id, into):
    """Say two entries are one appliance. Undo with split()."""
    if id == into:
        raise ValueError("An appliance cannot be merged into itself")
    get(db, id)
    if get(db, into)["status"] == "merged":
        raise ValueError("That appliance is itself merged into another")
    db.execute("UPDATE appliance SET merged_into=? WHERE merged_into=?", (into, id))
    db.execute("UPDATE appliance SET status='merged', merged_into=?, updated=? WHERE id=?",
               (into, time.time(), id))
    _log(db, id, "merge", into)


def split(db, id):
    was = get(db, id)
    back = "known" if was["named_by"] == "you" or was["source"] == "model" else "suggested"
    db.execute("UPDATE appliance SET status=?, merged_into=NULL WHERE id=?", (back, id))
    _log(db, id, "split")


def set_verdict(db, id, start, verdict):
    if verdict not in (None, "right", "wrong"):
        raise ValueError("verdict must be right, wrong or null")
    run = db.execute("SELECT start, end, watts FROM run WHERE appliance_id=? AND abs(start - ?) < 1", (id, start)).fetchone()
    if not run:
        raise KeyError(id)
    db.execute("UPDATE run SET verdict=? WHERE appliance_id=? AND start=?", (verdict, id, run["start"]))
    # All of it, because a later model may not find this run again.
    _log(db, id, "verdict", json.dumps(dict(run) | {"verdict": verdict}))


def marks(db):
    """Every run you called right or wrong, by your latest word: [{id, start, end, watts, verdict}]."""
    out = []
    for r in db.execute("SELECT appliance_id, detail FROM answer WHERE action = 'verdict' ORDER BY at"):
        m = {"id": r["appliance_id"]} | json.loads(r["detail"])
        if "end" not in m:
            continue
        out = [o for o in out if o["id"] != m["id"] or min(o["end"], m["end"]) - max(o["start"], m["start"])
               < 0.5 * min(o["end"] - o["start"], m["end"] - m["start"])]
        out += [m] if m["verdict"] else []
    return out


def save_signature(db, id, levels, spread=0.03, minutes=None, trust=1.0):
    short, long = minutes or (None, None)
    db.execute("INSERT OR REPLACE INTO signature VALUES (?,?,?,?,?,?,?)",
               (id, json.dumps(levels), spread, short, long, trust, time.time()))


def signatures(db):
    """{appliance id: Signature} for every device you taught."""
    from .track import Signature

    out = {}
    for r in db.execute("SELECT * FROM signature"):
        levels = sorted(json.loads(r["levels"]), key=lambda x: x["watts"])
        legs = [x["legs"] for x in levels] if all(x.get("legs") for x in levels) else None
        out[r["appliance_id"]] = Signature(r["appliance_id"], [x["watts"] for x in levels], legs, r["spread"],
                                           (r["short"], r["long"]) if r["short"] else None, r["trust"])
    return out


def forget(db, id):
    """Remove a taught device and everything found with it."""
    if get(db, id)["source"] != "taught":
        raise ValueError("Only a device you taught can be forgotten; ignore this one instead")
    db.execute("UPDATE appliance SET status=CASE WHEN named_by='you' THEN 'known' ELSE 'suggested' END,"
               " merged_into=NULL WHERE merged_into=?", (id,))
    for table, key in (("run", "appliance_id"), ("usage", "appliance_id"), ("live", "appliance_id"),
                       ("signature", "appliance_id"), ("appliance", "id")):
        db.execute(f"DELETE FROM {table} WHERE {key} = ?", (id,))
    _log(db, id, "forget")


def settings(db):
    return {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT * FROM setting")}


def set_setting(db, key, value):
    db.execute("INSERT OR REPLACE INTO setting VALUES (?,?)", (key, json.dumps(value)))
