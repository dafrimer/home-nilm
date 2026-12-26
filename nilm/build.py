"""Apply a trained model to all history and fill the app's database.

    uv run python -m nilm.build --model v1

Without a trained model it still finds loads that switch cleanly on and off.
Safe to run again after retraining: names, merges and verdicts you gave stay.
"""
import argparse
import json
import time

import numpy as np

from . import data, detect, house, labels, store, track
from .model import Model, NoModel
from .train import APPLIANCES

TIMELINE = data.DATA / "timeline"


def tidy(est, on_watts, key=""):
    """On/off runs from estimated watts: brief pauses bridged, blips dropped."""
    gap, shortest = house.get(key).pause, house.get(key).shortest
    spans = data.runs(est > on_watts)
    out = []
    for a, b in spans:
        if out and a - out[-1][1] <= gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a >= shortest]


def run_rows(est, spans, start):
    return [(float(start + a), float(start + b), float(est[a:b].mean()),
             float(est[a:b].sum() / 3.6e6)) for a, b in spans]


def _middle(values, weights):
    """Median that counts long runs for more."""
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return values[order][np.searchsorted(total, total[-1] / 2)]


def profile(spans, est, start, days):
    """Facts shown about an appliance, in the shape detect.suggest() wants."""
    seconds = np.array([b - a for a, b in spans])
    # Typical power while drawing power: pauses inside a run do not count.
    watts = np.array([np.median(w[w > 0.3 * w.max()]) for w in (est[a:b] for a, b in spans)])
    hours = [time.localtime(start + a).tm_hour for a, _ in spans]
    return detect.Group(
        runs=[detect.Run(a, b, w, 1.0) for (a, b), w in zip(spans, watts)],
        watts=float(_middle(watts, seconds)), minutes=float(np.median(seconds) / 60),
        per_day=len(spans) / days, kwh_day=float(est.sum() / 3.6e6 / days), surge=1.0, real=1.0,
        by_hour=(np.bincount(hours, minlength=24) / len(spans)).round(3).tolist())


def facts(g):
    return {"watts": g.watts, "minutes": g.minutes, "per_day": g.per_day,
            "kwh_day": g.kwh_day, "by_hour": g.by_hour}


def save_usage(db, id, est, start):
    db.executemany("INSERT OR REPLACE INTO usage VALUES (?,?,?)",
                   [(id, h, k) for h, k in data.hourly_kwh(est, start).items() if k > 0])


def same_group(db, g, taken):
    """The id this group had last time, matched on power and duration."""
    best, gap = None, 1.0
    for r in db.execute("SELECT id, watts, minutes FROM appliance WHERE source = 'group' AND id != 'busy_cooking'"):
        if r["id"] in taken:
            continue
        d = abs(np.log(g.watts / r["watts"])) / 0.06 + abs(np.log(g.minutes / r["minutes"])) / 0.8
        if d < gap:
            best, gap = r["id"], d
    if best:
        return best
    id, n = f"load_{g.watts:.0f}w", 2
    while id in taken or db.execute("SELECT 1 FROM appliance WHERE id = ?", (id,)).fetchone():
        id, n = f"load_{g.watts:.0f}w_{n}", n + 1
    return id


def save_timeline(h, est, ids):
    """Per-second power for the charts. Written under new names, because the
    app may have the previous files open."""
    TIMELINE.mkdir(parents=True, exist_ok=True)
    tag = time.time_ns()
    names = {"mains": f"mains-{tag}.npy", "est": f"est-{tag}.npy"}
    np.save(TIMELINE / names["mains"], h.mains)
    np.save(TIMELINE / names["est"], est.astype(np.float16))
    fresh = TIMELINE / "info.tmp"
    fresh.write_text(json.dumps({"start": h.start, "ids": ids} | names))
    fresh.replace(TIMELINE / "info.json")
    for old in TIMELINE.glob("*.npy"):
        if old.name not in names.values():
            try:
                old.unlink()
            except PermissionError:
                pass  # still open in the app; the next build removes it


RECENT = 30 * 86400  # how far back devices you teach are looked for


def save_jumps(found, start, end):
    """Recent unexplained jumps, so a new device can be looked up at once."""
    rows = np.array([(e.t, e.watts, e.before, e.low, e.real) for e in found], np.float64).reshape(-1, 5)
    TIMELINE.mkdir(parents=True, exist_ok=True)
    np.savez(TIMELINE / "jumps.npz", rows=rows, start=start, end=end)


def load_jumps():
    """(unix start, unix end, [track.Event]) saved by the last build, or None."""
    path = TIMELINE / "jumps.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        return (float(z["start"]), float(z["end"]),
                [track.Event(int(t), w, b, low, None, bool(r)) for t, w, b, low, r in z["rows"]])


def save_taught(db, sig, found, start, end):
    """Look for a taught device in recent history and store what it did there,
    unless so many things look like it that this would be guesswork.
    Returns watts per second, from `start`."""
    n = int(end - start)
    sig.trust, runs = track.trust(sig, found)
    db.execute("UPDATE signature SET trust = ? WHERE appliance_id = ?", (sig.trust, sig.id))
    for r in runs:
        r.end = n if r.end is None else r.end
    w = track.draw(runs, n)
    if sig.trust < 0.5 or not runs:
        return np.zeros(n, np.float32)
    days = n / 86400
    minutes = np.array([(r.end - r.start) / 60 for r in runs])
    if len(runs) >= 5:
        db.execute("UPDATE signature SET short = ?, long = ? WHERE appliance_id = ?",
                   (*np.percentile(minutes, [5, 95]), sig.id))
    hours = [time.localtime(start + r.start).tm_hour for r in runs]
    db.execute("UPDATE appliance SET minutes=?, per_day=?, kwh_day=?, by_hour=? WHERE id=?",
               (float(np.median(minutes)), len(runs) / days, float(w.sum() / 3.6e6 / days),
                json.dumps((np.bincount(hours, minlength=24) / len(runs)).round(3).tolist()), sig.id))
    store.save_runs(db, sig.id, run_rows(w, [(r.start, r.end) for r in runs], start), since=start, until=end)
    db.execute("DELETE FROM usage WHERE appliance_id = ? AND hour >= ? AND hour < ?", (sig.id, start, end))
    save_usage(db, sig.id, w, int(start))
    return w


def found(name="current"):
    """Path of a trained model, or None when there is none yet."""
    path = data.ROOT / "models" / f"{name}.pt"
    if path.exists():
        return path
    if name != "current":
        raise SystemExit(f"No model named {name}")
    return None


def build(model_path, db_path=store.DB, log=print):
    model = Model.load(model_path) if model_path else NoModel()
    h = data.load()
    days = np.isfinite(h.mains).sum() / 86400
    log(f"estimating {len(model.shown)} appliances over {days:.0f} days")
    est, shown = model.estimate(h.mains), model.shown
    end = h.start + len(h)  # later runs come from following live power

    db = store.connect(db_path)
    tests = model.notes.get("test", {})
    for t, w in zip(shown, est):
        spans = tidy(w, t.on_watts, t.key)
        if not spans:
            continue
        p = profile(spans, w, h.start, days)
        name, by, status, guesses = t.name, "sense", "known", None
        if house.get(t.key).ask:
            name, why = house.get(t.key).ask, house.get(t.key).why
            by, status = "guess", "suggested"
            guesses = [] if name.startswith("Unknown") else [{"name": name, "score": 0.9, "why": why}]
            guesses += [s for s in detect.suggest(p, h) if not s["name"].startswith(name)][:3]
        store.save_appliance(db, t.key, name, by, status, "model", accuracy=tests.get(t.key),
                             suggestions=guesses, **facts(p))
        store.save_runs(db, t.key, run_rows(w, spans, h.start), until=end)
        save_usage(db, t.key, w, h.start)

    save_usage(db, store.HOME, np.nan_to_num(h.mains), h.start)
    rest = h.mains - est.sum(0)
    log("following the devices you taught")
    late = max(0, len(h) - RECENT)
    jumps = track.events(data.fill(h.mains[late:]) - est[:, late:].sum(0), data.fill(h.mains[late:]))
    save_jumps(jumps, h.start + late, end)
    more = {}  # power of devices outside the model, for the charts
    for id, sig in store.signatures(db).items():
        w = np.zeros(len(h), np.float32)
        w[late:] = save_taught(db, sig, jumps, h.start + late, end)
        rest = rest - w
        more[id] = w

    log("looking for appliances in what is left")
    skip = {id for _, ids in APPLIANCES.values() for id in ids}
    names = {r["id"]: r["name"] for r in db.execute("SELECT id, name FROM appliance")}
    size = {r["id"]: r["watts"] for r in db.execute("SELECT id, watts FROM appliance")}
    known = [(t.key, names.get(t.key, t.name), w > t.on_watts, size.get(t.key, t.scale), t.key in labels.ELEMENTS)
             for t, w in zip(shown, est)]
    groups, _ = detect.discover(rest, h, known, skip)
    taken, trust = set(more), {}
    fortnight = [e for e in jumps if e.t > len(h) - late - 14 * 86400]
    named = {r["id"] for r in db.execute("SELECT id FROM appliance WHERE source='group' AND status IN ('known', 'merged')")}
    for g in groups:
        if g.kwh_day < 0.02 and g.per_day < 0.5:
            continue  # too small and too rare to be worth asking about
        id = same_group(db, g, taken)
        sure, _ = track.trust(track.of_group(id, g.watts, [(r.start, r.end, r.watts) for r in g.runs]), fortnight)
        if sure < 0.25 and id not in named:
            continue  # a load of any other size would turn up as often: chance
        trust[id] = sure
        taken.add(id)
        first = g.suggestions[0] if g.suggestions else {}
        top = first.get("name") if first and "merge" not in first else f"Unknown {g.watts:,.0f} W load"
        store.save_appliance(db, id, top, "guess", "suggested", "group",
                             suggestions=g.suggestions, **facts(g))
        store.save_runs(db, id, [(float(h.start + r.start), float(h.start + r.end), r.watts,
                                  r.watts * (r.end - r.start) / 3.6e6) for r in g.runs], until=end)
        w = np.zeros(len(rest), np.float32)
        for r in g.runs:
            w[r.start : r.end] = r.watts
        save_usage(db, id, w, h.start)
        if id in named:
            more[id] = w
    store.set_setting(db, "trust", trust)
    if tangle := detect.busy(rest, groups, h.start):
        g, w = tangle
        taken.add("busy_cooking")
        if "busy_cooking" in named:
            more["busy_cooking"] = w
        top = g.suggestions[0]["name"] if g.suggestions else "Unknown heavy use"
        store.save_appliance(db, "busy_cooking", top, "guess", "suggested", "group", suggestions=g.suggestions, **facts(g))
        store.save_runs(db, "busy_cooking", [(float(h.start + r.start), float(h.start + r.end), r.watts,
                                              float(w[r.start : r.end].sum() / 3.6e6)) for r in g.runs], until=end)
        save_usage(db, "busy_cooking", w, h.start)
    # Groups this pass no longer finds, unless you had already dealt with them.
    for r in db.execute("SELECT id FROM appliance WHERE source='group' AND status='suggested'").fetchall():
        if r["id"] not in taken:
            for table, key in (("run", "appliance_id"), ("usage", "appliance_id"), ("live", "appliance_id"), ("appliance", "id")):
                db.execute(f"DELETE FROM {table} WHERE {key} = ?", (r["id"],))
    db.execute("DELETE FROM live WHERE appliance_id NOT IN (SELECT id FROM appliance)")
    db.commit()
    save_timeline(h, np.concatenate([est, *(w[None] for w in more.values())]) if more else est,
                  [t.key for t in shown] + list(more))
    log(f"{len(shown)} known appliances and {len(taken) - len(more)} to ask about")
    return db


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="current")
    a = ap.parse_args()
    build(found(a.model))
