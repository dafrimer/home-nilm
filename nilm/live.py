"""Follow live power: read what the meter's adapter records, estimate appliances,
and keep the database (and Home Assistant) up to date."""
import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from . import build, data, detect, house, source, store, track
from .model import Model, NoModel

EVERY = 5  # seconds between updates
DELAY = 20  # "now" is judged this far back, so a switch has settled
SETTLED = 600  # energy is only counted this far back, where estimates stop changing
HOLD = 12  # seconds a load stays marked on after one look misses it, against flicker
KEEP = 36 * 3600  # seconds of live timeline held for charts
CATCH_UP = 12 * 3600  # read this far back on starting, and look this far back for runs


def read_seconds(path, start, end, column="w"):
    """Per-second watts from the recorder's database; NaN where it has none.
    Columns leg1_w and leg2_w are the two halves of the 240 V supply."""
    out = np.full(int(end - start), np.nan, np.float32)
    if not Path(path).exists():
        return out
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=10)
    try:
        rows = np.array(db.execute(f"SELECT t, {column} FROM frame WHERE t >= ? AND t < ? AND {column} IS NOT NULL",
                                   (start, end)).fetchall())
    except sqlite3.OperationalError:
        return out
    finally:
        db.close()
    if not len(rows):
        return out
    at = (rows[:, 0] - start).astype(int)
    total, count = np.bincount(at, rows[:, 1], len(out)), np.bincount(at, minlength=len(out))
    seen = count > 0
    out[seen] = total[seen] / count[seen]
    # Bridge holes of a few seconds; leave real gaps empty.
    last = np.maximum.accumulate(np.where(seen, np.arange(len(out)), -10**9))
    fill = ~seen & (np.arange(len(out)) - last <= 5)
    out[fill] = out[last[fill]]
    return out


def correct(est, legs, ids):
    """Take back jumps the model gave to a 240 V appliance although only one
    half of the supply jumped. It often does so in the first minute."""
    w = np.nan_to_num(legs[0] - legs[1])
    rows = [i for i, id in enumerate(ids) if house.get(id).double]
    for t, _ in detect.steps(w, 200):
        pair = tuple(detect.jump(leg, t) for leg in legs)
        if not all(np.isfinite(pair)) or track.one_sided(pair) is None or sum(pair) < 0:
            continue
        for i in rows:
            e = est[i]
            before, after = float(np.median(e[max(0, t - 15) : max(1, t - 6)])), e[t + 3 : t + 30]
            rise = float(np.median(after)) - before if len(after) else 0.0
            if rise < 0.3 * sum(pair):
                continue
            back = np.flatnonzero(e[t + 3 :] < before + 0.3 * rise)
            end = t + 3 + back[0] if len(back) else len(e)
            e[max(0, t - 5) : end] = np.minimum(e[max(0, t - 5) : end], before)
    return est


class Live:
    def __init__(self, model_path, db_path=store.DB, frames=source.LIVE, publish=None, watch=None):
        self.db_path, self.frames, self.publish = db_path, frames, publish
        self.watch = watch  # file to load again whenever it changes
        self.stamp = _stamp(watch)
        self.lock = threading.Lock()
        self.error = None
        self.counted = None  # energy has been added up to this moment
        self._use(Model.load(model_path) if model_path else NoModel())

    def _use(self, model):
        """Start following with this model, from the last hours of recorded power."""
        self.model = model
        self.window = self.model.window
        self.shown = self.model.shown
        self.ids = [t.key for t in self.shown]
        self.start = None  # unix time of the first column below
        self.mains = np.empty(0, np.float32)
        self.est = np.empty((len(self.ids), 0), np.float32)
        self.legs = np.empty((2, 0), np.float32)
        self.others = None  # signatures of loads the model does not know, by id
        self.seen = {}  # id -> what those loads are doing now
        self.extra = (0, {})  # (start, {id: watts per second}) of those loads

    def refresh(self):
        """Switch to a newly installed model without a restart."""
        stamp = _stamp(self.watch)
        if stamp and stamp != self.stamp:
            model = Model.load(self.watch)
            with self.lock:
                self._use(model)
            self.stamp = stamp
            print(f"{time.strftime('%Y-%m-%d %H:%M')} Switched to the newly installed model", flush=True)

    def step(self, now=None):
        """One update. Returns {id: watts} or None when there is no fresh power."""
        end = int(now or time.time()) - 2
        size = self.window if self.start else max(self.window, CATCH_UP)
        mains = read_seconds(self.frames, end - size, end)
        if not np.isfinite(mains[-60:]).any():
            self.error = "No live power. Is the recorder running?"
            return None
        self.error = None
        est = self.model.estimate(mains)
        legs = np.stack([read_seconds(self.frames, end - size, end, f"leg{i}_w") for i in (1, 2)])
        est = correct(np.array(est), legs, self.ids)
        self._remember(end - size, mains, est, legs)
        upto = end - DELAY
        watts = {id: float(np.median(est[i, -DELAY - 5 : -DELAY + 5])) for i, id in enumerate(self.ids)}
        self._save(upto, watts)
        if self.publish:
            self.publish(self.db_path)
        return watts

    def _remember(self, start, mains, est, legs):
        """Splice the newest window into the timeline used by the charts."""
        with self.lock:
            if self.start is None:
                self.start, self.mains, self.est, self.legs = start, mains, est, legs
                return
            size = start + len(mains) - self.start
            if size > len(self.mains):
                more = size - len(self.mains)
                self.mains = np.concatenate([self.mains, np.full(more, np.nan, np.float32)])
                self.est = np.concatenate([self.est, np.zeros((len(self.ids), more), np.float32)], 1)
                self.legs = np.concatenate([self.legs, np.full((2, more), np.nan, np.float32)], 1)
            at = start - self.start
            # The oldest quarter of a window lacks context; keep what we had.
            skip = self.window // 4 if at > 0 else 0
            self.mains[at + skip : size] = mains[skip:]
            self.est[:, at + skip : size] = est[:, skip:]
            self.legs[:, at : size] = legs
            if (extra := len(self.mains) - KEEP) > 0:
                self.start += extra
                self.mains, self.est, self.legs = self.mains[extra:], self.est[:, extra:], self.legs[:, extra:]

    def _signatures(self, db):
        """Loads to look for in what the model leaves over: those you taught it,
        then those found by discovery."""
        taught = store.signatures(db)
        ignored = {r["id"] for r in db.execute("SELECT id FROM appliance WHERE status = 'ignored'")}
        found, trust = {}, store.settings(db).get("trust", {})
        for r in db.execute("SELECT id, watts FROM appliance WHERE source = 'group' AND id != 'busy_cooking'").fetchall():
            runs = db.execute("SELECT start, end, watts FROM run WHERE appliance_id = ? AND verdict IS NOT 'wrong'"
                              " ORDER BY start DESC LIMIT 400", (r["id"],)).fetchall()
            if r["id"] not in taught and r["id"] not in ignored and len(runs) >= 3:
                found[r["id"]] = track.of_group(r["id"], r["watts"], [tuple(x) for x in runs])
                found[r["id"]].trust = trust.get(r["id"], 0.0)
                found[r["id"]].legs = self._hangs_on(runs, r["watts"])
        return ({k: v for k, v in taught.items() if k not in ignored}, found)

    def _hangs_on(self, runs, watts):
        """Which half of the supply a found load uses, once three recorded runs agree."""
        sides = []
        for start, _, _ in runs:
            t = int(start - self.start)
            if 20 < t < len(self.mains) - 20:
                pair = tuple(detect.jump(leg, t) for leg in self.legs)
                if all(np.isfinite(pair)) and abs(sum(pair) - watts) < 0.15 * watts:
                    sides.append(track.one_sided(pair))
        for side in (0, 1):
            if sides.count(side) >= 3 and sides.count(side) >= 0.8 * len(sides):
                return [[watts, 0.0] if side == 0 else [0.0, watts]]
        return None

    def _watch(self, db, start, mains, est, legs, n):
        """Follow every other load. Returns {id: [Seen]} and fills self.seen."""
        if self.others is None or self.others[0] < time.time() - 1800:
            self.others = (time.time(), *self._signatures(db))
        _, taught, found = self.others
        home = data.fill(mains[:n]) if np.isfinite(mains[:n]).any() else np.zeros(n, np.float32)
        rest = home - est[:, :n].sum(0)
        jumps = track.events(rest, home, legs[:, :n])
        low = track.low_since(rest, jumps)
        small = est[[i for i, id in enumerate(self.ids) if not house.get(id).double]].sum(0)
        sides = [track.side_events(legs, i, small) for i in (0, 1)]
        ends = [track.low_since(legs[i] - legs[1 - i], sides[i]) for i in (0, 1)]
        runs, seen = {}, {}
        for sigs in (taught, found):
            stories, sure = {}, {}
            for id, sig in sigs.items():
                side = track.side_of(sig)
                stories[id], sure[id] = (track.follow(sig, jumps, n, low) if side is None else
                                         track.follow(sig, sides[side], len(mains), ends[side], side=True))
            for id, mine in track.share_out(stories).items():
                runs[id] = [r for r, _ in mine]
                if mine and mine[-1][0].end is None:
                    r, rivals = mine[-1]
                    clear = id in taught or (sure[id] > 2 and sigs[id].trust > 0.5)
                    state = "on" if clear and not rivals else "maybe"
                    now = {"state": state, "since": start + r.start, "watts": round(r.parts[-1][2])}
                    seen[id] = now | {"alike": rivals}
                    for other in rivals:
                        seen.setdefault(other, now | {"state": "maybe", "alike": [id] + [x for x in rivals if x != other]})
            # What a taught device did is explained; found loads may not claim it.
            claimed = {t for id in sigs for r in runs[id] for t in track.jumps_of(r)}
            for e in jumps + sides[0] + sides[1]:
                e.real &= not any(t in claimed for t in range(e.t - 4, e.t + 5))
        now = start + len(mains)
        for id, was in self.seen.items():
            if id not in seen and (id in taught or id in found) and now - was["at"] <= HOLD:
                seen[id] = was
        self.seen = {id: {"at": now} | s for id, s in seen.items()}
        return runs

    def _save(self, upto, watts):
        """Store what is on now, and redo the recent runs and hourly use, whose
        estimates have improved now that what followed is known."""
        cut = max(0, len(self.mains) - CATCH_UP)
        start, mains, est, legs = self.start + cut, self.mains[cut:], self.est[:, cut:], self.legs[:, cut:]
        done, n = start + len(mains) - SETTLED, upto - start
        db = store.connect(self.db_path)
        try:
            if self.counted is None:  # carry on where the last run of the app stopped
                self.counted = db.execute("SELECT max(counted) FROM live").fetchone()[0]
            begin = min(done, max(self.counted or done, start))
            hours = [h for h in range(-(-start // 3600) * 3600, upto, 3600)
                     if np.isfinite(mains[h - start : min(h + 3600, upto) - start]).any()]

            def keep(id, w, now, is_on, rows, since):
                used = float(w[int(begin - start) : done - start].sum() / 3.6e6)
                db.execute(
                    "INSERT INTO live (appliance_id, at, watts, is_on, kwh, counted) VALUES (?,?,?,?,?,?)"
                    " ON CONFLICT(appliance_id) DO UPDATE SET at=excluded.at, watts=excluded.watts,"
                    " is_on=excluded.is_on, kwh=kwh+excluded.kwh, counted=excluded.counted",
                    (id, upto, now, is_on, used, done))
                store.save_runs(db, id, rows, since=since)
                hourly(id, w)

            def hourly(id, w):
                for h in hours:
                    db.execute("INSERT OR REPLACE INTO usage VALUES (?,?,?)",
                               (id, h, float(np.nansum(w[h - start : min(h + 3600, upto) - start]) / 3.6e6)))

            for i, (id, t) in enumerate(zip(self.ids, self.shown)):
                spans = build.tidy(est[i, :n], t.on_watts, id)
                since = start
                if spans and spans[0][0] == 0:  # began before we look: leave as stored
                    since = start + spans.pop(0)[1]
                keep(id, est[i], watts[id], watts[id] > t.on_watts, build.run_rows(est[i], spans, start), since)
            hourly(store.HOME, mains)
            extra = {}
            for id, runs in self._watch(db, start, mains, est, legs, n).items():
                w = extra[id] = track.draw(runs, len(mains))
                rows = build.run_rows(w, [(r.start, len(mains) if r.end is None else r.end) for r in runs], start)
                now = self.seen.get(id, {})
                # Something nobody has named counts as on only when that is fairly sure.
                on = now.get("state") == "on" or (id in self.others[1] and bool(now))
                keep(id, w, float(now.get("watts", 0)) if on else 0.0, on, rows, start)
            self.extra = (start, extra)
            self.counted = done
            db.commit()
        finally:
            db.close()

    def loop(self, stop):
        while not stop.is_set():
            begun = time.time()
            try:
                self.refresh()
                self.step()
            except Exception as err:  # keep following; the app shows the reason
                self.error = f"{type(err).__name__}: {err}"
            stop.wait(max(1, EVERY - (time.time() - begun)))


def _stamp(path):
    return path.stat().st_mtime_ns if path and path.exists() else None


_open = {"info": None, "files": None}


def timeline():
    """(start, mains, est, ids) saved by nilm.build, or None."""
    path = build.TIMELINE / "info.json"
    if not path.exists():
        return None
    text = path.read_text()
    if text != _open["info"]:
        i = json.loads(text)
        files = [np.load(build.TIMELINE / i["mains"], mmap_mode="r"),
                 np.load(build.TIMELINE / i["est"], mmap_mode="r" if i["ids"] else None)]  # empty files cannot be mapped
        _open.update(info=text, files=(i["start"], *files, i["ids"]))
    return _open["files"]
