"""Teach the app a device by using it: turn it on, try its settings, turn it off.

A Lesson watches the raw power, about two readings a second with both halves of
the 240 V supply, from the moment you start. read() works out which jumps were
yours and what the device draws at each setting. Everything is derived from the
recording, so nothing is lost if the page is closed during a lesson.
"""
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import build, data, detect, house, store, track

RATE = 2  # samples a second
QUIET = 8  # seconds of steady power wanted before you switch it on
LONGEST = 1800  # a lesson left running stops here
LESSONS = data.DATA / "lessons"
SAME = 0.09  # settings closer than this are one setting
BEFORE = 7200  # seconds before the lesson that show what the home does by itself
NOT_IT = 3.5  # cost of a jump that is left out
IT = 0.4  # cost of one that is claimed
NEW = 3.0  # cost of claiming one by believing in a new setting
MOST = 6  # settings
BEAM = 150  # stories kept while reading through the jumps
# How a device can hang on the supply. A 120 V device moves one half. Taking the
# difference of the halves hides 240 V loads, such as a heat pump that never
# draws quite the same, because they move both alike.
SIDES = {"120 V, side A": lambda a, b: (a - b, b), "120 V, side B": lambda a, b: (b - a, a),
         "240 V": lambda a, b: (a + b, a - b)}


def frames(path, start, end):
    """(times, home, leg 1, leg 2) on an even grid of RATE samples a second."""
    grid = np.arange(start, end, 1 / RATE)
    empty = np.full(len(grid), np.nan)
    if not Path(path).exists():
        return grid, empty, empty, empty
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=10)
    try:
        rows = np.array(db.execute("SELECT t, w, leg1_w, leg2_w FROM frame WHERE t >= ? AND t < ? ORDER BY t",
                                   (start - 3, end)).fetchall(), float)
    finally:
        db.close()
    if not len(rows):
        return grid, empty, empty, empty
    at = np.searchsorted(rows[:, 0], grid, side="right") - 1
    fresh = (at >= 0) & (grid - rows[at, 0] < 4)
    return (grid, *(np.where(fresh, rows[at, c], np.nan) for c in (1, 2, 3)))


@dataclass
class Jump:
    t: float
    watts: float
    legs: tuple
    mine: bool = True
    why: str = ""  # what else it could be
    common: float = 0.0  # how many like it to expect in a lesson this long


@dataclass
class Lesson:
    name: str
    start: float
    marks: dict = field(default_factory=dict)  # {jump time: yours or not}, set by you
    taps: list = field(default_factory=list)  # when you said "I just changed it"
    labels: dict = field(default_factory=dict)  # {watts: what you call that setting}
    end: float | None = None
    before: list | None = None  # jumps the home made before the lesson
    id: str | None = None  # set when teaching an appliance the app already shows


def _smooth(w, n=5):
    """Running median: quiets noise but keeps switches sharp."""
    if len(w) < n:
        return w
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(w, n // 2, "edge"), n), axis=1)


def jumps(times, home, leg1, leg2):
    """(smallest jump that stands out, [Jump]), looking at total power and at
    the difference between the halves."""
    ok = np.isfinite(home) & np.isfinite(leg1) & np.isfinite(leg2)
    if not ok.any():
        return 60.0, []
    a, b = (np.where(ok, x, np.median(x[ok])) for x in (leg1, leg2))
    at, least = [], []
    for w in (_smooth(a - b), _smooth(a + b)):
        noise = float(np.percentile(np.abs(w[4:] - w[:-4]), 50)) if len(w) > 8 else 0.0
        least.append(float(np.clip(3 * noise, 12, 60)))
        at += [t for t, _ in detect.steps(w, least[-1]) if all(abs(t - u) > 3 for u in at)]
    at.sort()
    out = []
    for i, t in enumerate(at):  # measure over the steady time on each side, up to 10 s
        since = max(t - 10 * RATE, at[i - 1] + 3 if i else 0, 0)
        until = min(t + 10 * RATE, at[i + 1] - 2 if i + 1 < len(at) else len(a))
        before, after = slice(min(since, t - 4) if t > 4 else 0, max(t - 1, 1)), slice(t + 3, max(until, t + 7))
        legs = tuple(float(np.median(x[after]) - np.median(x[before])) if len(x[after]) else 0.0 for x in (a, b))
        out.append(Jump(float(times[t]), sum(legs), legs))
    return min(least), out


def explain(found, start, est, targets, names, name=""):
    """Note which jumps an appliance the app already follows made, so they are
    not taken for the new device. est: watts per second from `start`."""
    telling = [(n, house.get(t.key).watts) for n, t in zip(names, targets) if house.get(t.key).size_tells]
    for j in found:
        k = int(j.t - start)
        for title, w in zip(names, est):
            if k < 12 or k + 12 >= len(w) or title.lower() == name.lower():
                continue
            change = float(np.median(w[k + 6 : k + 12]) - np.median(w[k - 12 : k - 6]))
            if change * j.watts > 0 and 0.6 < change / j.watts < 1.6:
                j.why = title
        # Size alone gives some away, even before the model is sure.
        for title, watts in telling:
            if not j.why and title.lower() != name.lower() and abs(abs(j.watts) - watts) < 140:
                j.why = title
    return found


def side(j):
    """The likeliest way a jump hangs on the supply, and its watts there."""
    name = min(SIDES, key=lambda k: abs(SIDES[k](*j.legs)[1]))
    return name, SIDES[name](*j.legs)[0]


def usual(found, before, span, length):
    """Note how often the home makes jumps like these by itself."""
    past = [side(j) for j in before]
    for j in found:
        name, x = side(j)
        like = sum(1 for n, y in past if n == name and x * y > 0 and 0.75 < x / y < 1.33)
        j.common = like * length / max(span, 1)
    return found


def _misfit(v, off, move, sure, noise=8.0):
    size = max(8.0, 0.6 * noise, 0.04 * abs(move))
    z = ((v - move) / size) ** 2 / 2 + (off / (25 + 0.12 * abs(move))) ** 2 / 2
    return min(z, 20.0) if sure else z


def _stories(x, off_side, weight, end_off, known=None, noise=8.0, fresh=NEW):
    """Read through the jumps keeping the cheapest stories of the device moving
    between settings: each jump is somebody else's, or leads to off, to a
    setting seen before, or to a new one. A few settings used again and again
    cost less than a new one for every jump. With `known` settings, no new ones.
    Returns [(cost, levels, path)], cheapest first."""
    beam = [(0.0, 0, tuple(known or ()), ())]  # cost, setting now (0 = off), settings, path
    for v, off, w in zip(x, off_side, weight):
        sure, new = w > 50, []
        for cost, at, levels, path in beam:
            if not sure:
                new.append((cost + max(w, 0.0), at, levels, path + (None,)))
            if w < 0:
                continue
            here = levels[at - 1] if at else 0.0
            for j in range(len(levels) + 1):
                move = (levels[j - 1] if j else 0.0) - here
                if j != at and move * v > 0 and (z := _misfit(v, off, move, sure, noise)) < 21:
                    new.append((cost + IT + z, j, levels, path + ((at, j),)))
            to = here + v
            if known is None and to > 9 and len(levels) < MOST and all(abs(to - l) > max(12, SAME * l) for l in levels):
                z = _misfit(v, off, v, sure, noise)
                if z < 21:
                    new.append((cost + fresh + z, len(levels) + 1, levels + (to,), path + ((at, len(levels) + 1),)))
        if new:
            beam = sorted(new, key=lambda b: b[0])[:BEAM]
        else:
            beam = [(c, at, l, p + (None,)) for c, at, l, p in beam]
    if end_off:
        beam = [b if b[1] == 0 else (b[0] + 25.0, *b[1:]) for b in beam]
    return [(c, l, p) for c, _, l, p in sorted(beam, key=lambda b: b[0])]


def _fit(x, path, count):
    """Level watts that best agree with the jumps claimed."""
    rows, want = [], []
    for v, p in zip(x, path):
        if p:
            row = np.zeros(count + 1)
            row[p[1]] += 1
            row[p[0]] -= 1
            rows.append(row[1:])
            want.append(v)
    if len(rows) < count:
        return None
    level = np.linalg.lstsq(np.array(rows), np.array(want), rcond=None)[0]
    return None if (level < 8).any() else [float(v) for v in level]


def _weights(found, marks, taps):
    """How costly it is to say a jump was not the device's."""
    top = max(abs(j.watts) for j in found)
    out = []
    for j in found:
        w = NOT_IT / (1 + 3 * j.common) * (0.7 + 0.3 * min(1.0, abs(j.watts) / top)) * (0.4 if j.why else 1.0)
        out.append(0.6 * w if taps else w)
    if taps:  # each tap speaks for one jump: an unusual one shortly before it
        fit = np.array([[np.log(abs(j.watts) + 20) - 1.5 * j.common - 0.25 * abs(t - 1.5 - j.t) if -4 <= t - j.t <= 8 else -99
                         for j in found] for t in taps])
        for k, i in zip(*linear_sum_assignment(-fit)):
            if fit[k, i] > -99:
                out[i] = 9.0
    for i, j in enumerate(found):
        said = next((v for t, v in marks.items() if abs(t - j.t) < 1.5), None)
        if said is not None:
            out[i] = 60.0 if said else -1.0
    return out


def solve(found, marks, taps, end_off, noise=8.0):
    """Find the device: which side it is on, its settings, and which jumps were
    its own. Returns (side, levels, path)."""
    if not found:
        return "", [], []
    weight = _weights(found, marks, taps)
    fresh = 5.0 if taps else NEW  # taps make jumps dear to leave out, so ask more of a new setting
    best = (np.inf, "", [], [None] * len(found))
    for name, view in SIDES.items():
        x, off = np.array([view(*j.legs) for j in found]).T
        cost, levels, path = _stories(x, off, weight, end_off, None, noise, fresh)[0]
        for _ in range(2):  # settle the settings on all that was measured
            fit = _fit(x, path, len(levels)) if levels else None
            if not fit:
                break
            order = np.argsort(fit)
            c, l, p = _stories(x, off, weight, end_off, tuple(fit[i] for i in order), noise)[0]
            c += (fresh - IT) * len(l)
            if c > cost + 1:
                break
            cost, levels, path = c, l, p
        if cost < best[0]:
            best = (cost, name, list(levels), list(path))
    _, name, levels, path = best
    used = sorted({k for p in path if p for k in p if k}, key=lambda k: levels[k - 1])
    if not used:
        return "", [], [None] * len(found)
    rank = {0: 0} | {k: i + 1 for i, k in enumerate(used)}
    return name, [levels[k - 1] for k in used], [p and (rank[p[0]], rank[p[1]]) for p in path]


def tell_story(found, path, levels, end):
    """[(start, end, level index)] while it was on."""
    parts, at = [], 0
    for j, p in zip(found, path):
        j.mine = p is not None
        if p:
            if at and parts:
                parts[-1][1] = j.t
            at = p[1]
            if at:
                parts.append([j.t, end, at - 1])
    return [tuple(p) for p in parts]


def read(lesson, path, known=None, now=None):
    """Everything the page shows during a lesson.

    known: (start, est, targets, names) of appliances the app already follows.
    """
    now = min(lesson.end or now or time.time(), lesson.start + LONGEST)
    begin = lesson.start - 30
    times, home, leg1, leg2 = frames(path, begin, now)
    fresh = np.isfinite(home[-10:]).any()
    least, found = jumps(times, home, leg1, leg2)
    if known:
        explain(found, *known, lesson.name)
    found = [j for j in found if j.t >= lesson.start - 2]
    if lesson.before is None:  # once per lesson: what this home does by itself
        _, lesson.before = jumps(*frames(path, lesson.start - BEFORE, lesson.start - 2))
    usual(found, lesson.before, BEFORE, now - lesson.start)
    recent = home[-RATE * QUIET :]
    steady = bool(np.isfinite(recent).any() and np.nanmax(recent) - np.nanmin(recent) < max(4 * least, 60))
    where, watts, path_ = solve(found, lesson.marks, lesson.taps, bool(lesson.end), least / 3)
    parts = tell_story(found, path_, watts, now)
    on = bool(parts) and parts[-1][1] == now
    uses = sum(1 for p in path_ if p and p[0] == 0)
    half = {"120 V, side A": (1.0, 0.0), "120 V, side B": (0.0, 1.0), "240 V": (0.5, 0.5)}.get(where, (0.5, 0.5))
    levels = [{"watts": round(w, 1), "legs": [round(w * h, 1) for h in half], "supply": where,
               "seconds": round(sum(b - a for a, b, k in parts if k == i)),
               "label": next((v for k, v in lesson.labels.items() if abs(k - w) < max(12, SAME * w)), "")}
              for i, w in enumerate(watts)]
    step = max(1, len(home) // 900)
    thin = lambda x: [None if not np.isfinite(v) else round(float(v)) for v in x[::step]]
    if not parts:
        phase = "on" if steady or now - lesson.start > 30 else "wait"
    else:
        phase = "vary" if on else "again"
    return {"active": lesson.end is None, "name": lesson.name, "start": lesson.start, "now": now, "phase": phase,
            "recording": bool(fresh), "smallest": round(least), "steady": steady, "is_on": on, "uses": uses,
            "level": parts[-1][2] if on else None, "levels": levels, "supply": where, "taps": lesson.taps,
            "parts": [{"start": a, "end": b, "level": k} for a, b, k in parts],
            "jumps": [{"t": j.t, "watts": round(j.watts), "mine": j.mine, "why": j.why,
                       "supply": side(j)[0]} for j in found],
            "trace": {"start": float(times[0]) if len(times) else begin, "step": step / RATE, "home": thin(home)}}


def signature(id, state):
    levels = state["levels"]
    if not levels:
        raise ValueError("No switch-on was seen yet, so there is nothing to learn")
    return track.Signature(id, [x["watts"] for x in levels], [x["legs"] for x in levels], 0.03)


def alike(state, start, est, targets, names, groups):
    """What the app already follows that this could be: [{id, name, why}]."""
    out = []
    spans = [(int(p["start"] - start), int(p["end"] - start)) for p in state["parts"]]
    top = max((x["watts"] for x in state["levels"]), default=0)
    if spans and est is not None:
        n = est.shape[1]
        on = np.zeros(n, bool)
        for a, b in spans:
            on[max(a, 0) : max(b, 0)] = True
        around = np.zeros(n, bool)
        around[max(0, int(state["start"] - start)) : max(0, int(state["now"] - start))] = True
        for i, t in enumerate(targets):
            w = est[i] > t.on_watts
            if (w & on).sum() > 0.6 * max(on.sum(), 1) and (w & around & ~on).sum() < 0.3 * max((around & ~on).sum(), 1) \
                    and est[i][on].mean() > 0.4 * top:
                out.append({"id": t.key, "name": names[i], "why": "The app already sees it switch on and off at the same moments"})
    for g in groups:  # {id, name, watts}
        if any(abs(g["watts"] - x["watts"]) < 0.05 * x["watts"] for x in state["levels"]):
            out.append({"id": g["id"], "name": g["name"], "why": f"Same power, about {g['watts']:,.0f} W"})
    return out[:4]


def save(db, lesson, state, name, same_as, path):
    """Store what was learned and start following the device. Returns its id."""
    name = name.strip()[:80]
    if not name:
        raise ValueError("Give the device a name first")
    sig = signature("new", state)  # also refuses an empty lesson
    old = store.get(db, same_as) if same_as else None
    if old and old["source"] == "model":  # the trained model already does this better
        keep(lesson, path, same_as, state)
        store.set_name(db, same_as, name)
        return same_as
    id = same_as
    if not id:
        base = id = "taught_" + store.slug(name)
        n = 2
        while db.execute("SELECT 1 FROM appliance WHERE id = ?", (id,)).fetchone():
            id, n = f"{base}_{n}", n + 1
    sig.id = id
    keep(lesson, path, id, state)
    store.save_signature(db, id, [{k: x[k] for k in ("watts", "legs", "supply", "label")} for x in state["levels"]], sig.spread)
    top = max(sig.levels)
    if not old:
        store.save_appliance(db, id, name, "you", "known", "taught", watts=top, minutes=None, per_day=None,
                             kwh_day=0.0, by_hour=None, suggestions=[])
    db.execute("UPDATE appliance SET source='taught', watts=? WHERE id=?", (top, id))
    store.set_name(db, id, name)
    if jumps := build.load_jumps():
        begin, end, found = jumps
        build.save_taught(db, sig, found, begin, end)
    return id


def keep(lesson, path, id, state):
    """Save the raw recording with its answers: proof of what this device does,
    for later training."""
    LESSONS.mkdir(parents=True, exist_ok=True)
    times, home, leg1, leg2 = frames(path, lesson.start - 60, state["now"])
    own = np.zeros(len(times), np.float32)
    for p in state["parts"]:
        if p["level"] >= len(state["levels"]):
            continue
        own[(times >= p["start"]) & (times < p["end"])] = state["levels"][p["level"]]["watts"]
    file = LESSONS / f"{id}-{int(lesson.start)}.npz"
    np.savez_compressed(file, t=times, home=home.astype(np.float32), leg1=leg1.astype(np.float32),
                        leg2=leg2.astype(np.float32), device=own)
    return file
