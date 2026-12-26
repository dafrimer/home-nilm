"""Find appliances nobody has named yet.

Takes the power left over once known appliances are subtracted, finds each
switch-on and its matching switch-off, groups runs that look alike, and
suggests what each group could be. Every suggestion carries its reasons, since
a person makes the final call.
"""
import re
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import HDBSCAN

from .data import runs

MIN_WATTS = 45.0
SETTLE = 5  # seconds averaged on each side of a step


@dataclass
class Run:
    start: int  # seconds into the timeline
    end: int
    watts: float
    surge: float  # peak in the first seconds over the settled level


@dataclass
class Group:
    runs: list
    watts: float
    minutes: float
    per_day: float
    kwh_day: float
    surge: float
    real: float  # 1 = no coincidences expected here, 0 = all could be chance
    by_hour: list  # share of runs starting in each local hour
    suggestions: list = field(default_factory=list)  # [{name, score, why}]


def steps(w, least=MIN_WATTS):
    """[(second, change in watts)] for each jump between two steady levels."""
    w = np.nan_to_num(w)
    jump = np.zeros(len(w), bool)
    jump[2:-2] = np.abs(w[4:] - w[:-4]) > least * 0.7
    out = []
    for a, b in runs(jump):
        if b - a > 60 or a < SETTLE or b + SETTLE >= len(w):
            continue  # a slow ramp is not a switch
        before, after = np.median(w[a - SETTLE : a]), np.median(w[b : b + SETTLE])
        if abs(after - before) >= least:
            out.append(((a + b) // 2, float(after - before)))
    return out


def jump(w, t):
    """Change in watts across second t, clear of the switching itself."""
    return float(np.median(w[t + 3 : t + 3 + SETTLE]) - np.median(w[max(0, t - 3 - SETTLE) : t - 3]))


def shows(home, t, change):
    """Whether home power made this jump too. If not, it came from an estimate
    changing its mind."""
    return 3 < t < len(home) - 4 and abs(jump(home, t) - change) <= max(40, 0.3 * abs(change))


def pair(w, events, longest=6 * 3600, decoy=1.0):
    """Match each switch-off with the switch-on it ends.

    The sizes must agree and the power must have stayed up in between. Other
    appliances switching off lower the level too, so those drops are allowed
    for; what rules a match out is power that faded away unexplained.

    With `decoy` other than 1, sizes are compared as if every switch-off were
    that many times larger. No such match can be real, so the number found
    tells how many ordinary matches are coincidences.
    """
    w = np.nan_to_num(w)
    waiting, found = [], []  # waiting: [start, watts, level before, lowest since, first level]
    seen = 0
    for t, change in events:
        if t > seen + 2 * SETTLE:
            # Ignore brief dips by looking at the low tenth, not the minimum.
            low = np.percentile(w[seen + SETTLE : t - SETTLE + 1], 10)
            for e in waiting:
                e[3] = min(e[3], low)
        seen = t
        waiting = [e for e in waiting if t - e[0] <= longest
                   and e[3] >= e[2] + 0.85 * e[1] - 12]
        if change > 0:
            before = float(np.median(w[max(0, t - 2 * SETTLE) : max(1, t - 2)]))
            waiting.append([t, change, before, np.inf, before])
            continue
        best, error = None, None
        for e in waiting:
            off = abs(e[1] + change * decoy)
            # Long waits collect chance matches, so they must fit more closely.
            slack = max(12.0, 0.07 * e[1]) * (0.5 if t - e[0] > 3600 else 1.0)
            if off <= slack and (best is None or off < error):
                best, error = e, off
        for e in waiting:
            if e is not best:
                e[2] += change
        if best:
            waiting.remove(best)
            s, up, _, _, base = best
            peak = w[s : s + 6].max() - base
            found.append(Run(int(s), int(t), (up - change * decoy) / 2, float(max(peak / up, 1.0))))
    return found


def group(found, days, start, decoys=(), least_runs=5, least_real=0.6):
    """Cluster runs by power, duration and start-up surge, and drop clusters
    that coincidence alone would nearly explain."""
    if len(found) < least_runs:
        return [], found
    x = np.array([[np.log(r.watts) / 0.10,
                   np.log(max(r.end - r.start, 3)) / 0.9,
                   np.log(r.surge) / 0.35] for r in found])
    label = HDBSCAN(min_cluster_size=least_runs, min_samples=4, copy=True).fit_predict(x)
    label = _merge(x, label)
    groups, fake = [], np.array([[r.watts, r.end - r.start] for r in decoys]).reshape(-1, 2)
    for g in range(label.max() + 1):
        mine = [r for r, l in zip(found, label) if l == g]
        seconds = np.array([r.end - r.start for r in mine])
        watts = np.array([r.watts for r in mine])
        box = [np.percentile(v, [5, 95]) for v in (watts, seconds)]
        inside = np.ones(len(fake), bool)
        for axis, (low, high) in enumerate(box):
            inside &= (fake[:, axis] >= low * 0.99) & (fake[:, axis] <= high * 1.01)
        real = max(0.0, 1 - inside.sum() / (0.9 * len(mine)))
        if real < least_real:
            label[label == g] = -1
            continue
        hours = [time.localtime(start + r.start).tm_hour for r in mine]
        groups.append(Group(
            runs=mine, watts=float(np.median(watts)), minutes=float(np.median(seconds) / 60),
            per_day=len(mine) / days, kwh_day=float((watts * seconds).sum() / 3.6e6 / days),
            surge=float(np.median([r.surge for r in mine])),
            real=round(float(real), 2),
            by_hour=(np.bincount(hours, minlength=24) / len(mine)).round(3).tolist()))
    groups.sort(key=lambda g: -g.kwh_day)
    return groups, [r for r, l in zip(found, label) if l < 0]


def _merge(x, label, near=1.0):
    """Join groups whose centres are practically the same appliance."""
    while label.max() > 0:
        ids = np.arange(label.max() + 1)
        centre = np.array([np.median(x[label == g], 0) for g in ids])
        gap = np.linalg.norm(centre[:, None] - centre[None], axis=2) + np.eye(len(ids)) * 1e9
        a, b = np.unravel_index(gap.argmin(), gap.shape)
        if gap[a, b] > near:
            break
        a, b = min(a, b), max(a, b)
        label = np.where(label == b, a, label)
        label = np.where(label > b, label - 1, label)
    return label


# name, watts range, minutes range, runs-per-day range, needs a motor surge?
SIGNATURES = [
    ("Fridge or freezer", (50, 260), (6, 60), (8, 60), None),
    ("Electric kettle", (1100, 1600), (1, 7), (0.2, 10), False),
    ("Microwave", (900, 1800), (0.3, 8), (0.3, 12), None),
    ("Toaster", (700, 1300), (1.5, 5), (0.1, 4), False),
    ("Coffee maker", (700, 1500), (0.3, 12), (0.3, 12), False),
    ("Hair dryer", (1000, 1900), (1, 15), (0.1, 3), False),
    ("Vacuum cleaner", (600, 1600), (2, 40), (0.05, 1.5), True),
    ("Space heater", (700, 1600), (5, 240), (0.2, 60), False),
    ("Oven or cooktop element (240 V)", (1800, 3800), (0.1, 25), (0.5, 200), False),
    ("Water heater (240 V)", (3500, 5500), (2, 60), (1, 15), False),
    ("Clothes dryer heater (240 V)", (4500, 6200), (0.4, 30), (0.5, 80), False),
    ("EV charger", (1300, 11500), (45, 720), (0.05, 2), False),
    ("Dishwasher heater", (500, 1300), (8, 40), (0.2, 4), False),
    ("Sump or well pump", (300, 1500), (0.1, 5), (0.5, 80), True),
    ("Garage door opener", (150, 800), (0.1, 0.6), (0.5, 15), True),
    ("Bathroom or furnace fan", (45, 500), (3, 90), (1, 60), None),
    ("Dehumidifier", (250, 700), (10, 240), (0.5, 30), True),
    ("Lights", (45, 300), (2, 360), (0.5, 30), False),
    ("Gaming PC or TV", (80, 500), (20, 360), (0.2, 6), False),
]


def _fit(value, low, high, slack):
    """1 inside the range, fading to 0 at `slack` times beyond it."""
    if low <= value <= high:
        return 1.0
    over = low / value if value < low else value / high
    return max(0.0, 1 - (over - 1) / (slack - 1)) if value > 0 else 0.0


# Names Sense gives when it does not know either.
NOT_A_NAME = re.compile(r"^(mystery |device |heat |motor |light )?(device|heat|motor)?\s*\d+$|^other$", re.I)


def _together(g, on):
    """How much more often than chance the runs coincide with `on`, and the plain share."""
    n = len(g.runs)
    share = np.mean([on[r.start : r.end + 1].mean() > 0.5 for r in g.runs])
    usual = on.mean()
    share -= 0.8 * np.sqrt((share * (1 - share) + 0.25 / n) / n)  # few runs prove little
    return (float((share - usual) / (1 - usual)) if usual < 1 else 0.0), float(share)


def suggest(g, history, known=(), skip=(), top=4):
    """Rank what a group could be: part of an appliance we already follow, what
    Sense saw at the same moments, and what its size and rhythm resemble.

    known: [(id, name, on, watts, fixed)] for followed appliances; fixed means
    it always draws the same power. skip: Sense device ids those
    already cover. A suggestion with "merge" means "part of that appliance".
    """
    found = {}
    for id, name, on, watts, fixed in known:
        if fixed and abs(g.watts - watts) < 0.035 * watts:
            found[name] = {"name": name, "merge": id, "score": 0.85,
                           "why": f"Same power as the {name} ({watts:,.0f} W), so probably runs that were missed"}
            continue
        if g.watts > 1.5 * watts:
            continue  # a part cannot be bigger than the whole
        lift, share = _together(g, on) if on.any() else (0, 0)
        if lift > 0.6:
            found[name] = {"name": name, "merge": id, "score": round(0.5 + 0.48 * lift, 2),
                           "why": f"Nearly all of its runs happen while the {name} is on" if share > 0.85
                           else f"Most of its runs happen while the {name} is on"}
    for id, w in history.devices.items():
        name = history.names.get(id, id)
        if id in skip or NOT_A_NAME.match(name) or name in found or not (w > 10).any():
            continue
        lift, share = _together(g, w > 10)
        if lift > 0.4:
            found[name] = {"name": name, "score": round(0.4 + 0.5 * lift, 2),
                           "why": f"Your meter often shows “{name}” on during these runs"}
    round_clock = sum(g.by_hour[0:6]) > 0.15
    for name, watts, minutes, per_day, motor in SIGNATURES:
        score = (_fit(g.watts, *watts, 1.4) * _fit(g.minutes, *minutes, 3)
                 * (0.5 + 0.5 * _fit(g.per_day, *per_day, 4)))
        why = ["Usual power and run length for one" if score > 0.9 else "Roughly the right power and run length"]
        if motor is not None:
            surges = g.surge > 1.25
            score *= 1.0 if surges == motor else 0.55
            if surges and motor:
                why.append(f"motor-like surge of {g.surge:.1f}x at start")
        if name.startswith("Fridge"):
            score *= 1.0 if round_clock else 0.3
            why.append("runs day and night" if round_clock else "but rarely at night")
        # A narrow description that fits says more than a broad one.
        score *= 0.65 if watts[1] / watts[0] > 3 else 0.8
        if score > 0.2 and name not in found:
            found[name] = {"name": name, "score": round(float(score), 2), "why": "; ".join(why)}
    return sorted(found.values(), key=lambda s: -s["score"])[:top]


def busy(rest, groups, start, least=1500.0, gap=420):
    """Heavy use too tangled to pair into runs, such as several cooktop burners
    cycling at once: whatever is left far above the quiet level around it.
    Returns (Group, watts per second), or None when there is too little."""
    w = np.nan_to_num(rest).astype(np.float32)
    for g in groups:
        for r in g.runs:
            w[r.start : r.end] -= r.watts
    block = 1800
    low = np.array([np.percentile(w[i : i + block], 10) for i in range(0, len(w), block)])
    low = np.minimum(low, np.minimum(np.roll(low, 1), np.roll(low, -1)))
    above = w - np.repeat(low, block)[: len(w)]
    spans = []
    for a, b in runs(above > least):
        if spans and a - spans[-1][1] <= gap:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    used = np.where(above > least, above, 0)
    spans = [(a, b) for a, b in spans if b - a >= 60 and used[a:b].sum() > 0.05 * 3.6e6]
    if len(spans) < 10:
        return None
    out = np.zeros(len(w), np.float32)
    for a, b in spans:
        out[a:b] = used[a:b]
    minutes = np.array([b - a for a, b in spans]) / 60
    hours = np.array([time.localtime(start + int(a)).tm_hour for a, _ in spans])
    found = [Run(int(a), int(b), float(out[a:b].mean()), 1.0) for a, b in spans]
    meals = float(np.isin(hours, [7, 8, 11, 12, 13, 17, 18, 19]).mean())
    days = len(w) / 86400
    g = Group(found, float(np.median(out[out > 0])), float(np.median(minutes)), len(spans) / days,
              float(out.sum() / 3.6e6 / days), 1.0, 1.0,
              (np.bincount(hours, minlength=24) / len(spans)).round(3).tolist())
    if meals > 0.45:
        g.suggestions = [{"name": "Cooktop (several burners)", "score": 0.7,
                          "why": f"Heavy, fast-changing use of 240 V size, {meals:.0%} of it at meal times"}]
    return g, out


def discover(rest, history, known=(), skip=()):
    events = steps(rest)
    home = np.nan_to_num(history.mains)
    seen = lambda found: [r for r in found if shows(home, r.start, r.watts) and shows(home, r.end, -r.watts)]
    # One decoy above and one below, each standing for half the coincidences.
    decoys = seen(pair(rest, events, decoy=1.25))[::2] + seen(pair(rest, events, decoy=0.8))[::2]
    groups, loose = group(seen(pair(rest, events)), len(rest) / 86400, history.start, decoys)
    for g in groups:
        g.suggestions = suggest(g, history, known, skip)
    return groups, loose
