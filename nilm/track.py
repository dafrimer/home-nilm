"""Follow one device through the power that is left over, by its jumps.

A device is described by a Signature: the levels it runs at, such as a heater's
low and high. Given every jump in power, follow() finds the likeliest story of
when it switched on, changed setting and switched off. The same code follows
devices you taught the app and loads it found but nobody has named.
"""
from dataclasses import dataclass, field

import numpy as np

from .detect import SETTLE, jump, shows, steps

OTHER = 3.5  # cost of saying a jump belongs to something else
TOL = 15.0  # W of error always allowed for
SWITCH = 0.4  # cost of saying it is this device
LENGTH = 4.0  # cost per e-fold beyond the usual run length
LOST = 5.0  # cost of a switch-off nobody saw
BACK = 1800  # seconds before a switch-on whose lowest power tells what "off" looks like


@dataclass
class Signature:
    id: str
    levels: list  # watts at each setting, lowest first
    legs: list | None = None  # [[leg 1 watts, leg 2 watts]] per level, if known
    spread: float = 0.035  # typical relative error of a jump
    minutes: tuple | None = None  # (short, long) usual length of a run
    trust: float = 1.0  # share of its matches that are not coincidence, 0 to 1


@dataclass
class Event:
    t: int
    watts: float
    before: float  # power just before
    low: float  # lowest it stayed at since the previous jump
    legs: tuple | None = None
    real: bool = True  # home power jumped too
    doubt: float = 0.0  # added cost where a known appliance explains it as well


@dataclass
class Seen:
    start: int
    end: int | None  # None: still on
    parts: list = field(default_factory=list)  # [(start, end, watts)]
    cost: float = 0.0  # how badly the jumps fit; near 0 is a good match

    def watts(self, now):
        long = [(max((b if b is not None else now) - a, 1), w) for a, b, w in self.parts]
        return sum(s * w for s, w in long) / sum(s for s, _ in long)


def events(rest, mains=None, legs=None, least=45.0):
    """Jumps in what is left over. One that home power does not show too was
    made by an estimate changing its mind, so no device may claim it."""
    w = np.nan_to_num(rest)
    home = None if mains is None else np.nan_to_num(mains)
    out, seen = [], 0
    for t, change in steps(w, least):
        real = home is None or shows(home, t, change)
        part = w[seen + SETTLE : t - SETTLE + 1]
        before = float(np.median(w[max(0, t - 2 * SETTLE) : max(1, t - 2)]))
        pair = None
        if legs is not None and real:
            pair = tuple(jump(leg, t) for leg in legs)
            pair = pair if all(np.isfinite(pair)) else None
        out.append(Event(int(t), change, before, float(np.percentile(part, 10)) if len(part) else before, pair, real))
        seen = t
    return out


def one_sided(pair):
    """0 or 1 when a jump, given per half of the 240 V supply, is all on that
    half; None otherwise. Only 120 V devices can do this."""
    big = int(abs(pair[1]) > abs(pair[0]))
    return big if abs(pair[1 - big]) < 60 + 0.12 * abs(pair[big]) and abs(pair[big]) > 45 else None


def side_events(legs, side, known=None, least=45.0):
    """Jumps on one half of the supply. The other half is taken away, which
    hides every 240 V appliance, so no estimate has to be waited for.
    known: watts per second of the 120 V appliances the model knows."""
    w = np.nan_to_num(legs[side] - legs[1 - side])
    out, seen = [], 0
    for t, change in steps(w, least):
        part = w[seen + SETTLE : t - SETTLE + 1]
        before = float(np.median(w[max(0, t - 2 * SETTLE) : max(1, t - 2)]))
        pair = tuple(jump(leg, t) for leg in legs)
        hangs = one_sided(pair) if all(np.isfinite(pair)) else None
        # On neither half alone: something at 240 V changed at the same moment.
        doubt = 0.0 if hangs == side else 1.5
        if known is not None and t + 12 < len(w):
            other = float(np.median(known[t + 6 : t + 12]) - np.median(known[max(0, t - 12) : max(1, t - 5)]))
            doubt += 2.5 if abs(other - change) < 0.25 * abs(change) else 0.0
        out.append(Event(int(t), change, before, float(np.percentile(part, 10)) if len(part) else before,
                         pair if hangs == side else None, hangs != 1 - side, doubt))
        seen = t
    return out


def low_since(w, found):
    """Lowest power in the last minute, but only since the last jump settled."""
    since = max(len(w) - 60, found[-1].t + SETTLE if found else 0)
    part = w[min(since, len(w) - 5) :]
    return float(np.nanpercentile(part, 10)) if np.isfinite(part).any() else None


def side_of(sig):
    """Which half of the supply a device hangs on, or None for 240 V or unknown."""
    return one_sided(sig.legs[-1]) if sig.legs else None


def _miss(sig, e, i, j):
    """Squared mismatch between a jump and the device going from level i to j."""
    a, b = (0.0 if i == 0 else sig.levels[i - 1]), (0.0 if j == 0 else sig.levels[j - 1])
    want = b - a
    if not e.real or want * e.watts <= 0:
        return np.inf
    size = max(TOL, sig.spread * abs(want))
    z = ((e.watts - want) / size) ** 2
    if sig.legs and e.legs:  # which side of the 240 V supply it hangs on
        a = np.zeros(2) if i == 0 else np.array(sig.legs[i - 1])
        b = np.zeros(2) if j == 0 else np.array(sig.legs[j - 1])
        z += float((((np.array(e.legs) - (b - a)) / (2 * size + 10)) ** 2).sum())
    return z


def _length(sig, seconds):
    if not sig.minutes:
        return 0.0
    short, long = (60 * m for m in sig.minutes)
    return LENGTH * max(0.0, np.log(short / max(seconds, 1)), np.log(seconds / long))


@dataclass
class _Path:
    cost: float
    runs: tuple = ()  # finished, as a linked list
    start: int = 0
    begun: float = 0.0  # cost when this run began
    floor: float = -np.inf  # power may not fall below this while it is on
    parts: tuple = ()
    since: int = 0
    off: float = -np.inf  # lowest power shortly before it came on, without the other side's part


def follow(sig, found, last=None, low=None, side=False):
    """([Seen], certainty). A run without an end is still on; certainty says how
    much better "on" explains the jumps than "off" (or, if off, the reverse).
    side: found comes from side_events, where power has no quiet level."""
    n = len(sig.levels)
    paths = [_Path(0.0)] + [None] * n
    # The home never draws less than its quiet level, so what is on comes on top.
    quiet = np.percentile([e.low for e in found], 2) if len(found) > 50 else 0.0
    least = [-np.inf if side else quiet + 0.85 * w - 40 for w in [0.0] + sig.levels]

    # Power without the jumps this device cannot have made, to compare over time.
    shift, others = 0.0, []
    for e in found:
        others.append(shift)
        shift += 0.0 if e.real else e.watts
    at, lows = np.array([e.t for e in found]), np.array([e.low for e in found]) - np.array(others)

    def quietest(k, before):
        """Lowest power in the half hour up to jump k."""
        return float(min([before - others[k], *lows[np.searchsorted(at, at[k] - BACK) : k + 1]]))

    def close(p, level, t, extra):
        run = Seen(p.start, t, list(p.parts) + [(p.since, t, sig.levels[level - 1])], p.cost + extra - p.begun)
        return _Path(p.cost + extra, (p.runs, run))

    def faded(paths, low, t, shift):
        """Power sank below what the device needs, so it must have gone off."""
        out = list(paths)
        for s in range(1, n + 1):
            p = paths[s]
            level = sig.levels[s - 1]
            back = level >= 300 and low - shift < p.off + 0.6 * level - 40 if p else False
            if p and (back or low < max(p.floor, least[s])):
                q = close(p, s, t, LOST)
                out[s] = None
                if q.cost < out[0].cost:
                    out[0] = q
        return out

    seen = 0
    for k, e in enumerate(found):
        paths = faded(paths, e.low if e.t > seen + 2 * SETTLE else np.inf, seen, others[k])
        new = [None] * (n + 1)

        def offer(s, p):
            if new[s] is None or p.cost < new[s].cost:
                new[s] = p

        for s, p in enumerate(paths):
            if p is None:
                continue
            offer(s, _Path(p.cost + OTHER, p.runs, p.start, p.begun,
                           p.floor + min(0.0, e.watts), p.parts, p.since, p.off))
            for j in range(n + 1):
                if j == s:
                    continue
                z = _miss(sig, e, s, j)
                if z > 14:
                    continue
                cost = SWITCH + z / 2 + e.doubt
                if j == 0:
                    offer(0, close(p, s, e.t, cost + _length(sig, e.t - p.start)))
                    continue
                level = sig.levels[j - 1]
                if s == 0:
                    offer(j, _Path(p.cost + cost, p.runs, e.t, p.cost, e.before + 0.85 * level - 12, (), e.t,
                                   quietest(k, e.before)))
                else:
                    was = sig.levels[s - 1]
                    offer(j, _Path(p.cost + cost, p.runs, p.start, p.begun, p.floor + 0.85 * (level - was),
                                   p.parts + ((p.since, e.t, was),), e.t, p.off))
        paths, seen = new, e.t
    if low is not None:
        paths = faded(paths, low, seen, shift)
    if last is not None and sig.minutes:  # on for longer than it ever is?
        for p in paths[1:]:
            if p:
                p.cost += LENGTH * max(0.0, np.log(max(last - p.start, 1) / (60 * sig.minutes[1])))
    on = min((s for s in range(1, n + 1) if paths[s]), key=lambda s: paths[s].cost, default=None)
    best, state = paths[0], 0
    if on and paths[on].cost < best.cost + OTHER:
        # Being on is only one unexplained jump ahead of never having switched.
        if paths[on].cost < best.cost:
            best, state = paths[on], on
    margin = (paths[0].cost - paths[on].cost if state else (paths[on].cost if on else paths[0].cost + 9) - paths[0].cost)
    runs, link = [], best.runs
    while link:
        link, run = link
        runs.append(run)
    runs.reverse()
    if state:
        runs.append(Seen(best.start, None, list(best.parts) + [(best.since, None, sig.levels[state - 1])],
                         best.cost - best.begun))
    return runs, float(margin)


def of_group(id, watts, runs):
    """Signature of a found load, from its (start, end, watts) runs."""
    w = np.array([r[2] for r in runs])
    m = np.array([max(r[1] - r[0], 3) for r in runs]) / 60
    spread = float(np.clip(1.5 * np.median(np.abs(w - np.median(w))) / np.median(w), 0.03, 0.05))
    return Signature(id, [float(np.median(w)) if len(w) else watts], None, spread,
                     tuple(np.percentile(m, [5, 95])))


def share_out(stories):
    """Give each switch-on to the device it fits best.

    stories: {id: [Seen]}. Returns {id: [(Seen, rivals)]}, where rivals are the
    ids of devices the same jump would also have suited.
    """
    claims, at = [], None
    for r, id in sorted(((r, id) for id, runs in stories.items() for r in runs), key=lambda c: c[0].start):
        if at is None or r.start > at + 4:
            claims.append([])
            at = r.start
        claims[-1].append((r.cost, id, r))
    out = {id: [] for id in stories}
    for same in claims:
        same.sort(key=lambda c: c[0])
        cost, id, run = same[0]
        out[id].append((run, [i for c, i, _ in same[1:] if c < cost + 1.5]))
    for runs in out.values():
        runs.sort(key=lambda r: r[0].start)
    return out


def trust(sig, found):
    """How much of what follow() finds is real: a device of a slightly different
    size, which nobody owns, should be found far less often."""
    runs, _ = follow(sig, found)
    if not runs:
        return 0.0, runs
    fakes = 0.0
    for scale in (0.8, 1.25):
        legs = [[scale * x for x in pair] for pair in sig.legs] if sig.legs else None
        fake = Signature(sig.id, [scale * w for w in sig.levels], legs, sig.spread, sig.minutes)
        fakes += len(follow(fake, found)[0]) / 2
    return round(max(0.0, 1 - fakes / len(runs)), 2), runs


def jumps_of(run):
    """The seconds at which this run switched."""
    return [a for a, _, _ in run.parts] + ([run.end] if run.end is not None else [])


def draw(runs, n):
    """Watts per second from a list of Seen."""
    w = np.zeros(n, np.float32)
    for r in runs:
        for a, b, level in r.parts:
            w[a : n if b is None else b] = level
    return w
