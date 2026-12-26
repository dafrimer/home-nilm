"""Turn Sense's own device readings into training labels we can defend.

Sense times appliances well but gets the watts of 240 V ones wrong: it reports
one leg, so half. Whenever Sense says a device switched, we look at how far the
whole home really moved, and use that ratio to correct and to rate the device.
"""
from dataclasses import dataclass

import numpy as np

from . import house
from .data import runs
from .decode import Element, decode, levels

EDGE_LAG = 9  # seconds from before a switch to after it has settled
SAMPLE = 6  # seconds averaged on each side


@dataclass
class Trust:
    scale: float  # multiply Sense's watts by this
    agreement: float  # share of switches the mains confirm, 0..1
    switches: int
    watts: float  # typical real watts when on
    kwh_per_day: float


def switch_steps(mains, w, floor=25.0):
    """(Sense drop, real drop) in watts for each time the device went fully off.

    Only switch-offs count: at switch-on Sense often climbs in stages while the
    real load jumps at once, which would inflate the ratio.
    """
    on = w[w > 10]
    if len(on) < 60:
        return np.empty((0, 2))
    threshold = max(floor, 0.3 * np.percentile(on, 90))
    jump = np.abs(w[EDGE_LAG:] - w[:-EDGE_LAG]) > threshold
    out = []
    for a, b in runs(jump):
        c = (a + b) // 2
        before, after = slice(c - SAMPLE, c), slice(c + EDGE_LAG, c + EDGE_LAG + SAMPLE)
        if c < SAMPLE or after.stop > len(w):
            continue
        level, left = np.median(w[before]), np.median(w[after])
        said, real = level - left, np.median(mains[before]) - np.median(mains[after])
        if said > threshold and left < 0.15 * level and np.isfinite(real):
            out.append((said, real))
    return np.array(out).reshape(-1, 2)


def rate(mains, w):
    steps = switch_steps(mains, w)
    days = len(w) / 86400
    if len(steps) < 8:
        return Trust(1.0, 0.0, len(steps), 0.0, float(w.sum() / 3.6e6 / days))
    ratio = steps[:, 1] / steps[:, 0]
    # The commonest ratio, not the average: other appliances switching at the
    # same moment add wild outliers in both directions.
    grid = np.arange(0.5, 3.0, 0.02)
    votes = [(np.abs(ratio - g) < 0.12 * g).sum() for g in grid]
    peak = grid[int(np.argmax(votes))]
    near = np.abs(ratio - peak) < 0.12 * peak
    scale = float(np.median(ratio[near]))
    if abs(scale - 1) < 0.12:  # within measurement error of right
        scale = 1.0
    return Trust(
        scale=scale,
        agreement=float((np.abs(ratio - scale) < 0.2 * scale).mean()),
        switches=len(steps),
        watts=float(np.median(w[w > 0.3 * np.percentile(w[w > 10], 90)]) * scale),
        kwh_per_day=float(w.sum() * scale / 3.6e6 / days),
    )


def rate_all(history):
    return {id: rate(history.mains, w) for id, w in history.devices.items()}


# Fixed-power appliances of this home: real watts, how odd an unexplained jump of
# that size would be (see decode.Element), and the meter's devices that hint at it.
ELEMENTS = {k: (a.watts, a.doubt, list(a.devices)) for k, a in house.FIXED.items()}
PART_OF = house.PART_OF  # other settings of the same machine
HINT_SECONDS = 150  # s of Sense's opinion that count as one full vote
UNSEEN = 1200  # s; no longer run is believed without a visible switch at either end


def elements(keys):
    return [Element(k, *ELEMENTS[k][:2], group=PART_OF.get(k, k)) for k in keys]


def power(mains, on, key):
    """Watts of a fixed-power appliance, given when it is thought to be on."""
    watts, whole = ELEMENTS[key][0], PART_OF.get(key, key)
    others = [watts - ELEMENTS[k][0] for k in ELEMENTS if k != key and PART_OF.get(k, k) == whole]
    return levels(mains, on, watts, unseen=UNSEEN, swaps=others)


def _around(on, seconds):
    """True within so many seconds of any True."""
    total = np.concatenate([[0], np.cumsum(on)])
    i = np.arange(len(on))
    return total[np.minimum(i + seconds + 1, len(on))] > total[np.maximum(i - seconds, 0)]


def from_jumps(history):
    """{key: (watts, sure)} for every fixed-power appliance.

    The jumps in home power decide; Sense only tips the balance. It invents
    short water heater runs, misses real ones, and gives up on long ones after
    exactly 2,209 s although the heater is still on.
    """
    hints = []
    for key, (watts, _, ids) in ELEMENTS.items():
        on = sum((history.devices[id] for id in ids if id in history.devices), np.zeros(len(history), np.float32))
        about = house.get(key)
        on = on > (about.hint_above or 0.15 * watts)
        if about.hint_near:
            on = _around(on, about.hint_near)
        # Small loads look alike by power alone, so there Sense counts for more.
        hints.append(np.where(on, 0.5, -0.65) * (2.5 if watts < 1400 else 1.0))
    if not hints:
        return {}
    p = decode(history.mains, elements(ELEMENTS), np.array(hints, np.float32), tau=HINT_SECONDS)
    return {key: (power(history.mains, q > 0.5, key), (q < 0.1) | (q > 0.9))
            for key, q in zip(ELEMENTS, p)}
