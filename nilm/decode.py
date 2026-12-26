"""Decide when fixed-power appliances were on from the jumps in home power.

A heating element is either off or at one known power. So its true on/off times
must line up with real jumps of that size, and home power can never be below
the sum of what is on. This weighs those facts against outside evidence (Sense's
opinion when making labels; the network's when predicting) over every possible
combination of appliances, and returns how likely each was to be on.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import detect

LEAST = 600  # W; smaller jumps are not used
NOISE = 40  # W; how far a jump may be off, plus 3% of its size
MISSED = 9.0  # cost of switching without a jump of the right size
SWITCH = 0.7  # cost of any switch
TOGETHER = 2.0  # extra cost of two appliances switching in the same moment
BELOW = 12.0  # cost of claiming more power than the home was drawing


@dataclass
class Element:
    key: str
    watts: float
    alone: float  # cost of leaving a jump of exactly this size unexplained:
    #               high when nothing else in the home is this size
    group: str = ""  # settings of one machine: only one can be on at a time


def moves(n):
    """Every combination of up to two switches, as (bits turned on, bits turned off)."""
    one = [(1 << i, 0) for i in range(n)] + [(0, 1 << i) for i in range(n)]
    two = [(a | c, b | d) for (a, b), (c, d) in combinations(one, 2) if not (a | b) & (c | d)]
    return [(0, 0)] + one + two


def decode(mains, elements, evidence, cap=4.0, tau=60.0, least=LEAST, noise=NOISE, missed=MISSED):
    """Probability each element is on, (elements, seconds).

    evidence: (elements, seconds) log-odds of being on from another source.
    """
    n, k = len(mains), len(elements)
    power = np.nan_to_num(mains)
    events = detect.steps(power, least=least)
    at = np.array([0] + [t for t, _ in events] + [n])
    size = np.array([c for _, c in events], float)
    watts = np.array([e.watts for e in elements], float)
    bits = (np.arange(1 << k)[:, None] >> np.arange(k)) & 1  # states x elements
    total = bits @ watts

    # Cost of each state in each stretch between jumps.
    sums = np.concatenate([np.zeros((k, 1)), np.cumsum(evidence, 1, dtype=np.float64)], 1)
    span = np.maximum(np.diff(at), 1)
    lean = (sums[:, at[1:]] - sums[:, at[:-1]]) / tau
    lean = np.clip(lean, -cap, cap).T  # stretches x elements
    low = np.array([np.percentile(power[a + 5 : b - 5], 5) if b - a > 16 else power[a:b].max(initial=0)
                    for a, b in zip(at[:-1], at[1:])])
    # log score up to a constant: evidence for the elements that are on
    fit = lean @ bits.T - BELOW * (total[None] * 0.95 - 60 > low[:, None])

    # Score of each kind of move at each jump.
    steps = moves(k)
    change = np.array([sum(watts[i] * (((on >> i) & 1) - ((off >> i) & 1)) for i in range(k)) for on, off in steps])
    count = np.array([bin(on | off).count("1") for on, off in steps])
    group = [e.group or e.key for e in elements]
    clash = np.array([any(b[i] and b[j] and group[i] == group[j] for i, j in combinations(range(k), 2)) for b in bits])
    swap = np.array([bool(on and off) and group[on.bit_length() - 1] == group[off.bit_length() - 1]
                     for on, off in steps])  # one machine changing setting
    sigma = noise + 0.03 * np.abs(change)
    miss = (size[:, None] - change[None]) / sigma[None]
    score = -np.minimum(0.5 * miss**2, missed) - SWITCH * count[None] - TOGETHER * ((count == 2) & ~swap)[None]
    # Doing nothing leaves the jump to some other appliance.
    near = np.abs(np.abs(size)[:, None] - watts[None]) < 2.5 * (noise + 0.03 * watts[None])
    alone = np.where(near, np.array([e.alone for e in elements])[None], 0.5).max(1)
    score[:, 0] = -alone

    fit = np.where(clash[None], -1e6, fit)

    states = np.arange(1 << k)
    legal = [((states & on) == 0) & ((states & off) == off) for on, off in steps]
    frm = [states[ok] for ok in legal]
    to = [(f | on) & ~off for f, (on, off) in zip(frm, steps)]

    def spread(v, s, back=False):
        out = np.full(len(states), -np.inf)
        for f, t, c in zip(frm, to, s):
            a, b = (t, f) if back else (f, t)
            out[b] = np.logaddexp(out[b], v[a] + c)
        return out

    m = len(fit)
    ahead, behind = np.zeros((m, 1 << k)), np.zeros((m, 1 << k))
    ahead[0] = fit[0] - 2.0 * bits.sum(1)
    for i in range(1, m):
        ahead[i] = spread(ahead[i - 1], score[i - 1]) + fit[i]
        ahead[i] -= ahead[i].max()
    for i in range(m - 2, -1, -1):
        behind[i] = spread(behind[i + 1] + fit[i + 1], score[i], back=True)
        behind[i] -= behind[i].max()
    p = ahead + behind
    p = np.exp(p - p.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return np.repeat((p @ bits).T, span, axis=1).astype(np.float32)


def levels(mains, on, watts, tolerance=0.12, unseen=None, swaps=()):
    """Watts for each on-run: its own measured jumps, or the usual size.

    With `unseen`, a run longer than that many seconds is dropped when neither
    end shows a believable jump: its own size, up to a third more (a motor often
    starts with the heater), or a change to or from another setting (`swaps`,
    in watts) of the same machine.
    """
    from .data import runs

    out, power = np.zeros(len(on), np.float32), np.nan_to_num(mains)
    for a, b in runs(on):
        jumps, seen = [], False
        for t, sign in ((a, 1), (b, -1)):
            if 12 <= t < len(power) - 12:
                j = sign * (np.median(power[t + 4 : t + 10]) - np.median(power[t - 10 : t - 4]))
                if abs(j - watts) < tolerance * watts:
                    jumps.append(j)
                seen |= 0.85 * watts < j < 1.33 * watts or any(abs(j - x) < 0.1 * abs(x) for x in swaps)
            else:
                seen = True  # cut off by the end of the recording: cannot tell
        if unseen and b - a > unseen and not seen:
            continue
        out[a:b] = np.mean(jumps) if jumps else watts
    return out
