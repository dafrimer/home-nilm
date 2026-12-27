"""Load the downloaded history as one continuous per-second timeline."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("NILM_DATA", ROOT / "data"))
MODELS = Path(os.environ.get("NILM_MODELS", ROOT / "models"))
HIST = DATA / "hist"
TRUTH = DATA / "ha" / "truth.json"  # real meters to compare with, if you have any
DAY = 86400
NO_DATA = -32768


@dataclass
class History:
    start: int  # unix time of the first second
    mains: np.ndarray  # watts used by the home; NaN where Sense has nothing
    solar: np.ndarray
    devices: dict  # Sense device id -> watts as Sense reported them
    names: dict

    def __len__(self):
        return len(self.mains)

    @property
    def times(self):
        return self.start + np.arange(len(self))


def _mean(pair):
    """Average the [min, max] columns; missing becomes NaN."""
    out = pair.astype(np.float32).mean(1)
    out[(pair == NO_DATA).any(1)] = np.nan
    return out


def load(first=None, last=None, folder=HIST):
    """Every saved day between two dates (YYYY-MM-DD, inclusive)."""
    files = [f for f in sorted(folder.glob("20??-??-??.npz"))
             if (not first or f.stem >= first) and (not last or f.stem <= last)]
    if not files:
        raise FileNotFoundError(f"no history in {folder}; download some first (for Sense: sense_history.py)")
    days = [(int(z["start"]), z) for z in map(np.load, files)]
    start = days[0][0]
    n = days[-1][0] + DAY - start
    mains, solar = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
    devices = {}
    for t, z in days:
        at = slice(t - start, t - start + DAY)
        mains[at] = _mean(z["mains"][:, :2])
        if z["mains"].shape[1] >= 4:
            solar[at] = _mean(z["mains"][:, 2:4])
        for key in z.files:
            if key.startswith("dev_"):
                w = devices.setdefault(key[4:], np.zeros(n, np.float32))
                w[at] = np.nan_to_num(np.maximum(_mean(z[key]), 0))
    names = {d["id"]: d["name"] for d in json.loads((folder / "devices.json").read_text())}
    return History(start, mains, solar, devices, names)


def fill(w):
    """Missing power replaced by a believable level: the home's usual quiet
    draw near the gap. Zero would look like nothing the network ever saw."""
    out = np.array(w, np.float32)
    seen = np.isfinite(out)
    if seen.all() or not seen.any():
        return np.nan_to_num(out)
    for a, b in runs(~seen):
        near = np.concatenate([out[max(0, a - 1800) : a], out[b : b + 1800]])
        near = near[np.isfinite(near)]
        out[a:b] = np.percentile(near, 20) if len(near) else np.nanpercentile(w, 20)
    return out


def runs(mask):
    """Start and end (exclusive) of each stretch of True."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return edge.reshape(-1, 2)


def hourly_kwh(w, start):
    """kWh in each clock hour, as {unix hour start: kWh}. start must be on the hour."""
    n = len(w) // 3600
    sums = np.nan_to_num(w[: n * 3600]).reshape(n, 3600).sum(1) / 3.6e6
    return {start + 3600 * i: float(s) for i, s in enumerate(sums)}


def meter_hours(name):
    """Energy a real meter logged per hour, from Home Assistant: {hour: kWh}."""
    rows = json.loads(TRUTH.read_text())["hourly"][name]
    out, before = {}, None
    for t, _, _, _, _, total in rows:
        if total is None:
            continue
        if before is not None and total >= before[1] and t - before[0] == 3600:
            out[int(t)] = total - before[1]
        before = (t, total)
    # A stalled integration keeps repeating its last value, which would look
    # like an unused appliance, so trust only up to the last real change.
    last = max((t for t, kwh in out.items() if kwh > 0), default=0)
    return {t: kwh for t, kwh in out.items() if t <= last}
