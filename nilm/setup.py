"""Write a first house.toml from your meter's history.

    uv run python -m nilm.setup

Needs a meter that names devices itself, as Sense does. For each device it looks
at how far home power really moved whenever that device switched, which shows
whether it always draws the same power, how much, and whether the meter reports
it at half. Read the result through before training: house.example.toml explains
the fields.
"""
import argparse
import json

import numpy as np

from . import data, detect, house, labels
from .store import slug

LEAST_KWH = 0.03  # a day; less than this is not worth learning
LEAST_SWITCHES = 8
AGREE = 0.35  # share of switches home power must confirm


def describe(history, id):
    """house.toml fields for one device of the meter, or a reason to leave it out."""
    w, name = history.devices[id], history.names.get(id, id)
    if detect.NOT_A_NAME.match(name):
        return None, "the meter does not know what it is either"
    r = labels.rate(history.mains, w)
    if r.kwh_per_day < LEAST_KWH:
        return None, f"uses only {r.kwh_per_day:.3f} kWh a day"
    steps = labels.switch_steps(history.mains, w)
    if len(steps) < LEAST_SWITCHES:
        return None, f"switched only {len(steps)} times"
    real = steps[np.abs(steps[:, 1] / steps[:, 0] - r.scale) < 0.2 * r.scale, 1]
    size = float(np.median(real)) if len(real) else 0.0
    same = np.abs(real - size) < 0.05 * size
    # An element always draws the same power. Many jumps of one large size are proof
    # by themselves, even from a meter that also invents runs.
    fixed = size >= 900 and same.mean() >= 0.7 and same.sum() >= 15
    if r.agreement < AGREE and not (fixed and size > 2000):
        return None, f"home power confirms only {r.agreement:.0%} of its switches"
    fields = {"name": name, "devices": [id]}
    if fixed:
        fields |= {"watts": round(size / 10) * 10, "doubt": 5.0 if size > 4000 else 3.0 if size > 2000 else 1.5}
    if r.scale > 1.6 or size > 2000:
        fields["double"] = True
        if not fixed:
            fields["twice"] = True
    runs = data.runs(w > max(15.0, 0.15 * r.watts / r.scale))
    if len(runs) > 1:
        rests, lasts = runs[1:, 0] - runs[:-1, 1], runs[:, 1] - runs[:, 0]
        # Many short rests: one use that switches on and off, as an oven does.
        if r.agreement > 0.5 and (rests < 600).mean() > 0.4:
            fields["pause"] = int(np.clip(np.percentile(rests[rests < 600], 95) * 1.5, 20, 900))
        fields["shortest"] = int(np.clip(np.percentile(lasts, 10) / 2, 8, 300))
    return fields, f"{r.kwh_per_day:.1f} kWh a day, {r.agreement:.0%} of {r.switches} switches confirmed"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=house.FILE, type=type(house.FILE))
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists already; move it away first, or give another --out")
    h, text, used = data.load(), ["# Written by nilm.setup. house.example.toml explains every field.\n"], set()
    for id in sorted(h.devices, key=lambda i: -h.devices[i].sum()):
        fields, why = describe(h, id)
        print(f"{'keep' if fields else 'skip'}  {h.names.get(id, id):<28} {why}")
        if not fields:
            continue
        key, n = slug(fields["name"]), 2
        while key in used:
            key, n = f"{slug(fields['name'])}_{n}", n + 1
        used.add(key)
        text.append("\n".join([f"[{key}]  # {why}"] + [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in fields.items()]) + "\n")
    if not used:
        raise SystemExit("Your meter names no device clearly enough. The app still works without this file.")
    a.out.write_text("\n".join(text), encoding="utf-8", newline="\n")
    house.load(a.out)
    print(f"\nWrote {len(used)} appliances to {a.out}")


if __name__ == "__main__":
    main()
