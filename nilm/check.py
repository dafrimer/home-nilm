"""Check a model against measurements that Sense had no part in.

    uv run python -m nilm.check current

Optional. Uses a dryer's own energy meters and a thermostat, exported from Home
Assistant by ha_export.py. None of them is used in training. It expects
appliances called heat_pump and dryer in house.toml.
"""
import argparse
import json

import numpy as np

from . import data, house, train
from .model import Model


def _recent(name):
    return json.loads(data.TRUTH.read_text())["recent"][name]


def dryer_loads(watts, start):
    """[(unix start, metered kWh, estimated kWh)] per load on the newer meter."""
    readings = [(t, float(x)) for t, x in _recent("dryer_kwh_new") if str(x).replace(".", "", 1).isdigit()]
    running, out, begun = _recent("dryer_running"), [], None
    for t, state in running:
        if state == "on" and begun is None:
            begun = t
        elif state == "off" and begun is not None:
            before = [x for u, x in readings if u <= begun]
            after = [x for u, x in readings if u <= t + 1200]
            a, b = int(begun - start), int(t - start)
            if before and a >= 0 and b <= len(watts):
                out.append((begun, after[-1] - before[-1], float(watts[a:b].sum() / 3.6e6)))
            begun = None
    return out


def thermostat(watts, mains, start):
    """How the heat pump estimate lines up with the thermostat calling for heat."""
    states = [(t, s) for t, s in _recent("thermostat") if s]
    heat, known = np.zeros(len(watts), bool), np.zeros(len(watts), bool)
    for (a, s), (b, _) in zip(states, states[1:]):
        part = slice(max(0, int(a - start)), max(0, int(b - start)))
        known[part], heat[part] = True, s == "heating"
    known &= np.isfinite(mains)
    on, best = watts > 150, (0.0, 0)
    for lag in range(0, 181, 20):  # the compressor follows the call for heat
        h = np.roll(heat, lag)
        best = max(best, (float(2 * (h & on & known).sum() / max((h & known).sum() + (on & known).sum(), 1)), lag))
    return {"f1": best[0], "lag_s": best[1], "days": float(known.sum() / 86400)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--from", dest="first", help="YYYY-MM-DD: only days the model was not trained on; default: the newest 8 days")
    a = ap.parse_args()
    if not data.TRUTH.exists():
        raise SystemExit(f"Nothing to compare with: {data.TRUTH} is missing, see ha_export.py")
    h = data.load(a.first or train.split(data.load())[1])
    home = data.hourly_kwh(h.mains, h.start)
    own = sum(h.devices[d] for d in house.get("heat_pump").devices if d in h.devices)
    print("The meter's own heat pump reading:", thermostat(own, h.mains, h.start))
    for name in a.models:
        m = Model.load(train.MODELS / f"{name}.pt")
        est, keys = m.estimate(h.mains), [t.key for t in m.shown]
        dryer = est[keys.index("dryer")]
        print(f"\n{name}\n  heat pump against thermostat:", thermostat(est[keys.index("heat_pump")], h.mains, h.start))
        print("  dryer against its older meter, by day:", train.against_meter(dryer, h.start, home))
        print("  dryer loads on its newer meter (metered, estimated kWh):",
              [(round(x, 1), round(y, 2)) for _, x, y in dryer_loads(dryer, h.start)])


if __name__ == "__main__":
    main()
