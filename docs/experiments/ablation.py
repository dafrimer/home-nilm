"""What does each part of the finished model add?

    uv run python docs/experiments/ablation.py [YYYY-MM-DD]

Scores the days from that date on; by default the newest eight. The models must
not have seen them.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nilm import data, labels, train
from nilm.decode import decode
from nilm.install import team

h = data.load()
truth, t = train.build_truth(h), train.day_index(h, train.split(h, test_from=(sys.argv[1:] or [None])[0])[1])
mains, real = h.mains[t:], train.cut_truth(truth, t, len(h))
full = team(["b", "c1", "c3"])
keys = [x.key for x in full.targets]


def f1(watts):
    row = {}
    for i, x in enumerate(full.targets):
        j = [y.key for y in real.targets].index(x.key)
        ok = np.isfinite(mains) & real.sure[j]
        row[x.key] = train.scores(watts[i][ok], real.watts[j][ok], x.on_watts, len(mains) / 86400)["f1"]
    return row


def jumps_alone():
    """No network: every element is thought equally unlikely all the time."""
    fixed = [i for i, k in enumerate(keys) if k in labels.ELEMENTS]
    known, out = data.fill(mains), np.zeros((len(keys), len(mains)), np.float32)
    p = decode(known, labels.elements([keys[i] for i in fixed]), np.full((len(fixed), len(mains)), -0.65, np.float32))
    for i, q in zip(fixed, p):
        out[i] = labels.power(known, q > 0.5, keys[i])
    return out


rows = {"jumps alone": f1(jumps_alone())}
for name in ("b", "c1", "c3"):
    rows[f"{name} network"] = f1(team([name]).guess(mains)[0])
rows["team network"] = f1(full.guess(mains)[0])
full.notes["twice"] = False
rows["+ jumps"] = f1(full.predict(mains)[0])
full.notes["twice"] = True
rows["+ second look"] = f1(full.predict(mains)[0])
print(f"{'':<18}" + "".join(f"{r:>15}" for r in rows))
for k in keys:
    print(f"{k:<18}" + "".join(f"{r[k]:15.2f}" for r in rows.values()))
print(f"{'mean':<18}" + "".join(f"{np.mean(list(r.values())):15.2f}" for r in rows.values()))
