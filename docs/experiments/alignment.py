"""How much do scores depend on where the recording happens to start?

    uv run python docs/experiments/alignment.py [YYYY-MM-DD]

Scores the days from that date on (by default the newest eight) with 0 to 8 days
of extra history before them. Nothing else changes.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nilm import data, train
from nilm.install import team

h = data.load()
truth, t = train.build_truth(h), train.day_index(h, train.split(h, test_from=(sys.argv[1:] or [None])[0])[1])
real, test = train.cut_truth(truth, t, len(h)), h.mains[t:]
model = team(["b", "c1", "c3"])
keys = [x.key for x in model.targets]
print(f"{'extra history':>16}  mean  " + " ".join(f"{k[:9]:>9}" for k in keys))
rows = []
for before in (0, 600, 1800, 3000, 4096, 6 * 3600, 86400, 3 * 86400, 8 * 86400):
    watts, _ = model.predict(h.mains[t - before :])
    watts = watts[:, before:]
    f1 = []
    for i, x in enumerate(model.targets):
        ok = np.isfinite(test) & real.sure[i]
        f1.append(train.scores(watts[i][ok], real.watts[i][ok], x.on_watts, len(test) / 86400)["f1"])
    rows.append(f1)
    print(f"{before:>14} s  {np.mean(f1):.2f}  " + " ".join(f"{x:9.2f}" for x in f1), flush=True)
rows = np.array(rows)
print(f"{'lowest':>16}  {rows.mean(1).min():.2f}  " + " ".join(f"{x:9.2f}" for x in rows.min(0)))
print(f"{'highest':>16}  {rows.mean(1).max():.2f}  " + " ".join(f"{x:9.2f}" for x in rows.max(0)))
