"""How much do scores depend on where the recording happens to start?

    uv run python docs/experiments/alignment.py

Scores the same eight test days (December 18-25) with 0 to 8 days of extra
history before them. Nothing else changes.
"""
import numpy as np

from nilm import check, data, train
from nilm.install import team

h = data.load("2026-12-10")
truth, t = train.build_truth(h), train.day_index(h, "2026-12-18")
real, test = train.cut_truth(truth, t, len(h)), h.mains[t:]
model = team(["b", "c1", "c3"])
keys = [x.key for x in model.targets]
print(f"{'extra history':>16}  mean  " + " ".join(f"{k[:9]:>9}" for k in keys) + "  dryer loads found (meter: 4.4, 6.6 kWh)")
rows = []
for before in (0, 600, 1800, 3000, 4096, 6 * 3600, 86400, 3 * 86400, t):
    watts, _ = model.predict(h.mains[t - before :])
    watts = watts[:, before:]
    f1 = []
    for i, x in enumerate(model.targets):
        ok = np.isfinite(test) & real.sure[i]
        f1.append(train.scores(watts[i][ok], real.watts[i][ok], x.on_watts, 8)["f1"])
    rows.append(f1)
    dryer = watts[keys.index("dryer")] + watts[keys.index("dryer_low")]
    loads = [round(ours, 1) for _, _, ours in check.dryer_loads(dryer, h.start + t)]
    print(f"{before:>14} s  {np.mean(f1):.2f}  " + " ".join(f"{x:9.2f}" for x in f1) + f"  {loads}", flush=True)
rows = np.array(rows)
print(f"{'lowest':>16}  {rows.mean(1).min():.2f}  " + " ".join(f"{x:9.2f}" for x in rows.min(0)))
print(f"{'highest':>16}  {rows.mean(1).max():.2f}  " + " ".join(f"{x:9.2f}" for x in rows.max(0)))
