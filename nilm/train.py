"""Train the appliance model on downloaded history.

    uv run python -m nilm.train --name v1

Splits by date: the newest weeks are never seen in training, so the scores say
how it does on days that had not happened yet.
"""
import argparse
import copy
import json
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import data, house, labels, store
from .model import WINDOW, Model, Net, Target, default_device, features, fold

MODELS = data.ROOT / "models"
TEST_DAYS, VALIDATE_DAYS = 8, 4  # the newest days, held back unless you say otherwise

# What the network learns. Those in labels.ELEMENTS get their labels from jumps in
# home power; the rest use the meter's own readings, scaled to what the home really drew.
APPLIANCES = {k: (a.name, list(a.devices)) for k, a in house.APPLIANCES.items()}


@dataclass
class Truth:
    targets: list
    watts: np.ndarray  # (targets, seconds), real power
    sure: np.ndarray  # False where the label is doubtful and must be ignored


def build_truth(history, chosen=APPLIANCES, marks=()):
    """What each appliance really used. marks: runs you called right or wrong (store.marks)."""
    jumps = labels.from_jumps(history)
    targets, rows, sures = [], [], []
    for key, (name, ids) in chosen.items():
        if key in jumps:
            w, sure = jumps[key]
            typical = float(labels.ELEMENTS[key][0])
            on_watts = 0.5 * typical
        else:
            w, sure = np.zeros(len(history), np.float32), np.ones(len(history), bool)
            for id in ids:
                if id in history.devices:
                    w += history.devices[id] * labels.rate(history.mains, history.devices[id]).scale
            typical = float(np.percentile(w[w > 15], 75)) if (w > 15).any() else 0.0
            on_watts = max(15.0, 0.15 * typical)
        if (w > on_watts).sum() < 600:
            continue
        targets.append(Target(key, name, typical, on_watts))
        rows.append(w)
        sures.append(sure)
    truth = Truth(targets, np.stack(rows), np.stack(sures))
    for mark in marks:
        apply_mark(truth, history, mark)
    return truth


def apply_mark(truth, history, mark):
    """Your word on one run goes over the meter's."""
    a, b = (int(np.clip(mark[k] - history.start, 0, len(history))) for k in ("start", "end"))
    mine = [i for i, t in enumerate(truth.targets) if mark["id"] in (t.key, house.PART_OF.get(t.key))]
    if b <= a or not mine:
        return
    if mark["verdict"] == "wrong":
        truth.watts[mine, a:b], truth.sure[mine, a:b] = 0, True
    elif not any((truth.watts[i, a:b] > truth.targets[i].on_watts).mean() > 0.3 for i in mine):
        # The labels missed it. Pauses inside a run are fine, so only a miss is filled in.
        i = min(mine, key=lambda i: abs(truth.targets[i].scale - mark["watts"]))
        truth.watts[i, a:b], truth.sure[i, a:b] = mark["watts"], True
        for edge in (a, b):  # when exactly it switched is less certain
            truth.sure[i, max(0, edge - 15) : edge + 15] = False


def day_index(history, date):
    t = np.datetime64(date + "T08:00:00").astype("datetime64[s]").astype(int)
    return int(np.clip(t - history.start, 0, len(history)))


def split(history, validate_from=None, test_from=None):
    """(first validation date, first test date) as text, by default the newest days."""
    end = np.datetime64(history.start + len(history), "s").astype("datetime64[D]")
    test = test_from or str(end - TEST_DAYS)
    return validate_from or str(np.datetime64(test) - VALIDATE_DAYS), test


def scores(pred, true, on_watts, days):
    p, t = pred > on_watts, true > on_watts
    hit = float((p & t).sum())
    err = float(np.abs(pred - true).sum())
    total = float(true.sum())
    return {
        "f1": 2 * hit / max(float(p.sum() + t.sum()), 1),
        "precision": hit / max(float(p.sum()), 1), "recall": hit / max(float(t.sum()), 1),
        "mae": err / len(true),
        "energy_ok": 1 - err / max(2 * total, 1),  # share of energy put in the right second
        "kwh_day": total / 3.6e6 / days, "kwh_day_pred": float(pred.sum()) / 3.6e6 / days,
    }


def table(targets, results):
    lines = [f"{'':<30}{'F1':>6}{'prec':>6}{'rec':>6}{'MAE W':>8}{'energy':>8}{'kWh/d':>8}{'pred':>8}"]
    for t, r in zip(targets, results):
        lines.append(f"{t.name:<30}{r['f1']:6.2f}{r['precision']:6.2f}{r['recall']:6.2f}{r['mae']:8.1f}"
                     f"{r['energy_ok']:8.0%}{r['kwh_day']:8.2f}{r['kwh_day_pred']:8.2f}")
    return "\n".join(lines)


def cut_truth(truth, a, b):
    """The part of the truth between two seconds."""
    return Truth(truth.targets, truth.watts[:, a:b], truth.sure[:, a:b])


def evaluate(model, mains, truth):
    watts, _ = model.predict(mains)
    real = np.isfinite(mains)
    out = []
    for i, t in enumerate(model.targets):
        ok = real & truth.sure[i]
        out.append(scores(watts[i][ok], truth.watts[i][ok], t.on_watts, len(mains) / 86400))
    return out, watts


def against_meter(watts, start, home_kwh, name="dryer_kwh"):
    """Compare with an appliance's own meter, which training never sees.

    By day, because the dryer sometimes posts energy hours late; a day on which
    it claims more than the whole home used in some hour is left out.
    """
    meter, ours, days = data.meter_hours(name), data.hourly_kwh(watts, start), {}
    for hour, kwh in meter.items():
        if hour in ours:
            d = days.setdefault((hour - 8 * 3600) // 86400, [0.0, 0.0, True, 0])
            d[0] += kwh
            d[1] += ours[hour]
            d[2] &= kwh <= home_kwh[hour] + 0.1
            d[3] += 1
    good = np.array([d[:2] for d in days.values() if d[2] and d[3] >= 20]).reshape(-1, 2)
    if len(good) < 3:
        return None
    return {"days": len(good), "meter_kwh": float(good[:, 0].sum()), "kwh": float(good[:, 1].sum()),
            "off_by_per_day": float(np.abs(good[:, 0] - good[:, 1]).mean()),
            "corr": float(np.corrcoef(good.T)[0, 1])}


class Batches:
    """Random windows, half of them placed on a randomly chosen appliance's run,
    so that rare appliances are seen as often as common ones."""

    def __init__(self, mains, truth, device, mix=0.0, seed=0, window=WINDOW, clean=0.5, stretch=0.0):
        self.window, self.stretch = window, stretch
        self.clean = clean
        self.fixed = [i for i, t in enumerate(truth.targets) if t.key in labels.ELEMENTS]
        self.x = torch.tensor(data.fill(mains), device=device)
        self.y = torch.tensor(truth.watts, device=device)
        self.ok = torch.tensor(truth.sure & np.isfinite(mains)[None], device=device)
        self.on = torch.tensor([t.on_watts for t in truth.targets], device=device)[None, :, None]
        self.runs = [data.runs(truth.watts[i] > t.on_watts) for i, t in enumerate(truth.targets)]
        self.last = len(mains) - int(self.window * (1 + stretch)) - 1
        self.rng = np.random.default_rng(seed)
        self.mix, self.device = mix, device

    def near(self, i):
        a, b = self.runs[i][self.rng.integers(len(self.runs[i]))]
        return int(np.clip(self.rng.integers(a - self.window + 60, b), 0, self.last))

    def cut(self, starts):
        # Play each window a little faster or slower: no two cycles are equally long.
        pace = 1 + self.stretch * (2 * torch.rand(len(starts), 1, device=self.device) - 1)
        at = torch.tensor(starts, device=self.device)[:, None] + (torch.arange(self.window, device=self.device) * pace).long()
        return (self.x[at], self.y[:, at].transpose(0, 1).clone(), self.ok[:, at].transpose(0, 1).clone())

    def next(self, size):
        n = len(self.runs)
        have = [i for i in range(n) if len(self.runs[i])]
        starts = [self.near(self.rng.choice(have)) if j % 2 else int(self.rng.integers(self.last))
                  for j in range(size)]
        x, y, ok = self.cut(starts)
        # Drop other days' runs on top: loads hide each other most when busy.
        for j in np.flatnonzero(self.rng.random(size) < self.mix):
            for i in self.rng.choice(have, self.rng.integers(1, 4), replace=False):
                _, other, fine = self.cut([self.near(i)])
                o = other[0, i]
                if fine[0, i].all() and ok[j, i].all() and not (y[j, i] > self.on[0, i]).any():
                    x[j] += o
                    y[j, i] += o
        # The model looks twice: the second time with fixed-power appliances
        # taken away. Show it both kinds of view.
        for j in np.flatnonzero(self.rng.random(size) < self.clean):
            x[j] -= y[j, self.fixed].sum(0)
            y[j, self.fixed] = 0
        # Mains voltage drifts, and the home's background load varies.
        gain = 1 + 0.03 * torch.randn(size, 1, device=self.device).clamp(-2, 2)
        x = x * gain + 300 * torch.rand(size, 1, device=self.device)
        return x, y * gain[:, None], ok


def train(name, mains, truth, val, steps=6000, batch=24, width=48, lr=1e-3, mix=0.6,
          every=1000, seed=0, window=WINDOW, clean=0.5, keep_last=False, drop=0.0, stretch=0.0,
          log=lambda s: print(s, flush=True)):
    device = default_device()
    torch.manual_seed(seed)
    targets = truth.targets
    net = Net(len(targets), width).to(device)
    net.drop.p = drop
    ema = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    batches = Batches(mains, truth, device, mix, seed, window, clean, stretch)
    scale = torch.tensor([t.scale for t in targets], device=device)[None, :, None]
    best, best_score, started = None, -1.0, time.time()
    for step in range(1, steps + 1):
        x, y, ok = batches.next(batch)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            w, on = net(features(x))
        w, on = w.float(), on.float()
        is_on = (y > batches.on).float()
        watts = nn.functional.smooth_l1_loss(w, y / scale, reduction="none", beta=0.1)
        state = nn.functional.binary_cross_entropy_with_logits(on, is_on, reduction="none")
        loss = ((watts * 2 + state) * ok).sum() / ok.sum()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        plan.step()
        with torch.no_grad():
            for a, b in zip(ema.parameters(), net.parameters()):
                a.lerp_(b, 0.002 if step > 500 else 0.05)
        if step % every == 0 or step == steps:
            result, _ = evaluate(Model(ema, targets, width, {"twice": clean > 0}, window), *val)
            score = float(np.mean([r["f1"] + max(r["energy_ok"], 0) for r in result if r["kwh_day"] > 0]))
            log(f"{name} step {step}: loss {loss.item():.4f}  score {score:.3f}  F1 "
                + " ".join(f"{t.key}={r['f1']:.2f}" for t, r in zip(targets, result))
                + f"  ({time.time() - started:.0f} s)")
            if score > best_score or keep_last:
                best, best_score = copy.deepcopy(ema), score
    return Model(best.eval(), targets, width, {"name": name, "score": best_score, "twice": clean > 0}, window)


def report(model, mains, truth, start):
    """Print scores for unseen days and return them by appliance as shown in the app."""
    result, watts = evaluate(model, mains, truth)
    print(table(truth.targets, result))
    ours, real = fold(truth.targets, watts), fold(truth.targets, truth.watts)
    sure = fold(truth.targets, ~truth.sure) == 0
    out = {}
    for t, p, y, ok in zip(model.shown, ours, real, sure & np.isfinite(mains)):
        out[t.key] = scores(p[ok], y[ok], t.on_watts, len(mains) / 86400)
        meter = house.get(t.key).meter
        if meter and data.TRUTH.exists():
            home = data.hourly_kwh(mains, start)
            out[t.key]["meter"] = against_meter(p, start, home, meter)
            print(f"{t.name} against its own meter:", out[t.key]["meter"])
            print("Its labels against the meter:", against_meter(y, start, home, meter))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v1")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--mix", type=float, default=0.6)
    ap.add_argument("--clean", type=float, default=0.5, help="share of windows shown without fixed-power appliances")
    ap.add_argument("--drop", type=float, default=0.0, help="dropout, against memorising")
    ap.add_argument("--stretch", type=float, default=0.0, help="how much faster or slower to play windows")
    ap.add_argument("--everything", action="store_true",
                    help="train on all days for daily use; the scores then say nothing about new days")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validate-from", help=f"YYYY-MM-DD; default: {VALIDATE_DAYS} days before the test")
    ap.add_argument("--test-from", help=f"YYYY-MM-DD; default: the newest {TEST_DAYS} days")
    a = ap.parse_args()
    if not APPLIANCES:
        raise SystemExit("No house.toml yet. Run: uv run python -m nilm.setup")
    h = data.load()
    a.validate_from, a.test_from = split(h, a.validate_from, a.test_from)
    db = store.connect()
    truth = build_truth(h, marks=store.marks(db))
    db.close()
    print(f"labels ready, {len(truth.targets)} appliances", flush=True)
    v, t = day_index(h, a.validate_from), day_index(h, a.test_from)
    print(f"{v / 86400:.0f} days to train, {(t - v) / 86400:.0f} to validate, {(len(h) - t) / 86400:.0f} to test")
    end = len(h)
    used = end if a.everything else v
    model = train(a.name, h.mains[:used], cut_truth(truth, 0, used), (h.mains[v:t], cut_truth(truth, v, t)),
                  a.steps, a.batch, a.width, mix=a.mix, window=a.window, clean=a.clean, seed=a.seed, keep_last=a.everything,
                  drop=a.drop, stretch=a.stretch)
    print("\nTest days (" + ("used in training!" if a.everything else "never seen") + "):")
    test = report(model, h.mains[t:], cut_truth(truth, t, end), h.start + t)
    MODELS.mkdir(exist_ok=True)
    model.notes |= {"test": test, "test_from": a.test_from, "everything": a.everything,
                    "seen_until": h.start + (end if a.everything else t)}
    model.save(MODELS / f"{a.name}.pt")
    (MODELS / f"{a.name}.json").write_text(json.dumps(model.notes, indent=1))


if __name__ == "__main__":
    main()
