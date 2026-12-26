"""The standard Seq2Point network (Zhang et al., 2018) on the same data, as a
yardstick for the model in nilm.model.

    uv run python -m nilm.seq2point

It reads 599 samples of home power and names the middle one. One network here
serves all appliances at once. Samples are 8 s apart, as in the paper's data.
"""
import argparse
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from . import data, house, labels, train
from .decode import decode
from .model import VETO, VOTE_SECONDS, Target, default_device

STEP, SPAN = 8, 599


def network(targets):
    def conv(a, b, k):
        return [nn.Conv1d(a, b, k), nn.ReLU()]

    return nn.Sequential(*conv(1, 30, 10), *conv(30, 30, 8), *conv(30, 40, 6), *conv(40, 50, 5), *conv(50, 50, 5),
                         nn.Flatten(), nn.Linear(50 * (SPAN - 29), 1024), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(1024, targets))


def coarse(w):
    n = w.shape[-1] // STEP * STEP
    return w[..., :n].reshape(*w.shape[:-1], -1, STEP).mean(-1)


@dataclass
class Fitted:
    net: nn.Module
    targets: list
    level: float  # average home power in training
    spread: float

    def save(self, path):
        torch.save({"state": {k: v.cpu() for k, v in self.net.state_dict().items()}, "level": self.level,
                    "spread": self.spread, "targets": [asdict(t) for t in self.targets]}, path)

    @classmethod
    def load(cls, path, device=None):
        d = torch.load(path, map_location="cpu", weights_only=True)
        targets = [Target(**t) for t in d["targets"]]
        net = network(len(targets))
        net.load_state_dict(d["state"])
        return cls(net.to(device or default_device()).eval(), targets, d["level"], d["spread"])

    def windows(self, mains):
        """One row of 599 samples around every 8 s of home power."""
        x = (coarse(data.fill(mains)) - self.level) / self.spread
        x = torch.tensor(np.pad(x, SPAN // 2, mode="edge"), device=next(self.net.parameters()).device, dtype=torch.float32)
        return x.unfold(0, SPAN, 1)

    @torch.no_grad()
    def predict(self, mains, jumps=False):
        """(watts, 0 or 1 for on), each (targets, seconds). With `jumps`, fixed-power
        appliances are checked against jumps in power the way nilm.model does."""
        self.net.eval()
        rows = self.windows(mains)
        out = torch.cat([self.net(rows[i : i + 4096][:, None]) for i in range(0, len(rows), 4096)]).T
        scale = np.array([t.scale for t in self.targets], np.float32)[:, None]
        watts = np.repeat(out.clamp(min=0).cpu().numpy() * scale, STEP, 1)
        watts = np.pad(watts, ((0, 0), (0, len(mains) - watts.shape[1])), mode="edge")
        if jumps:
            fixed = [i for i, t in enumerate(self.targets) if t.key in labels.ELEMENTS]
            keys = [self.targets[i].key for i in fixed]
            # It has no "on" output, so its watts have to stand in: half power = undecided.
            lean = np.clip(4 * (watts[fixed] / scale[fixed] - 0.5), -VETO, 2)
            floor = -np.array([house.get(k).veto for k in keys])[:, None]
            known = data.fill(mains)
            for i, k, q in zip(fixed, keys, decode(known, labels.elements(keys), np.maximum(lean, floor), tau=VOTE_SECONDS)):
                watts[i] = labels.power(known, q > 0.5, k)
        on = np.array([w > t.on_watts for w, t in zip(watts, self.targets)], np.float32)
        return watts, on


def fit(mains, truth, steps=30000, seed=0, log=lambda s: print(s, flush=True)):
    """Train on all of `mains`."""
    device = default_device()
    torch.manual_seed(seed)
    slow = coarse(data.fill(mains))
    model = Fitted(network(len(truth.targets)).to(device), truth.targets, float(slow.mean()), float(slow.std()))
    windows, n = model.windows(mains), len(slow)
    scale = np.array([t.scale for t in truth.targets], np.float32)[:, None]
    y = torch.tensor(coarse(truth.watts) / scale, device=device, dtype=torch.float32)
    opt = torch.optim.Adam(model.net.parameters(), 1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    # Half of each batch from moments when a random appliance is on.
    busy = [i for i in ((y[k] > 0.3).nonzero()[:, 0] for k in range(len(y))) if len(i)]
    began = time.time()
    for step in range(1, steps + 1):
        at = [torch.randint(n, (512,), device=device)]
        at += [i[torch.randint(len(i), (512 // len(busy),), device=device)] for i in busy]
        at = torch.cat(at)
        loss = nn.functional.mse_loss(model.net(windows[at][:, None]), y[:, at].T)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if step % max(steps // 6, 1) == 0:
            log(f"step {step}: loss {loss.item():.4f} ({time.time() - began:.0f} s)")
    model.net.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--name", default="seq2point")
    ap.add_argument("--validate-from", help="YYYY-MM-DD; default: the 4 days before the test")
    ap.add_argument("--test-from", help="YYYY-MM-DD; default: the newest 8 days")
    a = ap.parse_args()
    h = data.load()
    truth = train.build_truth(h)
    v, t = (train.day_index(h, day) for day in train.split(h, a.validate_from, a.test_from))
    print(f"{v / 86400:.0f} days to train, {(len(h) - t) / 86400:.0f} to test", flush=True)
    model = fit(h.mains[:v], train.cut_truth(truth, 0, v), a.steps)
    model.save(train.MODELS / f"{a.name}.pt")
    mains, real = h.mains[t:], train.cut_truth(truth, t, len(h))
    for jumps, title in ((False, "Seq2Point on the test days"), (True, "The same, checked against jumps in power")):
        watts, _ = model.predict(mains, jumps)
        results = []
        for i, target in enumerate(truth.targets):
            ok = np.isfinite(mains) & real.sure[i]
            results.append(train.scores(watts[i][ok], real.watts[i][ok], target.on_watts, len(mains) / 86400))
        print(f"\n{title}:\n" + train.table(truth.targets, results), flush=True)


if __name__ == "__main__":
    main()
