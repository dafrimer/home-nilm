"""One network that reads whole-home power and estimates every appliance.

A 1-D U-Net at one-second resolution. Compared with Seq2Point it labels every
second of a window in one pass instead of only the middle one, and sees over
two hours of context, which is what separates a dryer from an oven.
"""
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from . import data, house, labels
from .decode import decode
from .house import PART_OF

VOTE_SECONDS = 60  # s of the network's opinion that count as one full vote
VETO = 1.5  # how firmly it may say "not on" against a jump; house.toml can lower it
WINDOW = 8192  # seconds seen at once unless trained otherwise; must divide by STRIDE**DEPTH
STRIDE, DEPTH = 4, 5


def features(mains):
    """(batch, seconds) of watts -> (batch, 3, seconds): level, change since the
    second before, and height above the quietest minute of the last half hour."""
    step = torch.diff(mains, prepend=mains[:, :1], dim=1)
    quiet = -nn.functional.max_pool1d(-mains[:, None], 64, 64)
    floor = -nn.functional.max_pool1d(-quiet, 31, 1, padding=15)
    floor = floor.repeat_interleave(64, 2)[:, 0]
    return torch.stack(
        [mains / 3000, step.clamp(-6000, 6000) / 1000, (mains - floor) / 3000], 1)


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(a, b, 9, padding=4), nn.GroupNorm(8, b), nn.GELU(),
            nn.Conv1d(b, b, 9, padding=4), nn.GroupNorm(8, b), nn.GELU(),
        )
        self.skip = nn.Conv1d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        return self.body(x) + self.skip(x)


class Net(nn.Module):
    """Returns (watts / scale, on-logit), each (batch, targets, seconds)."""

    def __init__(self, targets, width=48, inputs=3):
        super().__init__()
        sizes = [width, width, width * 2, width * 3, width * 4, width * 4]
        self.stem = Block(inputs, sizes[0])
        self.down = nn.ModuleList(
            nn.ModuleList([nn.Conv1d(sizes[i], sizes[i + 1], STRIDE, STRIDE),
                           Block(sizes[i + 1], sizes[i + 1])]) for i in range(DEPTH))
        self.middle = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(sizes[-1], 4, sizes[-1] * 2, 0.1, "gelu",
                                       batch_first=True, norm_first=True), 2,
            enable_nested_tensor=False)
        self.up = nn.ModuleList(
            nn.ModuleList([nn.ConvTranspose1d(sizes[i + 1], sizes[i], STRIDE, STRIDE),
                           Block(sizes[i] * 2, sizes[i])]) for i in reversed(range(DEPTH)))
        self.head = nn.Conv1d(sizes[0], targets * 2, 1)
        self.drop = nn.Dropout1d(0.0)  # training may raise it

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for shrink, block in self.down:
            skips.append(x)
            x = self.drop(block(shrink(x)))
        x = self.middle(x.transpose(1, 2)).transpose(1, 2)
        for grow, block in self.up:
            x = block(torch.cat([grow(x), skips.pop()], 1))
        watts, on = self.head(x).chunk(2, 1)
        return nn.functional.softplus(watts), on


@dataclass
class Target:
    key: str  # stable id used everywhere else
    name: str
    scale: float  # typical watts when on
    on_watts: float  # above this it counts as on


@dataclass
class Model:
    net: nn.Module
    targets: list
    width: int = 48
    notes: dict = field(default_factory=dict)
    window: int = WINDOW

    def save(self, path):
        torch.save({"state": {k: v.cpu() for k, v in self.net.state_dict().items()},
                    "targets": [asdict(t) for t in self.targets],
                    "width": self.width, "notes": self.notes, "window": self.window}, path)

    @classmethod
    def load(cls, path, device=None):
        d = torch.load(path, map_location="cpu", weights_only=True)
        return Team([cls._from(p, device) for p in d["team"]], d["notes"]) if "team" in d else cls._from(d, device)

    @classmethod
    def _from(cls, d, device):
        targets = [Target(**t) for t in d["targets"]]
        net = Net(len(targets), d["width"])
        net.load_state_dict(d["state"])
        return cls(net.to(device or default_device()).eval(), targets, d["width"], d["notes"],
                   d.get("window", WINDOW))

    def predict(self, mains, batch=48):
        """(watts, probability on), each (targets, seconds).

        The network's opinion on fixed-power appliances is then checked against
        the jumps in home power, which settles exactly when each one switched.
        """
        watts, on = self.guess(mains, batch)
        mains = data.fill(mains)
        fixed = [i for i, t in enumerate(self.targets) if t.key in labels.ELEMENTS]
        if fixed:
            p = on[fixed].clip(1e-3, 1 - 1e-3)
            keys = [self.targets[i].key for i in fixed]
            floor = -np.array([house.get(k).veto for k in keys])[:, None]
            found = decode(mains, labels.elements(keys), np.maximum(np.log(p / (1 - p)) / 2, floor),
                           tau=VOTE_SECONDS)
            for i, q in zip(fixed, found):
                on[i] = q
                watts[i] = labels.power(mains, q > 0.5, self.targets[i].key)
                on[i][watts[i] == 0] = np.minimum(on[i][watts[i] == 0], 0.49)
            if self.notes.get("twice"):
                # Look again without them: a heat pump is easy to miss under an
                # oven and a water heater.
                watts2, on2 = self.guess_again(mains - watts[fixed].sum(0), batch)
                rest = [i for i, t in enumerate(self.targets) if house.get(t.key).twice]
                watts[rest], on[rest] = watts2[rest], on2[rest]
        return watts, on

    @property
    def shown(self):
        """The appliances a person would recognise."""
        return [t for t in self.targets if t.key not in PART_OF]

    def estimate(self, mains, days=30):
        """Watts for each appliance in `shown`, never adding up to more than the home uses.

        Works through long histories a month at a time, so that memory does not grow
        with them. A day of overlap gives each piece the context it needs, and pieces
        start where a window of the network would, so the answers stay the same.
        """
        step = self.window // 2
        piece, margin = days * 86400 // step * step, 86400 // step * step
        out = np.zeros((len(self.shown), len(mains)), np.float32)
        for a in range(0, len(mains), piece):
            first, last = max(0, a - margin), a + piece
            out[:, a:last] = self._estimate(mains[first : last + margin])[:, a - first : last - first]
        return out

    def _estimate(self, mains):
        watts, _ = self.predict(mains)
        out = fold(self.targets, watts)
        over = out.sum(0) / np.maximum(np.nan_to_num(mains), 1)
        out = np.where(over > 1, out / np.maximum(over, 1), out).astype(np.float32)
        out[:, ~np.isfinite(mains)] = 0
        return out

    def guess_again(self, mains, batch=48):
        """The second look, at power without the fixed-power appliances."""
        return self.guess(mains, batch)

    @torch.no_grad()
    def guess(self, mains, batch=48):
        """What the network alone thinks, before checking against jumps."""
        device, window = next(self.net.parameters()).device, self.window
        batch = batch * WINDOW // window
        n, half = len(mains), window // 2
        quarter = window // 4
        # Overlap windows by half and keep each one's middle, where it has
        # context on both sides.
        x = data.fill(mains)
        x = torch.from_numpy(np.pad(x, (quarter, window), mode="edge"))
        starts = list(range(0, n, half))
        watts = np.zeros((len(self.targets), n + window), np.float32)
        on = np.zeros_like(watts)
        scale = torch.tensor([t.scale for t in self.targets], device=device)[None, :, None]
        self.net.eval()
        for i in range(0, len(starts), batch):
            part = starts[i : i + batch]
            with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                w, p = self.net(features(torch.stack([x[s : s + window] for s in part]).to(device)))
            keep = slice(quarter, quarter + half)
            w, p = (w.float() * scale)[..., keep].cpu().numpy(), p.float().sigmoid()[..., keep].cpu().numpy()
            for j, s in enumerate(part):
                watts[:, s : s + half], on[:, s : s + half] = w[j], p[j]
        watts, on = watts[:, :n], on[:, :n]
        watts[on < 0.5] = 0
        return watts, on


class Team(Model):
    """Several trained models whose opinions are averaged before the jumps decide."""

    def __init__(self, members, notes=None):
        first = members[0]
        if any([t.key for t in m.targets] != [t.key for t in first.targets] for m in members):
            raise ValueError("These models know different appliances")
        notes = {"twice": any(m.notes.get("twice") for m in members)} | (notes or {})
        super().__init__(first.net, first.targets, first.width, notes, max(m.window for m in members))
        self.members = members

    def save(self, path):
        parts = [{"state": {k: v.cpu() for k, v in m.net.state_dict().items()}, "targets": [asdict(t) for t in m.targets],
                  "width": m.width, "notes": m.notes, "window": m.window} for m in self.members]
        torch.save({"team": parts, "notes": self.notes}, path)

    def guess(self, mains, batch=48):
        return self._ask(self.members, mains, batch)

    def guess_again(self, mains, batch=48):
        # Only some members were trained on such power.
        return self._ask([m for m in self.members if m.notes.get("twice")], mains, batch)

    @staticmethod
    def _ask(members, mains, batch):
        # Watts are averaged over the members that think it is on. Added up one member
        # at a time: over months of seconds each answer is hundreds of megabytes.
        watts, on = members[0].guess(mains, batch)
        votes = (on >= 0.5).astype(np.float32)
        for m in members[1:]:
            w, p = m.guess(mains, batch)
            watts += w
            on += p
            votes += p >= 0.5
            del w, p
        on /= len(members)
        watts /= np.maximum(votes, 1, out=votes)
        watts[on < 0.5] = 0
        return watts, on


class NoModel:
    """Stands in until a model is trained: it knows no appliances."""

    window, targets, shown, notes = WINDOW, [], [], {}

    def estimate(self, mains):
        return np.zeros((0, len(mains)), np.float32)


def fold(targets, rows):
    """Add each part to the appliance it belongs to."""
    keys = [t.key for t in targets]
    out = np.array(rows)
    for part, whole in PART_OF.items():
        if part in keys and whole in keys:
            out[keys.index(whole)] += out[keys.index(part)]
    return out[[k not in PART_OF for k in keys]]


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
