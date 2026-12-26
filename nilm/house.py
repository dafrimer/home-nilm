"""The appliances of one home, read from house.toml.

That file is yours alone and is not part of the project. `python -m nilm.setup`
writes a first version from your meter's history, and house.example.toml explains
every field. Without it the app still follows live power, finds loads by itself
and learns the devices you teach it; only the trained network needs it.
"""
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .data import ROOT

FILE = Path(os.environ.get("NILM_HOUSE", ROOT / "house.toml"))


@dataclass(frozen=True)
class Appliance:
    key: str  # stable id used everywhere else
    name: str
    devices: tuple = ()  # ids of the meter's own devices that hint at this one
    watts: float | None = None  # set for loads that always draw the same power
    doubt: float = 2.0  # how odd an unexplained jump of this size is (see decode.Element)
    part_of: str | None = None  # another setting of that appliance: learned apart, shown together
    double: bool = False  # 240 V: loads both halves of the supply
    pause: int = 20  # seconds it may stop and still be on the same run
    shortest: int = 8  # shortest believable run, seconds
    twice: bool = False  # look again once the fixed-power loads are taken away
    veto: float = 1.5  # how firmly the network may deny a jump; low when it saw few runs
    hint_above: float | None = None  # watts from which the meter's own reading counts as on
    hint_near: int = 0  # the meter's hint also counts this many seconds around it
    size_tells: bool = False  # nothing else here has this power, so a jump gives it away
    meter: str | None = None  # a real meter to compare with, see ha_export.py
    ask: str | None = None  # the meter's name for it is doubtful: ask, suggesting this
    why: str = ""  # reason shown with that question


def load(path=FILE):
    """{key: Appliance} in the order of the file; empty when there is none."""
    if not Path(path).exists():
        return {}
    out = {}
    for key, fields in tomllib.loads(Path(path).read_text(encoding="utf-8")).items():
        unknown = set(fields) - set(Appliance.__dataclass_fields__) | {"key"} & set(fields)
        if unknown:
            raise ValueError(f"{path}: [{key}] has unknown fields: {', '.join(sorted(unknown))}")
        fields["devices"] = tuple(fields.get("devices", ()))
        out[key] = Appliance(key, **{"name": key.replace("_", " ").capitalize()} | fields)
    for a in out.values():
        if a.part_of and a.part_of not in out:
            raise ValueError(f"{path}: [{a.key}] is part of {a.part_of}, which is not in the file")
    return out


APPLIANCES = load()
FIXED = {k: a for k, a in APPLIANCES.items() if a.watts}
PART_OF = {k: a.part_of for k, a in APPLIANCES.items() if a.part_of}


def get(key):
    """What is known about an appliance; plain defaults for one not in the file."""
    return APPLIANCES.get(key) or Appliance(key, key)
