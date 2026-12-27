"""Shared by the notebooks: find the project, set the plot style, label time axes."""
import os
import sys
import time
import tomllib
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
LEARN = ROOT / "models" / "learn"  # the notebooks save here, never over the app's model
LEARN.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")

BLUE, ORANGE, AQUA, INK, GREY, LIGHT = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#c9c9c9"
plt.rcParams.update({
    "figure.figsize": (11, 3.2), "figure.dpi": 90, "figure.constrained_layout.use": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "axes.axisbelow": True, "axes.edgecolor": LIGHT, "axes.labelcolor": GREY, "axes.titlelocation": "left",
    "axes.titlesize": 11, "xtick.color": GREY, "ytick.color": GREY, "lines.linewidth": 1.4,
    "legend.frameon": False, "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA]),
})


def moment(history_start, text):
    """Position in a per-second timeline of a local time such as '2030-01-31 16:30'."""
    return int(time.mktime(time.strptime(text, "%Y-%m-%d %H:%M")) - history_start)


def when(name, days_back, at="00:00"):
    """A moment to look at, as 'YYYY-MM-DD HH:MM': so many days before the end of your
    history. To choose your own, write name = "2030-01-31 18:00" into notebooks/days.toml,
    which is never committed, because dates and times show when a home does what."""
    mine = Path(__file__).with_name("days.toml")
    if mine.exists() and (own := tomllib.loads(mine.read_text(encoding="utf-8")).get(name)):
        return own
    newest = max(f.stem for f in (ROOT / "data" / "hist").glob("20??-??-??.npz"))
    return f"{np.datetime64(newest) + 1 - days_back} {at}"


def clock(start, n, step=1.0):
    """Local times for n samples, for use as x values."""
    offset = time.localtime(start).tm_gmtoff
    return ((start + offset + np.arange(n) * step) * 1000).astype("datetime64[ms]")


def time_axis(ax, form="%H:%M"):
    ax.xaxis.set_major_formatter(mdates.DateFormatter(form))


def plot_power(ax, watts, start, a, b, **style):
    """Draw seconds a..b of a timeline that begins at unix time `start`."""
    ax.plot(clock(start + a, b - a), watts[a:b], **style)
    ax.set_ylabel("watts")
    time_axis(ax)


def strips(ax, start, a, b, rows, colours=(GREY, BLUE)):
    """When things were on. rows: {name: [mask, mask, ...]} over the whole timeline;
    the masks of one name are drawn under each other, one colour each."""
    from nilm.data import runs

    t = mdates.date2num(clock(start + a, b - a + 1))
    for y, (name, masks) in enumerate(rows.items()):
        high = 0.8 / len(masks)
        for i, mask in enumerate(masks):
            bars = [(t[s], t[e] - t[s]) for s, e in runs(np.asarray(mask[a:b]))]
            ax.broken_barh(bars, (y - 0.4 + i * high, high * 0.9), color=colours[i % len(colours)], linewidth=0)
    ax.set_yticks(range(len(rows)), list(rows))
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(t[0], t[-1])
    ax.xaxis_date()
    time_axis(ax)
    ax.grid(axis="y", visible=False)
