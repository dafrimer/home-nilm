"""Make trained models the ones the app uses.

    uv run python -m nilm.install p1 p2 p3 --scores-from a b

Several models are averaged. Models trained on every day cannot be scored
fairly, so --scores-from names their twins that were trained without the newest
days; the app shows how those did on the days they never saw. Then run
nilm.build. A running app picks the new model up by itself, and
`nilm.upkeep undo` goes back to the one before.
"""
import argparse
import os
import shutil
import time

from . import data, train
from .model import Model, Team

CURRENT, PREVIOUS, CANDIDATE = (train.MODELS / f"{n}.pt" for n in ("current", "previous", "candidate"))


def _swap_in(fresh, path):
    for attempt in range(20):  # Windows refuses while the app is just reading it
        try:
            return os.replace(fresh, path)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.5)


def write(model, path):
    """Save so that a reader never finds half a file."""
    path.parent.mkdir(exist_ok=True)
    fresh = path.with_suffix(".tmp")
    model.save(fresh)
    _swap_in(fresh, path)


def put(model):
    """Use this model from now on and keep the one before."""
    if CURRENT.exists():
        fresh = PREVIOUS.with_suffix(".tmp")
        shutil.copy2(CURRENT, fresh)  # with its date, which tells what it can have seen
        _swap_in(fresh, PREVIOUS)
    write(model, CURRENT)


def back():
    """Swap the model in use with the one before it."""
    if not PREVIOUS.exists():
        raise SystemExit("There is no earlier model to go back to")
    fresh = CURRENT.with_suffix(".tmp")
    shutil.copy2(CURRENT, fresh)
    _swap_in(PREVIOUS, CURRENT)
    _swap_in(fresh, PREVIOUS)


def team(names):
    members = [Model.load(train.MODELS / f"{n}.pt") for n in names]
    seen = [m.notes.get("seen_until") for m in members]
    return Team(members, {"names": names} | ({"seen_until": max(seen)} if all(seen) else {}))


def held_out_scores(judged):
    first = max(m.notes["test_from"] for m in judged.members)
    if any(m.notes.get("everything") for m in judged.members):
        raise SystemExit("--scores-from needs models that were not trained on every day")
    h = data.load()
    truth, t = train.build_truth(h), train.day_index(h, first)
    print(f"Scores on {(len(h) - t) / 86400:.0f} days from {first}, never seen in training:")
    return train.report(judged, h.mains[t:], train.cut_truth(truth, t, len(h)), h.start + t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--scores-from", nargs="+", default=None)
    a = ap.parse_args()
    chosen = team(a.names)
    chosen.notes["test"] = held_out_scores(team(a.scores_from or a.names))
    put(chosen)


if __name__ == "__main__":
    main()
