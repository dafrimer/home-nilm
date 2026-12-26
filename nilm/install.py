"""Make trained models the ones the app uses.

    uv run python -m nilm.install p1 p2 p3 --scores-from a b

Several models are averaged. Models trained on every day cannot be scored
fairly, so --scores-from names their twins that were trained without the newest
days; the app shows how those did on the days they never saw. Then run
nilm.build and restart the app.
"""
import argparse

from . import data, train
from .model import Model, Team


def team(names):
    return Team([Model.load(train.MODELS / f"{n}.pt") for n in names], {"names": names})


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
    chosen.save(train.MODELS / "current.pt")


if __name__ == "__main__":
    main()
