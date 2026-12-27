"""Keep the trained model honest: a weekly check and a monthly contest.

    uv run python -m nilm.upkeep check      # how does the model do on new days?
    uv run python -m nilm.upkeep retrain    # train a new one; it is used only if it wins
    uv run python -m nilm.upkeep undo       # back to the model before this one

`nilm.update --daily` runs the first two when they are due.

The contest is fair because neither model has seen the days it is held on, and
because the very model that wins is the one that gets installed. Eight days or
even fourteen are few, so a higher score alone is not enough: the days are drawn
again at random a few thousand times, and the new model has to win nearly always.
"""
import argparse
import datetime as dt
import json
import time

import numpy as np

from . import build, data, house, install, store, train
from .model import Model, Team, default_device, fold

DAY = data.DAY
CHECK_EVERY, RETRAIN_EVERY = 7, 28  # days
CONTEST_DAYS = 14  # two whole weeks, so weekends count for what they are
MORE_DAYS = 14  # a new model must have this much to learn from that the old one never saw
FEWEST = 5  # days needed for a check to mean anything
NEWEST = 400  # days of history to train on: every season once
LEAD = 6 * 3600  # seconds shown to a model before the part that is judged
SURE = 0.95  # the share of redrawn fortnights a new model has to win; about 1 in 20 equals still slips through
DROP = 0.10  # fall in an appliance's F1 that matters
# The three recipes of the installed team, see docs/model-and-experiments.md.
RECIPES = [dict(clean=0.5, seed=1), dict(clean=0.0, drop=0.2), dict(clean=0.0, drop=0.2, stretch=0.2)]
STEPS = 9000
HIT, OURS, TRUE, ERROR, ENERGY = range(5)


# ---------- judging

def judge(model, history, truth, a, b=None):
    """What a model got right between two seconds: tallies (appliances, days, 5), and
    {appliance: scores} in the form the app shows."""
    b = len(history) if b is None else b
    b = a + (b - a) // DAY * DAY
    lead = min(a, LEAD)
    est = model.estimate(history.mains[a - lead : b])[:, lead:]
    ours = {t.key: w for t, w in zip(model.shown, est)}
    tally, scores = [], {}
    for t, y, ok in _whole(truth, history, a, b):
        w = ours.get(t.key, np.zeros(b - a, np.float32))  # an appliance it does not know is never found
        p, q = (w > t.on_watts) & ok, (y > t.on_watts) & ok
        rows = np.stack([p & q, p, q, np.abs(w - y) * ok, y * ok]).astype(np.float64)
        tally.append(rows.reshape(5, -1, DAY).sum(2).T)
        scores[t.key] = train.scores(w[ok], y[ok], t.on_watts, (b - a) / DAY)
    return np.array(tally), scores


def _whole(truth, history, a, b):
    """(target, watts, usable) of each appliance a person would recognise."""
    real = np.isfinite(history.mains[a:b])
    keys = [t for t in truth.targets if t.key not in house.PART_OF]
    return zip(keys, fold(truth.targets, truth.watts[:, a:b]), (fold(truth.targets, ~truth.sure[:, a:b]) == 0) & real)


def _f1(sums):
    return 2 * sums[..., HIT] / np.maximum(sums[..., OURS] + sums[..., TRUE], 1)


def _redraw(days, times=4000, seed=0):
    """How often each day counts in many random redraws of the same number of days."""
    return np.random.default_rng(seed).multinomial(days, np.full(days, 1 / days), times).astype(np.float64)


def score(sums):
    """One number for (…, appliances, 5): half the average F1 of the appliances that
    ran, half the share of energy put in the right place, where invented use counts too."""
    ran = sums[..., TRUE] > 0
    f1 = np.where(ran, _f1(sums), 0).sum(-1) / np.maximum(ran.sum(-1), 1)
    placed = 1 - sums[..., ERROR].sum(-1) / np.maximum(2 * sums[..., ENERGY].sum(-1), 1)
    return (f1 + placed.clip(0)) / 2


def contest(old, new, keys):
    """Compare two models by their tallies on the same days."""
    draws = _redraw(old.shape[1])
    a, b = (np.einsum("rd,kdm->rkm", draws, t) for t in (old, new))
    worse = []
    for i, key in enumerate(keys):
        there = a[:, i, TRUE] > 0
        if (old[i, :, TRUE] > 0).sum() < 3 or not there.any():
            continue  # one or two runs say too little to overrule the rest
        fall = _f1(old[i].sum(0)) - _f1(new[i].sum(0))
        if fall > DROP and (_f1(a[there, i]) > _f1(b[there, i])).mean() >= 0.95:
            worse.append(key)
    chance = float((score(b) > score(a)).mean())
    return {"old": float(score(old.sum(1))), "new": float(score(new.sum(1))), "chance": chance,
            "worse": worse, "wins": chance >= SURE and not worse}


def fallen(tally, keys, before):
    """Appliances found clearly less well than {key: F1} from before."""
    draws, out = _redraw(tally.shape[1]), []
    for i, key in enumerate(keys):
        if key not in before or (tally[i, :, TRUE] > 0).sum() < 3:
            continue
        redrawn = draws @ tally[i]
        there = redrawn[:, TRUE] > 0
        if _f1(tally[i].sum(0)) < before[key] - DROP and (_f1(redrawn[there]) < before[key] - DROP / 2).mean() >= 0.95:
            out.append(key)
    return out


# ---------- what could be wrong with the labels

def missing(model, history, truth, days=7):
    """(unlabelled, gone): appliances the meter stopped reporting although the
    model still sees them run, and ones used daily that nobody sees any more."""
    n, week = len(history), days * DAY
    if n < 3 * week:
        return [], []
    est = model.estimate(history.mains[n - week - LEAD :])[:, LEAD:]
    ours = {t.key: float(w.sum()) / days for t, w in zip(model.shown, est)}
    unlabelled, gone = [], []
    for t, y, ok in _whole(truth, history, 0, n):
        daily = np.add.reduceat(np.where(y > t.on_watts, y, 0), np.arange(0, n, DAY))
        if daily[-days:].any() or not daily.any():
            continue
        usual = float(daily[daily > 0].mean())
        if ours.get(t.key, 0) > 0.3 * usual:
            unlabelled.append(t.key)
        elif (daily[-days - 28 : -days] > 0).mean() >= 0.8:
            gone.append(t.key)
    return unlabelled, gone


# ---------- the two jobs

def seen_until(model, path):
    """Unix time up to which a model has seen the history, by training or by choosing on it."""
    if "seen_until" in model.notes:
        return int(model.notes["seen_until"])
    parts = getattr(model, "members", [model])
    if all("seen_until" in m.notes for m in parts):
        return max(int(m.notes["seen_until"]) for m in parts)
    if all("test_from" in m.notes and not m.notes.get("everything") for m in parts):
        last = max(m.notes["test_from"] for m in parts)
        return int(np.datetime64(last + "T08:00:00").astype("datetime64[s]").astype(int))
    return int(path.stat().st_mtime)  # it cannot have seen days that came after it was saved


def _load():
    """History and labels, with your right and wrong marks applied."""
    first = str(dt.date.today() - dt.timedelta(days=NEWEST))
    h = data.load(first)
    db = store.connect()
    try:
        marks = store.marks(db)
    finally:
        db.close()
    return h, train.build_truth(h, marks=marks)


def check(log=print):
    path = install.CURRENT
    model, (h, truth) = Model.load(path), _load()
    unlabelled, gone = missing(model, h, truth)
    out = {"at": time.time(), "unlabelled": unlabelled, "gone": gone, "days": 0, "appliances": {}, "worse": []}
    a = int(np.clip(seen_until(model, path) - h.start, 0, len(h)))
    a = max(a, len(h) - 28 * DAY)
    a = len(h) - (len(h) - a) // DAY * DAY  # whole days
    days = (len(h) - a) // DAY
    out["days"] = days
    if days < FEWEST or np.isfinite(h.mains[a:]).mean() < 0.5:
        log(f"only {days} days the model has not seen; a check needs {FEWEST}")
        return out | {"state": "early"}
    tally, scores = judge(model, h, truth, a)
    before = {k: v["f1"] for k, v in model.notes.get("test", {}).items()}
    out["worse"] = [k for k in fallen(tally, list(scores), before) if k not in unlabelled]
    ran = {k: bool((t[:, TRUE] > 0).any()) for k, t in zip(scores, tally)}
    out["appliances"] = {k: {"f1": s["f1"], "before": before.get(k), "ran": ran[k]} for k, s in scores.items()}
    out["score"] = float(score(tally.sum(1)))
    for k, x in out["appliances"].items():
        was = "" if x["before"] is None else f"  was {x['before']:.2f}"
        log(f"{k:<22}{x['f1']:.2f}{was}" if x["ran"] else f"{k:<22}did not run")
    log(f"{days} new days; clearly worse: {', '.join(out['worse']) or 'none'}")
    return out | {"state": "worse" if out["worse"] else "good"}


def learn(history, truth, until, steps=STEPS, recipes=RECIPES, log=print):
    """A new team that has seen the history up to second `until` and nothing after."""
    part = train.cut_truth(truth, 0, until)
    show = max(0, until - 2 * DAY)  # only to print progress; nothing is chosen by it
    members = []
    for i, recipe in enumerate(recipes, 1):
        m = train.train(f"new {i}/{len(recipes)}", history.mains[:until], part,
                        (history.mains[show:until], train.cut_truth(truth, show, until)),
                        steps=steps, every=max(1, steps // 3), keep_last=True, log=log, **recipe)
        m.notes |= {"seen_until": history.start + until}
        members.append(m)
    return Team(members, {"seen_until": history.start + until, "made": time.time()})


def retrain(steps=STEPS, days=CONTEST_DAYS, more=MORE_DAYS, recipes=RECIPES, log=lambda s: print(s, flush=True)):
    began, path = time.time(), install.CURRENT
    old, (h, truth) = Model.load(path), _load()
    out = {"at": began, "days": days}
    until = len(h) - days * DAY
    ready = seen_until(old, path) + (more + days) * DAY
    if ready > h.start + len(h):
        log(f"too little is new: a new model needs {more} more days to learn from and {days} to be judged on,"
            f" which there will be on {dt.date.fromtimestamp(ready)}")
        return out | {"state": "waiting", "why": "days", "ready": ready}
    if until < 28 * DAY:
        log("a model needs at least four weeks to learn from")
        return out | {"state": "waiting", "why": "history"}
    if np.isfinite(h.mains[until:]).mean() < 0.7:
        log("too much of the last days is missing to judge a model on them")
        return out | {"state": "waiting", "why": "gaps"}
    unlabelled, _ = missing(old, h, truth)
    if unlabelled:
        log("the meter no longer reports: " + ", ".join(unlabelled) + "; a new model would learn that they are off")
        return out | {"state": "waiting", "why": "labels", "unlabelled": unlabelled}
    new = learn(h, truth, until, steps, recipes, log)
    (a, before), (b, after) = judge(old, h, truth, until), judge(new, h, truth, until)
    result = contest(a, b, list(before))
    out |= result | {"appliances": {k: {"old": before[k]["f1"], "new": after[k]["f1"], "ran": bool((t[:, TRUE] > 0).any())}
                                    for k, t in zip(before, a)}}
    for k, x in out["appliances"].items():
        log(f"{k:<22}{x['old']:.2f} -> {x['new']:.2f}" if x["ran"] else f"{k:<22}did not run")
    log(f"score {result['old']:.3f} -> {result['new']:.3f}; the new one wins {result['chance']:.0%} of redrawn"
        f" fortnights; clearly worse at: {', '.join(result['worse']) or 'nothing'}")
    new.notes["test"] = after
    install.write(new, install.CANDIDATE)
    if result["wins"]:
        install.put(new)
    log("the new model is now in use" if result["wins"] else "the old model stays")
    return out | {"state": "installed" if result["wins"] else "kept", "minutes": (time.time() - began) / 60}


# ---------- when

def state(db):
    return store.settings(db).get("upkeep", {})


def remember(**news):
    db = store.connect()
    try:
        store.set_setting(db, "upkeep", state(db) | news)
        db.commit()
        return state(db)
    finally:
        db.close()


def planned(known):
    """{job: unix time from which it is due}, given what remember() kept."""
    checked, tried = known.get("check", {}), known.get("retrain", {})
    wait = CHECK_EVERY if tried.get("state") in ("waiting", "failed") else RETRAIN_EVERY
    return {"check": checked["at"] + CHECK_EVERY * DAY if checked else 0,
            "retrain": tried.get("ready") or (tried["at"] + wait * DAY if tried else 0)}


def due(known, now=None):
    now = (now or time.time()) + 3600  # tonight, not tomorrow, if it is a few minutes short
    return [job for job, at in planned(known).items() if now >= at]


def auto(log=print):
    """Do what is due. One job failing does not stop the other."""
    if not install.CURRENT.exists():
        return log("no trained model yet, so nothing to check")
    db = store.connect()
    known = state(db)
    db.close()
    for job in due(known):
        if job == "retrain" and default_device() != "cuda":
            log("retraining needs an NVIDIA graphics card; skipped")
            continue
        log(f"--- {job}")
        try:
            result = {"check": check, "retrain": retrain}[job]()
        except Exception as err:
            log(f"{job} failed: {type(err).__name__}: {err}")
            result = {"at": time.time(), "state": "failed", "why": f"{type(err).__name__}: {err}"}
        remember(**{job: result})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["check", "retrain", "undo", "auto"])
    ap.add_argument("--steps", type=int, default=STEPS, help="training steps per network")
    a = ap.parse_args()
    if a.job == "auto":
        return auto()
    if not install.CURRENT.exists():
        raise SystemExit("There is no trained model yet. See the README: Train a model for your home")
    if a.job == "undo":
        install.back()
        remember(retrain={"at": time.time(), "state": "undone"})
        print("The model from before is in use again. Rebuilding the history with it.")
        return build.build(build.found())
    result = check() if a.job == "check" else retrain(a.steps)
    remember(**{a.job: result})
    if result["state"] == "installed":
        build.build(build.found())
    elif result["state"] == "waiting":
        print("No contest held:", json.dumps({k: v for k, v in result.items() if k != "at"}))


if __name__ == "__main__":
    main()
