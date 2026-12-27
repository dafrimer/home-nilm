"""Fetch the days since the last update, look after the model, rebuild the history.

    uv run python -m nilm.update            # once
    uv run python -m nilm.update --daily    # and then every night at 01:30

Run it now and then, or leave it running: it also fills any hours when the
recorder was off. Once a week it checks the model on days it has not seen, and
every four weeks it trains a new one, which is used only if it does better (see
nilm.upkeep). Your names, merges and verdicts are kept.
"""
import argparse
import datetime as dt
import subprocess
import sys
import time

from . import data, store

FETCH = [sys.executable, "sense_history.py", "--days", "14"]
# Each step is a program of its own, so nothing stays in (graphics) memory all day.
UPKEEP = [sys.executable, "-m", "nilm.upkeep", "auto"]
BUILD = [sys.executable, "-m", "nilm.build"]


def once(fetch=FETCH, run=subprocess.run):
    """True when every step worked. What failed is kept for the app to show."""
    failed = None
    for name, command in (("Downloading new days", fetch), ("Looking after the model", UPKEEP), ("Rebuilding the history", BUILD)):
        if not command:
            continue
        print(f"{dt.datetime.now():%Y-%m-%d %H:%M} {name}", flush=True)
        try:
            run(command, cwd=data.ROOT, check=True)
        except Exception as err:  # the later steps can still use the days already here
            failed = failed or name
            print(f"{name} failed: {err}", flush=True)
    db = store.connect()
    try:
        before = store.settings(db).get("update", {})
        store.set_setting(db, "update", {"at": time.time(), "failed": failed,
                                         "good": before.get("good") if failed else time.time()})
        db.commit()
    finally:
        db.close()
    print(f"{dt.datetime.now():%Y-%m-%d %H:%M} Done" + (f", but: {failed} failed" if failed else ""), flush=True)
    return not failed


def next_at(hour, minute, now=None):
    now = now or dt.datetime.now()
    at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return at if at > now else at + dt.timedelta(days=1)


def fresh(now=None):
    """Whether the job already worked since last night's 01:30."""
    db = store.connect()
    good = store.settings(db).get("update", {}).get("good") or 0
    db.close()
    return good >= (next_at(1, 30, now) - dt.timedelta(days=1)).timestamp()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", action="store_true")
    ap.add_argument("--fetch", help="command that downloads new days, for another meter than Sense; '' for none")
    a = ap.parse_args()
    fetch = FETCH if a.fetch is None else a.fetch.split()
    if not a.daily:
        sys.exit(not once(fetch))
    if not fresh():
        once(fetch)
    while True:
        at = next_at(1, 30)
        print(f"Next update {at:%Y-%m-%d %H:%M}", flush=True)
        while dt.datetime.now() < at:  # by the clock: a sleeping computer must not delay it
            time.sleep(60)
        once(fetch)


if __name__ == "__main__":
    main()
