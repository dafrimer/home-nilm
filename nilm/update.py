"""Fetch the days since the last update and rebuild the app's history.

    uv run python -m nilm.update            # once
    uv run python -m nilm.update --daily    # and then every night at 01:30

Run it now and then, or leave it running: it also fills any hours when the
recorder was off. Your names, merges and verdicts are kept.
"""
import argparse
import datetime as dt
import subprocess
import sys
import time

from . import build, data


def once():
    subprocess.run(["uv", "run", "sense_history.py", "--days", "14"], cwd=data.ROOT, check=True)
    build.build(build.found())


def seconds_until(hour, minute, now=None):
    now = now or dt.datetime.now()
    at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return ((at if at > now else at + dt.timedelta(days=1)) - now).total_seconds()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", action="store_true")
    if not ap.parse_args().daily:
        sys.exit(once())
    while True:
        try:
            once()
        except Exception as err:  # try again tomorrow
            print(f"update failed: {err}", flush=True)
        time.sleep(seconds_until(1, 30))
