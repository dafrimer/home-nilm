import json
import subprocess
import sys

sys.path.insert(0, "tools")
import check_private as check


def test_nothing_private_is_tracked():
    r = subprocess.run([sys.executable, "tools/check_private.py"], capture_output=True, text=True, cwd=check.ROOT)
    assert r.returncode == 0, r.stdout


def test_finds_what_it_should():
    year, month = "2026", "Decem" + "ber"  # put together here, so that this file passes too
    bad = [f'h = data.load("{year}-12-18")', f"on {month} 22 it ran", "192.168" + ".1.20", "me" + "@mail.example", "id abc12345"]
    for line in bad:
        assert check.problems("x.md", line, {"abc12345"}), line
    for line in ("version 2.6.0", "20 days", "may 3 loads", "00:00 to 08:00", "when = 2030-01-31"):
        assert not check.problems("x.md", line, {"abc12345"}), line
    assert check.problems("n.ipynb", json.dumps({"cells": [{"outputs": ["x"]}]}))
