"""Stops details of a home from being published with the code.

    python tools/check_private.py             # look through every tracked file
    python tools/check_private.py --install   # and do so before every commit

Finds calendar dates (they show when a home did what), addresses, notebook
outputs, and the device ids of your own house.toml and meter. It cannot judge
prose or tables, so still read what you publish.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
RULES = {
    "a calendar date": rf"\b20\d\d-[01]\d-[0-3]\d\b|\b(?:{MONTH}|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec) [0-3]?\d\b(?!\d)",
    "a network address": r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b|\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b",
    "an email address": r"\b[\w.+-]+@(?!users\.noreply)[\w-]+\.\w{2,}\b",
    "a personal folder": r"[A-Za-z]:[\\/]+Users[\\/]+\w+|/(?:home|Users)/\w+",
}
EXAMPLES = {"2030-01-31"}  # the only date to use in examples
SKIP = {"uv.lock"}


def yours():
    """Ids of your own devices, when this copy has them."""
    out = set()
    if (house := ROOT / "house.toml").exists():
        out |= set(re.findall(r'"([0-9A-Za-z_-]{6,})"', " ".join(re.findall(r"^devices = .*$", house.read_text(encoding="utf-8"), re.M))))
    if (names := ROOT / "data" / "hist" / "devices.json").exists():
        out |= {d["id"] for d in json.loads(names.read_text(encoding="utf-8")) if re.search(r"\d", d["id"]) and len(d["id"]) >= 6}
    return out


def problems(name, text, ids=()):
    out = []
    if name.endswith(".ipynb") and any(c.get("outputs") for c in json.loads(text)["cells"]):
        out.append(f"{name}: has outputs; run python tools/strip_notebook.py --install")
    for n, line in enumerate(text.splitlines(), 1):
        for what, rule in RULES.items():
            out += [f"{name}:{n}: {what}: {hit}" for hit in re.findall(rule, line) if hit not in EXAMPLES]
        out += [f"{name}:{n}: one of your device ids" for id in ids if id in line]
    return out


def main():
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, check=True).stdout
    if "--install" in sys.argv:
        hook = ROOT / git("rev-parse", "--git-path", "hooks/pre-commit").decode().strip()
        if hook.exists() and "check_private" not in hook.read_text(encoding="utf-8"):
            raise SystemExit(f"{hook} exists already; add this line to it: python tools/check_private.py")
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\nexec python tools/check_private.py\n", encoding="utf-8", newline="\n")
        hook.chmod(0o755)
        print("From now on every commit is checked first.")
        return
    found, ids = [], yours()
    for name in git("ls-files", "-z").decode().split("\0"):
        if name and name not in SKIP:
            try:
                found += problems(name, git("show", f":{name}").decode("utf-8"), ids)  # as it would be committed
            except UnicodeDecodeError:
                pass  # a picture
    print("\n".join(found) or "Nothing private found.")
    sys.exit(bool(found))


if __name__ == "__main__":
    main()
