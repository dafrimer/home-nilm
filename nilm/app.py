"""The web app and its API.

    uv run python -m nilm.app            # http://localhost:8765

Reads what the meter's adapter records (for Sense: sense_logger.py record); keep
that running too. Without a trained model it shows live power, the loads it found
by itself and the devices you teach it. No meter? Try nilm.demo.
"""
import argparse
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import build, ha, house, install, live, source, store, teach, track, upkeep

HERE = Path(__file__).parent


class Name(BaseModel):
    name: str


class Merge(BaseModel):
    into: str


class Begin(BaseModel):
    name: str
    id: str | None = None  # an appliance the app already shows


class Mark(BaseModel):
    t: float
    mine: bool


class Setting(BaseModel):
    watts: float
    label: str = ""


class Learned(BaseModel):
    name: str
    same_as: str | None = None
    settings: list[Setting] = []  # the ones to keep


class Price(BaseModel):
    price: float | None = None  # per kWh


class Verdict(BaseModel):
    start: float
    verdict: str | None = None


def buckets(w, n):
    """Mean over n even stretches, ignoring gaps; None where all is missing."""
    size = max(1, len(w) // n)
    w = np.asarray(w[: len(w) // size * size], np.float32).reshape(-1, size)
    seen = np.isfinite(w)
    count = seen.sum(1)
    total = np.where(seen, w, 0).sum(1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


class Power:
    """One view over the built history and the live timeline."""

    def __init__(self, follower):
        self.follower = follower

    def read(self, start, end):
        """(mains, est, ids) per second; the live part wins where both exist."""
        built = live.timeline()
        ids = list(self.follower.ids if self.follower else built[3] if built else [])
        since, extra = self.follower.extra if self.follower else (0, {})
        ids += [i for i in [*(built[3] if built else []), *extra] if i not in ids]
        n = int(end - start)
        mains, est = np.full(n, np.nan, np.float32), np.zeros((len(ids), n), np.float32)

        def paste(t0, m, e, names):
            a, b = max(start, t0), min(end, t0 + len(m))
            if b <= a:
                return
            to, of = slice(int(a - start), int(b - start)), slice(int(a - t0), int(b - t0))
            part = np.asarray(m[of])
            seen = np.isfinite(part)
            mains[to] = np.where(seen, part, mains[to])
            for i, id in enumerate(names):
                if id in ids:
                    row = est[ids.index(id), to]
                    est[ids.index(id), to] = np.where(seen, np.asarray(e[i, of], np.float32), row)

        if built:
            paste(built[0], built[1], built[2], built[3])
        if self.follower and self.follower.start is not None:
            with self.follower.lock:
                paste(self.follower.start, self.follower.mains, self.follower.est, self.follower.ids)
            for id, w in extra.items():
                a, b = max(start, since), min(end, since + len(w))
                if b > a:
                    est[ids.index(id), int(a - start) : int(b - start)] = w[int(a - since) : int(b - since)]
        return mains, est, ids


def create(db_path=store.DB, follower=None, bridge=None):
    stop = threading.Event()

    @asynccontextmanager
    async def life(app):
        thread = None
        if follower:
            thread = threading.Thread(target=follower.loop, args=(stop,), daemon=True)
            thread.start()
        yield
        stop.set()
        if thread:
            thread.join(15)
        if bridge:
            bridge.close()

    app = FastAPI(title="Home NILM", lifespan=life)
    power = Power(follower)

    @app.exception_handler(KeyError)
    async def missing(_, err):
        return JSONResponse({"detail": f"No such appliance or run: {err.args[0]}"}, 404)

    @app.exception_handler(ValueError)
    async def invalid(_, err):
        return JSONResponse({"detail": str(err)}, 400)

    @app.middleware("http")
    async def same_site_only(request: Request, call_next):
        # Changes must come from this page, not from another site you visit.
        origin = request.headers.get("origin")
        if request.method != "GET" and origin and origin.split("//")[-1] != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-site request refused"}, 403)
        return await call_next(request)

    def change(act, *args):
        db = store.connect(db_path)
        try:
            act(db, *args)
            db.commit()
        finally:
            db.close()
        if follower:
            follower.others = None  # look again at which loads to follow
        if bridge:
            bridge.refresh(db_path)
        return {"ok": True}

    @app.get("/")
    def page():
        return FileResponse(HERE / "app.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/appliances")
    def appliances():
        db = store.connect(db_path)
        now = time.time()
        used = dict(db.execute("SELECT appliance_id, sum(kwh) FROM usage WHERE hour >= ? GROUP BY 1",
                               (_midnight(),)).fetchall())
        seen = follower.seen if follower else {}
        trust = store.settings(db).get("trust", {})
        levels = {r["appliance_id"]: json.loads(r["levels"]) for r in db.execute("SELECT * FROM signature")}
        last = {r[0]: {"start": r[1], "end": r[2]} for r in db.execute(
            "SELECT appliance_id, max(start), end FROM run GROUP BY 1")}
        # Colours 0 to 7, first come first served, so that a device keeps its own.
        slots = [k for k in house.APPLIANCES if k not in house.PART_OF]
        slots += [r["id"] for r in db.execute("SELECT id FROM appliance WHERE source = 'taught' OR"
                                              " (source = 'group' AND named_by = 'you') ORDER BY rowid")]
        out = []
        for row in db.execute("SELECT a.*, l.at, l.watts AS now_watts, l.is_on, l.kwh AS total_kwh"
                              " FROM appliance a LEFT JOIN live l ON l.appliance_id = a.id"
                              " ORDER BY a.kwh_day DESC"):
            a = store.read(row)
            fresh = a["at"] is not None and now - a["at"] < 120
            a["now_watts"] = round(a["now_watts"]) if fresh else None
            a["is_on"] = bool(a["is_on"]) if fresh else None
            a["today_kwh"] = used.get(a["id"], 0.0)
            a["seen"] = seen.get(a["id"]) if fresh else None
            a["settings"] = levels.get(a["id"])
            a["last"] = last.get(a["id"])
            a["trust"] = trust.get(a["id"], 1.0)  # low: many things look like it
            a["slot"] = slots.index(a["id"]) if a["id"] in slots else None
            out.append(a)
        return out

    quiet = {"at": 0.0, "watts": None}

    def always_on():
        """What the home still draws at its quietest over the last two days."""
        if time.time() - quiet["at"] > 600:
            now = int(time.time())
            mains, est, _ = power.read(now - 2 * 86400, now)
            rest = (mains - est.sum(0))[np.isfinite(mains)]
            quiet.update(at=time.time(), watts=round(float(np.percentile(rest, 2))) if len(rest) > 1800 else None)
        return quiet["watts"]

    @app.get("/api/status")
    def status():
        mains = live.read_seconds(follower.frames, int(time.time()) - 60, int(time.time())) if follower else []
        seen = [float(w) for w in mains if np.isfinite(w)]
        built = live.timeline()
        return {"home_watts": round(seen[-1]) if seen else None,
                "always_on": always_on(),
                "problem": follower.error if follower else "Live following is off",
                "history_from": built[0] if built else None,
                "home_assistant": bridge.state if bridge else "not set up"}

    @app.get("/api/model")
    def model():
        """How the trained model is doing, and what the nightly job did last."""
        db = store.connect(db_path)
        kept = store.settings(db)
        known, last = kept.get("upkeep", {}), kept.get("update", {})
        names = {r["id"]: r["name"] for r in db.execute("SELECT id, name FROM appliance")}
        return known | {"trained": bool(follower and follower.ids), "names": names, "update": last,
                        "next": upkeep.planned(known), "late": bool(last) and time.time() - (last.get("good") or 0) > 3 * 86400}

    @app.get("/api/meter")
    def meter(seconds: int = 300):
        """Home power per second up to this moment."""
        end = int(time.time())
        w = live.read_seconds(follower.frames, end - min(seconds, 3600), end) if follower else np.array([])
        return {"end": end, "watts": [None if not np.isfinite(x) else round(float(x)) for x in w]}

    @app.get("/api/events")
    def events(hours: float = 24, limit: int = 400):
        """What ran lately, newest first."""
        db = store.connect(db_path)
        return [dict(r) for r in db.execute(
            "SELECT r.appliance_id AS id, r.start, r.end, r.watts, r.kwh FROM run r JOIN appliance a"
            " ON a.id = r.appliance_id WHERE r.end > ? AND a.status != 'ignored' ORDER BY r.start DESC LIMIT ?",
            (time.time() - hours * 3600, min(limit, 2000)))]

    @app.get("/api/summary")
    def summary():
        """Whole-home kWh now and in the period before, for the same length of time."""
        db = store.connect(db_path)
        now, today = time.time(), _midnight()

        def used(a, b):
            row = db.execute("SELECT sum(kwh), count(*) FROM usage WHERE appliance_id = ? AND hour >= ? AND hour < ?",
                             (store.HOME, a, b)).fetchone()
            return row[0] or 0.0, row[1]

        out = {}
        for key, begin, back in (("today", today, 86400), ("week", now - 7 * 86400, 7 * 86400),
                                 ("month", now - 30 * 86400, 30 * 86400)):
            (kwh, n), (before, m) = used(begin, now), used(begin - back, now - back)
            out[key] = {"kwh": round(kwh, 2), "before": round(before, 2) if m > 0.9 * n else None}
        return out | {"price": store.settings(db).get("price")}

    @app.post("/api/price")
    def price(body: Price):
        if body.price is not None and not 0 <= body.price < 100:
            raise ValueError("Enter a price per kWh, such as 0.15")
        return change(store.set_setting, "price", body.price)

    lesson = {"now": None}

    def known():
        """Appliances the app already follows, for telling them from a new device."""
        if not follower or follower.start is None:
            return None
        db = store.connect(db_path)
        names = {r["id"]: r["name"] for r in db.execute("SELECT id, name FROM appliance")}
        with follower.lock:
            return follower.start, follower.est, follower.shown, [names.get(t.key, t.name) for t in follower.shown]

    def current():
        if lesson["now"] is None:
            raise ValueError("No device is being taught")
        return lesson["now"]

    def look():
        one = current()
        state = teach.read(one, follower.frames, known())
        state["id"] = one.id
        if one.end:
            state |= review(state)
        return state

    def review(state):
        """What this device might already be here as, and whether it ran before."""
        if not state["levels"]:
            return {"alike": [], "past": None}
        db = store.connect(db_path)
        groups = [dict(r) for r in db.execute(
            "SELECT id, name, watts FROM appliance WHERE source = 'group' AND status = 'suggested' AND id != 'busy_cooking'")]
        k = known()
        out = {"alike": teach.alike(state, *(k or (0, None, [], [])), groups), "past": None}
        if jumps := build.load_jumps():
            begin, end, found = jumps
            sure, runs = track.trust(teach.signature("new", state), found)
            days = (end - begin) / 86400
            used = sum((r.end or end - begin) - r.start for r in runs)
            out["past"] = {"trust": sure, "runs": len(runs), "days": round(days),
                           "kwh_day": round(sum(r.watts(end - begin) * ((r.end or end - begin) - r.start)
                                                for r in runs) / 3.6e6 / days, 2) if used else 0.0}
        return out

    @app.get("/api/teach")
    def teaching():
        return look() if lesson["now"] else {"active": False, "name": None}

    @app.post("/api/teach/start")
    def begin(body: Begin):
        if not follower:
            raise ValueError("Live following is off")
        if not body.name.strip():
            raise ValueError("Give the device a name first")
        now = int(time.time())
        if (np.isfinite(live.read_seconds(follower.frames, now - 60, now)).any()
                and not np.isfinite(live.read_seconds(follower.frames, now - 60, now, "leg1_w")).any()):
            raise ValueError("Teaching needs a meter that reports both halves of the supply; yours sends only the total")
        lesson["now"] = teach.Lesson(body.name.strip()[:80], time.time(), id=body.id)
        return look()

    @app.post("/api/teach/tap")
    def tap():
        current().taps.append(time.time())
        return look()

    @app.post("/api/teach/mark")
    def mark(body: Mark):
        current().marks[body.t] = body.mine
        return look()

    @app.post("/api/teach/finish")
    def finish():
        current().end = current().end or time.time()
        return look()

    @app.post("/api/teach/resume")
    def resume():
        current().end = None
        return look()

    @app.post("/api/teach/cancel")
    def cancel():
        lesson["now"] = None
        return {"ok": True}

    @app.post("/api/teach/save")
    def learn(body: Learned):
        one = current()
        one.end = one.end or time.time()
        state = look()
        if body.settings:
            named = {round(s.watts): s.label.strip()[:40] for s in body.settings}
            keep = [i for i, x in enumerate(state["levels"]) if round(x["watts"]) in named]
            state["parts"] = [p | {"level": keep.index(p["level"])} for p in state["parts"] if p["level"] in keep]
            state["levels"] = [state["levels"][i] | {"label": named[round(state["levels"][i]["watts"])]} for i in keep]
        db = store.connect(db_path)
        try:
            id = teach.save(db, one, state, body.name, body.same_as, follower.frames)
            db.commit()
        finally:
            db.close()
        lesson["now"] = None
        change(lambda db: None)
        return {"ok": True, "id": id}

    @app.post("/api/appliances/{id}/forget")
    def forget(id: str):
        return change(store.forget, id)

    @app.get("/api/power")
    def read_power(start: float, end: float, points: int = 900):
        if not 0 < end - start <= 120 * 86400:
            raise ValueError("Choose a range of up to 120 days")
        mains, est, ids = power.read(int(start), int(end))
        n = min(points, len(mains))
        home = buckets(mains, n)
        size = max(1, len(mains) // n)
        clean = lambda v: [None if not np.isfinite(x) else round(float(x)) for x in v]
        return {"start": int(start), "step": size, "home": clean(home),
                "appliances": {id: clean(buckets(e, n)) for id, e in zip(ids, est) if e.any()}}

    @app.get("/api/usage")
    def usage(days: int = 30):
        """kWh per appliance per local day."""
        db = store.connect(db_path)
        rows = db.execute("SELECT appliance_id, date(hour, 'unixepoch', 'localtime') AS day, sum(kwh) AS kwh"
                          " FROM usage WHERE hour >= ? GROUP BY 1, 2 ORDER BY 2",
                          (_midnight() - (days - 1) * 86400,)).fetchall()
        return [dict(r) for r in rows]

    @app.get("/api/appliances/{id}/runs")
    def list_runs(id: str, limit: int = 30):
        db = store.connect(db_path)
        store.get(db, id)
        return [dict(r) for r in db.execute(
            "SELECT start, end, watts, kwh, verdict FROM run WHERE appliance_id = ?"
            " ORDER BY start DESC LIMIT ?", (id, min(limit, 500)))]

    @app.post("/api/appliances/{id}/name")
    def name(id: str, body: Name):
        return change(store.set_name, id, body.name)

    @app.post("/api/appliances/{id}/ignore")
    def ignore(id: str):
        return change(store.set_ignored, id, True)

    @app.post("/api/appliances/{id}/restore")
    def restore(id: str):
        return change(store.set_ignored, id, False)

    @app.post("/api/appliances/{id}/merge")
    def merge(id: str, body: Merge):
        return change(store.merge, id, body.into)

    @app.post("/api/appliances/{id}/split")
    def split(id: str):
        return change(store.split, id)

    @app.post("/api/appliances/{id}/verdict")
    def verdict(id: str, body: Verdict):
        return change(store.set_verdict, id, body.start, body.verdict)

    return app


def _midnight():
    t = time.localtime()
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 lets other devices at home open it; there is no login")
    ap.add_argument("--live", type=Path, default=source.LIVE, help="database your meter's adapter writes to")
    a = ap.parse_args()
    model = build.found()
    if not model:
        print("No trained model yet: showing live power, loads found by nilm.build and devices you teach.", flush=True)
    bridge = ha.from_env()
    follower = live.Live(model, frames=a.live, publish=bridge.publish if bridge else None, watch=install.CURRENT)
    uvicorn.run(create(follower=follower, bridge=bridge), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
