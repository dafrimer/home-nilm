# /// script
# requires-python = ">=3.11"
# dependencies = ["sense-energy==0.15.2", "pandas>=2.2", "pyarrow", "pytest"]
# ///
"""Runs the logger against a fake Sense server. uv run test_sense_logger.py"""
import asyncio
import sqlite3
import sys
import time

import msgpack
import pytest
import sense_energy.asyncsenseable as lib
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

import sense_logger as sl


def frame(w, **devices):
    return {
        "w": w, "channels": [w * 0.6, w * 0.4], "voltage": [121.0, 120.5], "hz": 60.0,
        "epoch": 1, "devices": [{"id": k, "name": k.title(), "w": v} for k, v in devices.items()],
    }


def pack(kind, payload):
    return b"".join(msgpack.packb(x) for x in (kind, 1, payload))


def test_records_through_drop_and_expired_token(tmp_path, monkeypatch):
    connections, renewals = [], []

    async def handler(ws):
        connections.append(ws.request.path)
        await ws.send(pack("hello", {"online": True}))
        n = len(connections)
        if n == 1:  # two frames, then the line drops
            await ws.send(pack("realtime_update", frame(500, fridge=120, kettle=300)))
            await ws.send(pack("realtime_update", frame(200, fridge=120.2)))
        elif n == 2:  # token expired
            await ws.send(pack("error", {"authorized": False, "error_reason": "Unauthorized"}))
        else:
            for w in (210, 220, 230):
                await ws.send(pack("realtime_update", frame(w, fridge=125)))
            await asyncio.sleep(30)

    async def renew(self):
        renewals.append(1)
        self._set_auth_data({"access_token": "NEW", "user_id": 1, "refresh_token": "r2"})

    monkeypatch.setattr(lib.ASyncSenseable, "renew_auth", renew)
    monkeypatch.setattr(lib, "ws_connect", lambda url, ssl, **kw: connect(url, **kw))
    monkeypatch.setattr(sl, "HOME", tmp_path)
    monkeypatch.setattr(sl, "AUTH", tmp_path / "auth.json")
    (tmp_path / "auth.json").write_text(
        '{"access_token":"OLD","refresh_token":"r","user_id":1,"device_id":"d","monitor_id":7}'
    )

    async def go():
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(lib, "WS_URL", f"ws://127.0.0.1:{port}/%s?t=%s")
            await sl.record(tmp_path / "s.db", seconds=9)

    asyncio.run(go())
    db = sqlite3.connect(tmp_path / "s.db")
    assert [r[0] for r in db.execute("SELECT w FROM frame ORDER BY t")] == [500, 200, 210, 220, 230]
    assert db.execute("SELECT leg1_w, leg2_v, hz FROM frame").fetchone() == (300.0, 120.5, 60.0)
    assert [r[0] for r in db.execute("SELECT w FROM device_w WHERE device_id='kettle' ORDER BY t")] == [300, 0]
    # 120 -> 120.2 is below the threshold; 125 is stored once, not three times
    assert [r[0] for r in db.execute("SELECT w FROM device_w WHERE device_id='fridge' ORDER BY t")] == [120, 125]
    assert len(renewals) == 1
    assert connections[1].endswith("t=OLD") and connections[2].endswith("t=NEW")
    assert '"NEW"' in (tmp_path / "auth.json").read_text()


def test_grid_fills_short_gaps_only(tmp_path):
    db = sl.open_db(tmp_path / "s.db")
    t0 = 1_800_000_000
    # 0-59 s, an 18 s hole, 78-119 s, a 5 min hole, 420-479 s
    times = [*range(0, 60), *range(78, 120), *range(420, 480)]
    db.executemany("INSERT INTO frame(t, w) VALUES (?, ?)", [(t0 + s, 100.0) for s in times])
    db.execute("INSERT INTO device VALUES ('k', 'Kettle', '')")
    db.executemany("INSERT INTO device_w VALUES ('k', ?, ?)", [(t0 + 30, 1500), (t0 + 90, 0)])
    g = sl.to_grid(db, 6)
    at = lambda col, s: g[col].iloc[s // 6]
    assert len(g) == 80
    assert at("w", 66) == 100  # short hole filled
    assert g.w.iloc[120 // 6 : 420 // 6].isna().all()  # long hole left empty
    assert g["dev:Kettle"].iloc[120 // 6 : 420 // 6].isna().all()
    assert [at("dev:Kettle", s) for s in (0, 36, 84, 96)] == [0, 1500, 1500, 0]


def test_off_while_not_running(tmp_path):
    db = sl.open_db(tmp_path / "s.db")
    sl.Recorder(db).on_payload(frame(500, kettle=300))
    time.sleep(0.05)
    sl.Recorder(db).on_payload(frame(100, fridge=90))  # restarted
    assert db.execute("SELECT w FROM device_w WHERE device_id='kettle' ORDER BY t DESC").fetchone() == (0,)


def test_keeps_power_steps(tmp_path):
    db = sl.open_db(tmp_path / "s.db")
    rec = sl.Recorder(db)
    rec.on_payload(frame(100) | {"frame": 9, "deltas": [{"channel": 1, "w": 34.0}]})
    rec.on_payload(frame(100) | {"frame": 10, "deltas": []})
    assert db.execute("SELECT frame, steps FROM delta").fetchall() == [(9, '[{"channel": 1, "w": 34.0}]')]


def test_refuses_second_recorder(tmp_path):
    db = sl.open_db(tmp_path / "s.db")
    db.execute("INSERT INTO frame(t, w) VALUES (?, 1)", (time.time(),))
    db.commit()
    with pytest.raises(SystemExit, match="Another recorder"):
        asyncio.run(sl.record(tmp_path / "s.db", 1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
