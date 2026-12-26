import asyncio
import json
import socket
import threading
import time

import paho.mqtt.client as mqtt
import pytest

from nilm import ha, store


@pytest.fixture
def broker():
    from amqtt.broker import Broker

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    loop, ready = asyncio.new_event_loop(), threading.Event()
    config = {"listeners": {"default": {"type": "tcp", "bind": f"127.0.0.1:{port}"}},
              "plugins": {"amqtt.plugins.authentication.AnonymousAuthPlugin": {"allow_anonymous": True}}}

    async def start():
        b = Broker(config)
        await b.start()
        return b

    def run():
        asyncio.set_event_loop(loop)
        loop.box = loop.run_until_complete(start())
        ready.set()
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    assert ready.wait(10)
    yield port
    asyncio.run_coroutine_threadsafe(loop.box.shutdown(), loop).result(10)
    loop.call_soon_threadsafe(loop.stop)


def until(what, seconds=8):
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        time.sleep(0.05)
    return False


def test_announces_updates_renames_and_removes(broker, tmp_path):
    path = tmp_path / "n.db"
    db = store.connect(path)
    for id, name in (("dryer", "Dryer"), ("microwave", "Microwave")):
        store.save_appliance(db, id, name, "sense", "known", "model",
                             watts=1000, minutes=5, per_day=1, kwh_day=1, by_hour=[0] * 24)
        db.execute("INSERT INTO live VALUES (?,?,?,?,?,?)", (id, time.time(), 5400.4, 1, 12.5, 0))
    db.commit()

    got = {}
    home = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    home.on_message = lambda c, u, m: got.__setitem__(m.topic, m.payload)
    home.connect("127.0.0.1", broker)
    home.subscribe("#")
    home.loop_start()
    bridge = ha.Bridge("127.0.0.1", broker)
    try:
        assert until(lambda: bridge.state == "connected")
        bridge.publish(path)
        topic = "homeassistant/sensor/home_nilm/dryer_power/config"
        assert until(lambda: "home_nilm/dryer/state" in got and topic in got)
        assert json.loads(got[topic])["device"]["name"] == "Dryer"
        assert json.loads(got["home_nilm/dryer/state"]) == {"watts": 5400, "kwh": 12.5, "on": "ON"}
        assert got["home_nilm/status"] == b"online"

        store.set_name(db, "dryer", "Laundry dryer")
        store.set_ignored(db, "microwave", True)
        db.commit()
        bridge.refresh(path)
        assert until(lambda: json.loads(got[topic])["device"]["name"] == "Laundry dryer")
        assert until(lambda: got["homeassistant/sensor/home_nilm/microwave_power/config"] == b"")
    finally:
        bridge.close()
        assert until(lambda: got.get("home_nilm/status") == b"offline")
        home.loop_stop()
        db.close()
