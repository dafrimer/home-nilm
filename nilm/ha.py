"""Show appliances in Home Assistant through MQTT discovery.

Every named appliance becomes one device with power (W), energy (kWh, ready
for the Energy dashboard) and running (on/off). Nothing needs configuring in
Home Assistant beyond its MQTT integration. Renaming an appliance in the app
renames it there; ignoring or merging it removes it.

Set in the environment, or in a file named .env next to this project:

    NILM_MQTT_HOST=homeassistant.local
    NILM_MQTT_PORT=1883
    NILM_MQTT_USER=...
    NILM_MQTT_PASSWORD=...
"""
import json
import os
import threading
import time

import paho.mqtt.client as mqtt

from . import data, store

PREFIX = "homeassistant"
ROOT = "home_nilm"
SENSORS = {
    "power": ("sensor", {"name": "Power", "device_class": "power", "state_class": "measurement",
                         "unit_of_measurement": "W", "value_template": "{{ value_json.watts }}"}),
    "energy": ("sensor", {"name": "Energy", "device_class": "energy",
                          "state_class": "total_increasing", "unit_of_measurement": "kWh",
                          "suggested_display_precision": 2,
                          "value_template": "{{ value_json.kwh }}"}),
    "running": ("binary_sensor", {"name": "Running", "device_class": "running",
                                  "value_template": "{{ value_json.on }}"}),
}


def discovery(id, name):
    """{topic: config} that makes Home Assistant create one appliance."""
    out = {}
    for key, (kind, extra) in SENSORS.items():
        out[f"{PREFIX}/{kind}/{ROOT}/{id}_{key}/config"] = extra | {
            "unique_id": f"{ROOT}_{id}_{key}",
            "default_entity_id": f"{kind}.nilm_{id}_{key}",
            "state_topic": f"{ROOT}/{id}/state",
            "availability_topic": f"{ROOT}/status",
            "expire_after": 300,
            "device": {"identifiers": [f"{ROOT}_{id}"], "name": name,
                       "manufacturer": "Home NILM", "model": "Estimated from whole-home power"},
        }
    return out


class Bridge:
    def __init__(self, host, port=1883, user=None, password=None):
        self.state = "connecting"
        self.known = {}  # id -> name as last announced
        self.lock = threading.Lock()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="home-nilm")
        if user:
            self.client.username_pw_set(user, password)
        self.client.will_set(f"{ROOT}/status", "offline", retain=True)
        self.client.on_connect = self._connected
        self.client.on_disconnect = self._lost
        self.client.on_message = self._message
        self.client.reconnect_delay_set(1, 120)
        self.client.connect_async(host, port, keepalive=60)
        self.client.loop_start()

    def _connected(self, client, _, __, reason, ___):
        if reason.is_failure:
            self.state = f"refused: {reason}"
            return
        self.state = "connected"
        client.publish(f"{ROOT}/status", "online", retain=True)
        client.subscribe(f"{PREFIX}/status")
        client.subscribe(f"{PREFIX}/+/{ROOT}/+/config")
        with self.lock:
            self.known.clear()  # announce everything again

    def _lost(self, *_):
        if not self.state.startswith("refused"):
            self.state = "disconnected, retrying"

    def _message(self, client, _, message):
        if message.topic == f"{PREFIX}/status":
            if message.payload == b"online":  # Home Assistant restarted
                with self.lock:
                    self.known.clear()
            return
        # Our own retained announcements from an earlier run: remember them, so
        # an appliance ignored while we were away is still taken down.
        id = message.topic.split("/")[-2].rsplit("_", 1)[0]
        if message.payload:
            with self.lock:
                self.known.setdefault(id, None)

    def refresh(self, db_path):
        """Announce new names and remove appliances no longer shown."""
        if self.state != "connected":
            return
        db = store.connect(db_path)
        want = {r["id"]: r["name"] for r in db.execute(
            "SELECT id, name FROM appliance WHERE status = 'known' OR (source = 'model' AND status = 'suggested')")}
        db.close()
        with self.lock:
            for id, name in want.items():
                if self.known.get(id) != name:
                    for topic, config in discovery(id, name).items():
                        self.client.publish(topic, json.dumps(config), qos=1, retain=True)
                    self.known[id] = name
            for id in [i for i in self.known if i not in want]:
                for topic in discovery(id, ""):
                    self.client.publish(topic, "", qos=1, retain=True)
                del self.known[id]

    def publish(self, db_path):
        self.refresh(db_path)
        if self.state != "connected":
            return
        db = store.connect(db_path)
        rows = db.execute(
            "SELECT coalesce(a.merged_into, a.id) AS id, sum(l.watts) AS watts, max(l.is_on) AS is_on,"
            " sum(l.kwh) AS kwh FROM live l JOIN appliance a ON a.id = l.appliance_id"
            " WHERE a.status != 'ignored' AND l.at > ? GROUP BY 1", (time.time() - 120,)).fetchall()
        db.close()
        for r in rows:
            if r["id"] not in self.known:
                continue  # a load nobody has named yet
            self.client.publish(f"{ROOT}/{r['id']}/state", json.dumps(
                {"watts": round(r["watts"]), "kwh": round(r["kwh"], 4), "on": "ON" if r["is_on"] else "OFF"}))

    def close(self):
        if self.state == "connected":
            self.client.publish(f"{ROOT}/status", "offline", retain=True).wait_for_publish(3)
        self.client.disconnect()
        self.client.loop_stop()


def from_env():
    """A Bridge from the settings above, or None when no host is given."""
    env = dict(os.environ)
    file = data.ROOT / ".env"
    if file.exists():
        for line in file.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                env.setdefault(key.strip(), value.strip().strip("\"'"))
    if not env.get("NILM_MQTT_HOST"):
        return None
    return Bridge(env["NILM_MQTT_HOST"], int(env.get("NILM_MQTT_PORT", 1883)),
                  env.get("NILM_MQTT_USER"), env.get("NILM_MQTT_PASSWORD"))
