"""Optional: export real meters from Home Assistant, to check a model against.

Runs inside the Home Assistant container and prints JSON. Read-only: it opens
the recorder database without write access and takes only the sensors you name.

    docker exec -i homeassistant python3 - --hourly dryer_kwh=sensor.dryer_energy \
        --recent dryer_running=binary_sensor.dryer_running dryer_kwh_new=sensor.dryer_energy \
        --thermostat climate.living_room < ha_export.py > data/ha/truth.json

--hourly takes months of hourly statistics, --recent every change of about the last
ten days. The names on the left are what nilm.check and `meter` in house.toml use.
"""
import argparse
import json
import sqlite3
import sys

pair = lambda text: tuple(text.split("=", 1))
ap = argparse.ArgumentParser()
ap.add_argument("--db", default="/config/home-assistant_v2.db")
ap.add_argument("--hourly", nargs="*", type=pair, default=[], metavar="NAME=ENTITY")
ap.add_argument("--recent", nargs="*", type=pair, default=[], metavar="NAME=ENTITY")
ap.add_argument("--thermostat", metavar="ENTITY")
a = ap.parse_args()
db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True, timeout=30)
out = {"hourly": {}, "recent": {}}
for name, id in a.hourly:
    out["hourly"][name] = db.execute(
        "SELECT s.start_ts, s.mean, s.min, s.max, s.state, s.sum FROM statistics s"
        " JOIN statistics_meta m ON m.id = s.metadata_id WHERE m.statistic_id = ?"
        " ORDER BY 1", (id,)).fetchall()
for name, id in a.recent:
    out["recent"][name] = db.execute(
        "SELECT s.last_updated_ts, s.state FROM states s JOIN states_meta m"
        " ON m.metadata_id = s.metadata_id WHERE m.entity_id = ? ORDER BY 1", (id,)).fetchall()
if a.thermostat:
    out["recent"]["thermostat"] = [
        (t, json.loads(attrs).get("hvac_action")) for t, attrs in db.execute(
            "SELECT s.last_updated_ts, a.shared_attrs FROM states s JOIN states_meta m"
            " ON m.metadata_id = s.metadata_id JOIN state_attributes a"
            " ON a.attributes_id = s.attributes_id WHERE m.entity_id = ? ORDER BY 1", (a.thermostat,)) if attrs]
json.dump(out, sys.stdout)
