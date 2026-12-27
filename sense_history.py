# /// script
# requires-python = ">=3.11"
# dependencies = ["sense-energy==0.15.2", "numpy"]
# ///
"""Download per-second history from Sense: the whole home and each device.

    uv run sense_history.py --days 85

One compressed file per day in data/hist, newest first. Days already saved are
skipped, so it can be stopped and restarted. A day runs 08:00 to 08:00 UTC.
Requests go out one at a time with a pause between them.
"""
import argparse
import asyncio
import datetime as dt
import json
import os
import time
from pathlib import Path

import aiohttp
import numpy as np
from sense_energy import ASyncSenseable

import sense_logger as sl

BASE = "https://api.sense.com/apiservice/api/v1/"
OUT = Path(os.environ.get("NILM_DATA", Path(__file__).parent / "data")) / "hist"
DAY = 86400
DEVICE_CHUNK = 43200  # the most seconds Sense returns for a device at once
MIN_KWH = 0.003  # a device below this for the day was not really used
SKIP = {"always_on", "unknown", "solar"}
NO_DATA = -32768


class Client:
    def __init__(self, session, pause):
        self.session, self.pause = session, pause
        self.api = ASyncSenseable(client_session=session)
        sl.load_auth(self.api)
        self.monitor = self.api.sense_monitor_id

    async def get(self, path):
        for attempt in range(8):
            await asyncio.sleep(self.pause)
            try:
                async with self.session.get(
                    BASE + path, headers=self.api.headers, timeout=aiohttp.ClientTimeout(90)
                ) as r:
                    if r.status == 200:
                        return await r.json(content_type=None)
                    status = r.status
                if status == 401:
                    await sl.refresh_session(self.api)
                    continue
                sl.log(f"HTTP {status}, waiting")
            except (aiohttp.ClientError, TimeoutError) as err:
                sl.log(f"{type(err).__name__}, waiting")
            await asyncio.sleep(min(300, 5 * 2**attempt))
        raise RuntimeError("Sense stopped answering")

    async def seconds(self, start, count, device=None):
        """Rows of [min, max, (solar min, solar max)] watts, one per second."""
        path = (f"app/history/usage?monitor_id={self.monitor}&granularity=SECOND"
                f"&start={start:%Y-%m-%dT%H:%M:%S}.000Z&frames={count}")
        body = await self.get(path + (f"&device_id={device}" if device else ""))
        if "totals" not in body:
            raise RuntimeError(body.get("error_reason", "no data"))
        rows = np.array(body["totals"], dtype=np.int32)
        rows = np.clip(rows, -32767, 32767)
        out = np.full((count, rows.shape[1]), NO_DATA, np.int16)
        out[: len(rows)] = rows
        for lo in range(0, out.shape[1], 2):  # Sense marks "no data" as min > max
            out[out[:, lo] > out[:, lo + 1], lo : lo + 2] = NO_DATA
        return out

    async def active(self, start):
        body = await self.get(f"app/monitors/{self.monitor}/history/usage?scale=DAY"
                              f"&start={start:%Y-%m-%dT%H:%M:%S}")
        return {d["id"]: d["name"] for d in body.get("device_breakdown", [])
                if d["id"] not in SKIP
                and d.get("consumption", {}).get("usage_total_kwh", 0) >= MIN_KWH}


async def fetch_day(client, start):
    names = await client.active(start) | await client.active(start + dt.timedelta(days=1))
    data = {"mains": await client.seconds(start, DAY)}
    for id in names:
        parts = [await client.seconds(start + dt.timedelta(seconds=s), DEVICE_CHUNK, id)
                 for s in range(0, DAY, DEVICE_CHUNK)]
        both = np.concatenate(parts)[:, :2]
        if both.max() > 0:
            data[f"dev_{id}"] = both
    return data, names


async def main(days, pause):
    OUT.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.now(dt.UTC)
    last = (today - dt.timedelta(hours=8)).replace(hour=8, minute=0, second=0, microsecond=0)
    async with aiohttp.ClientSession() as session:
        client = Client(session, pause)
        devices = await client.get(f"app/monitors/{client.monitor}/devices")
        (OUT / "devices.json").write_text(json.dumps(devices, indent=1))
        for back in range(1, days + 1):
            start = last - dt.timedelta(days=back)
            path = OUT / f"{start:%Y-%m-%d}.npz"
            if path.exists():
                continue
            t = time.time()
            data, names = await fetch_day(client, start)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, start=int(start.timestamp()), **data)
            tmp.replace(path)
            sl.log(f"{start:%Y-%m-%d}: {len(data) - 1} devices, "
                   f"{(data['mains'][:, 0] != NO_DATA).mean():.0%} of mains, {time.time() - t:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=85)
    ap.add_argument("--pause", type=float, default=0.7, help="seconds between requests")
    a = ap.parse_args()
    asyncio.run(main(a.days, a.pause))
