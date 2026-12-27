# Adding another power meter

The app, the model and everything in `nilm/` never talk to a meter. They read two
things from disk. An **adapter** is any program that writes them, so supporting a new
meter means writing one or two small scripts and changing nothing else.

| | What | Needed for |
|---|---|---|
| **Live readings** | a SQLite file with one row per reading | the app, teaching devices |
| **History** | one file per day of per-second power | finding unknown loads, training a model |

The Sense adapter is `sense_logger.py` (live) and `sense_history.py` (history).
The shortest complete example is [nilm/demo.py](../nilm/demo.py), which plays a
made-up home through the same two doors.

## What the meter must be able to do

- **A reading every second or faster.** Appliances are recognised by jumps in power. With a
  reading every 10 seconds or more, neither the jumps nor the model will work.
- **Watts used by the home**, not net of solar: add solar production back in.
- **Both halves of a 240 V supply**, ideally. They tell 120 V from 240 V loads. Without them
  the app still works, but devices cannot be taught. Single-phase homes
  (most of the world outside North America) have not been tried at all.

## Live readings

```python
from nilm import source

db = source.open_live("data/mymeter.db")
source.add(db, t, watts, leg1_watts, leg2_watts)   # t in unix seconds; legs may be left out
db.commit()                                        # at least every 5 seconds
```

Then start the app with it:

```powershell
uv run python -m nilm.app --live data/mymeter.db
```

Reconnect by yourself after a dropped connection, and leave gaps empty: never repeat the
last value to fill them.

## History

```python
source.save_day(start, watts)      # 86,400 values from `start`; NaN where unknown
source.save_names({})              # once
```

- Every day must start at the same UTC hour. Any hour will do.
- `watts` may also have two columns, the lowest and highest within each second.
- **If your meter names devices itself**, pass its readings too, and the names once:
  `save_day(start, watts, {"id7": fridge_watts})`, `save_names({"id7": "Fridge"})`.
  They become hints for the labels a model is trained on. They may be wrong in power and
  sloppy in time; [labels.py](../nilm/labels.py) corrects that against the whole home.
- **If it does not**, you still get live power, unknown loads and teaching. Training the
  network needs labels from somewhere, for example smart plugs passed in as devices.

A meter with no history to download can build it by saving its own live readings, one day at a time.

The nightly job runs the Sense download. Give it yours with
`uv run python -m nilm.update --daily --fetch "uv run my_history.py"`, or `--fetch ""` when nothing has to be fetched.

## Check it

```powershell
uv run python -m nilm.source --live data/mymeter.db
```

It says in plain words what is missing.

## Contributing one

1. Put it in `adapters/<meter>/` with a short README: what hardware, how to log in, how fast it reads.
2. Keep passwords and tokens outside the project folder, and store tokens rather than passwords.
3. Be gentle with cloud services: one request at a time, with pauses, and longer ones after an error.
4. Add a test that runs without the meter, as `test_sense_logger.py` does, with invented readings.
5. Name the project or documentation you learned the protocol from in [CREDITS.md](../CREDITS.md),
   and check that its license allows what you do.

Meters that report every second and would fit well: Emporia Vue with ESPHome, IoTaWatt,
Shelly EM and other meters already in Home Assistant. None of these exists yet, and the
speed of each needs checking first.
