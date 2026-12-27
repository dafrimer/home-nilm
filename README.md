# Home NILM

**See which appliances are using power, from one whole-home reading, on your own computer.**

Your power meter knows the total. This project works out what is behind it: it finds loads by
itself, asks you to name the ones it cannot place, learns a device when you switch it on and off,
and shows the result in its own app and in Home Assistant. The technique is called non-intrusive
load monitoring, or NILM.

![Live power with a bubble per running device and a feed of what ran lately](docs/images/now.png)

<sub>All pictures show the built-in simulated home.</sub>

It works with a **Sense** monitor today. Other meters connect through a
[small adapter](docs/adapters.md), and contributions are welcome.

## Try it without a meter

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and git, then:

```powershell
git clone https://github.com/dafrimer/home-nilm
```

```powershell
cd home-nilm
```

```powershell
uv run python -m nilm.demo
```

Open http://localhost:8766. A made-up home runs live: name its unknown loads and watch them
switch on. The first start downloads about 3 GB, mostly PyTorch.

## Use it with a Sense monitor

Log in once. Your password is not stored; the session Sense returns is, in `.sense-nilm` in your user folder.

```powershell
uv run sense_logger.py login
```

Record live power, and leave this running:

```powershell
uv run sense_logger.py record
```

In a second terminal, start the app and open http://localhost:8765:

```powershell
uv run python -m nilm.app
```

You now have live power and can teach devices. To have it look for loads by itself, download
per-second history (30 to 90 days is good; it takes a while, and can be stopped and restarted):

```powershell
uv run sense_history.py --days 30
```

```powershell
uv run python -m nilm.build
```

After that, leave this running. It fetches new days every night at 01:30 and rebuilds the history
(without `--daily` it does so once):

```powershell
uv run python -m nilm.update --daily
```

> Sense has no official public API. The adapter uses the same one as its app, through the
> [sense_energy](https://github.com/scottbonline/sense) library, so it can stop working at any time.
> It sends one request at a time with pauses in between. Use it at your own risk.

## What you get, step by step

| | Needs | Gives you |
|---|---|---|
| 1 | live readings | power now, teaching devices |
| 2 | + history | loads found by themselves, usage per day |
| 3 | + a trained model | loads with changing power too, such as fridges and heat pumps |

A model fits only the home it was trained on, so none is included. See [Train a model](#train-a-model-for-your-home).

## The app

- **Now**: live watts, a bubble per running device sized by its power, what ran
  lately, and totals. Set a price per kWh to see cost.
- **Devices**: your devices, then the loads that need a name. Such a card turns
  amber while its load is running (dashed when it only might be) and lists when
  it ran in the last day. Pick a suggestion, type a name, merge or ignore it.
- **Usage**: power over time by device, energy by device, and energy per day.

![Devices, and found loads waiting for a name](docs/images/devices.png)

### Teaching it a device

Press **Teach a device**, name it, then follow the page: turn the device on,
leave each setting for about 15 seconds, turn it off, and preferably do it all
once more. Tap "I just switched it" when other things are switching too. Then
name the settings and save. If it matches a load that needed a name, the page
offers to link the two. "Teach it again" and "Forget it" are in the device's
details.

How well this works was measured with devices simulated on top of one home's
real recordings, 30 lessons each, used twice:

| Device | Learned exactly, no tapping | With tapping |
| --- | --- | --- |
| Kettle, 1,500 W | 97% | 100% |
| Heater, 750 / 1,500 W | 93% | 93% |
| Hair dryer, 3 settings | 60% | 90% |
| TV, 130 W | 67% | 73% |
| Lamp, 60 W | 50% | 70% |
| Fan, 40 / 60 / 90 W | 13% | 10% |

A 120 V device shows as on 10 to 15 seconds after it is switched on, a load
found by the app itself after about 35. In 12 hours of recording, invented
devices of 600 W and up were never "seen"; ones of 60 to 130 W were, 6 to 33
times, so small devices will show some false use. Two devices of the same power
on the same half of the supply cannot be told apart.

### On a phone

`uv run python -m nilm.app --host 0.0.0.0` lets other devices on your network
open `http://<this computer>:8765`. There is no login: anyone on the network
can then see and change everything, so never forward the port to the internet.

## Home Assistant

The app publishes through MQTT discovery, so nothing is configured in Home
Assistant beyond its MQTT integration. Create a file named `.env` in this folder:

```
NILM_MQTT_HOST=homeassistant.local
NILM_MQTT_PORT=1883
NILM_MQTT_USER=your-mqtt-user
NILM_MQTT_PASSWORD=your-mqtt-password
```

and restart the app. Each appliance becomes a device with three entities:

| Entity | Meaning |
|---|---|
| `sensor.nilm_<id>_power` | watts now, about 20 s behind |
| `sensor.nilm_<id>_energy` | kWh, only ever grows; works in the Energy dashboard. Counted 10 minutes late, when estimates have settled |
| `binary_sensor.nilm_<id>_running` | on or off |

Renaming in the app renames the device; ignoring or merging removes it. Devices
you taught, and found loads you have named, are published too.

## Train a model for your home

Optional, and needs an NVIDIA graphics card with about 4 GB free, about 80 days of history, and a meter
that names some devices itself, as Sense does. Write down which appliances to learn:

```powershell
uv run python -m nilm.setup
```

This makes a first `house.toml` by checking each of the meter's devices against jumps in home
power. Read it through; [house.example.toml](house.example.toml) explains every field. It gets the
large loads right more often than the small ones, and does not see that two entries are one machine.

```powershell
uv run python -m nilm.train --name a --steps 9000 --clean 0 --drop 0.2 --stretch 0.2
```

The newest 8 days are held back, so the printed scores are for days the model never saw.
If you like them, put the model to use; a running app switches to it by itself:

```powershell
uv run python -m nilm.install a
```

```powershell
uv run python -m nilm.build
```

Better: train two or three with other names and `--seed`, and install them together, since their
average is steadier. For daily use, train the same ones again with `--everything` under new names, then
`nilm.install new1 new2 --scores-from a b`: the app shows the scores of the held-back twins, because a
model cannot be judged fairly on days it has learned from.

Only training needs the graphics card. The app itself runs on the processor too: with three
networks an update takes about 0.2 s on a desktop computer.

## Keep the model up to date

Homes change: a new water heater, a first summer, a meter that renames a device. With a trained
model, `nilm.update --daily` also looks after it, and the Devices page shows how it is doing.

| When | What | Then |
|---|---|---|
| nightly | fetch new days, rebuild the history | the app shows when this has failed for three days |
| weekly | score the model on days it has never seen | you are told which devices it recognises less well |
| every four weeks | train a new model and let it compete with the old one | the winner is used; the app switches without a restart |

- **A fair contest.** Both models are judged on the newest 14 days, which neither has seen. The new
  one must have had at least 14 other new days to learn from, so the first contest comes four weeks
  after you trained. What wins is installed exactly as it was tested.
- **Winning by luck is not enough.** The 14 days are redrawn at random thousands of times, and the
  new model has to win 95% of those redraws, without becoming clearly worse at any one appliance.
  In simulations about 1 in 20 equally good models still got through.
- **Does it help?** In a rehearsal, a network with four more weeks of history scored 0.907 against 0.864 on the
  two weeks after; the fridges gained most. See [the document](docs/model-and-experiments.md#9-beyond-the-network).
- **Your word counts.** Runs you marked right or wrong correct the labels, in training and in the contest.
- **It refuses to learn nonsense.** When the meter stops reporting a device that the model still
  sees running, retraining waits until `house.toml` names the device's new id. Otherwise the
  new model would learn that your fridge is always off.
- An appliance used daily that nobody sees any more is mentioned: if you replaced it, put its new
  power in `house.toml`.

A retraining takes about an hour on an RTX 3090 Ti and needs an NVIDIA card; without one only the
other jobs run. To do any of it by hand, or to go back to the model from before:

```powershell
uv run python -m nilm.upkeep check
```

```powershell
uv run python -m nilm.upkeep retrain
```

```powershell
uv run python -m nilm.upkeep undo
```

## Run it on a server

The [Dockerfile](Dockerfile) makes one image for all three programs, without root and for x86 processors. Everything
it keeps is in `/state`: the login, recordings, `models/` and `house.toml`. Put that on a local disk, not a network
share, because the programs share SQLite files. Give all three the same volume:

```powershell
docker build -t home-nilm .
```

```powershell
docker run -it --rm -v home-nilm:/state home-nilm login
```

```powershell
docker run -d --name nilm-record --restart unless-stopped -v home-nilm:/state home-nilm record
```

```powershell
docker run -d --name nilm-update --restart unless-stopped -e TZ=Etc/UTC -v home-nilm:/state home-nilm update
```

```powershell
docker run -d --name nilm-app --restart unless-stopped -e TZ=Etc/UTC -p 127.0.0.1:8765:8765 -v home-nilm:/state home-nilm app
```

Set `TZ` to your own time zone. **The app has no login**, and it shows when people are home. Never put it on the
internet; let a VPN or a proxy with a login guard it.

A new model needs an NVIDIA card. Without one the nightly job skips that step, so train on another computer and copy
`models/current.pt` over. The app picks it up by itself.

## How good is it

Measured in one real home: trained on 76 days, scored on eight later days against the corrected
labels. Yours will differ. F1 is 1.00 when every second is right. The last column is the share of an
appliance's energy put in the right second.

| Appliance | F1 | Energy placed |
| --- | --- | --- |
| EV charger | 1.00 | 97% |
| Water heater | 1.00 | 100% |
| Oven elements (3 kW) | 1.00 | 100% |
| Dryer, high heat | 0.98 | 98% |
| Heat pump | 0.96 | 92% |
| Oven at full power | 0.91 | 91% |
| Fridge 2 | 0.82 | 80% |
| Fridge 3 | 0.77 | 77% |
| Dryer, low heat | 0.72 to 0.90 | 77% |
| 1 kW load | 0.73 | 63% |
| Freezer | 0.62 | 68% |
| Microwave | 0.52 | 7% |

- The labels come from Sense, corrected by the same jump decoder the model
  uses, so scores for fixed-power appliances (water heater, dryer, oven) are
  partly circular. `nilm.check` is the independent test: against the thermostat
  the heat pump scores 0.95, the same as Sense itself.
- Some settings were chosen after seeing scores on these days, so expect
  slightly less on new ones.
- The oven was identified by its size and rhythm, not confirmed by anyone.
- When the heat pump, oven, cooktop and EV overlap, a smaller load can be lost:
  the model found between 20 and 82% of one dryer load, depending only on
  where the recording it was given started.
- The last minute or so of the live view is less certain than the history,
  because the model has not yet seen what comes next: 0.90 for the heat pump
  20 seconds behind. Energy is therefore counted ten minutes late.

## How it works

1. An adapter delivers per-second history and live power. For Sense these are
   `sense_history.py` and `sense_logger.py` (about two readings a second).
2. `nilm/labels.py` builds training labels. Sense's own device readings are not
   good enough: it reports 240 V appliances at half power, misses and invents
   runs, and drops the water heater after exactly 2,209 s even when it is still
   heating. So for
   fixed-power appliances the jumps in home power decide, and Sense is a hint.
3. `nilm/model.py` is a network (1-D U-Net with a small transformer) that reads
   hours of home power at once and estimates every appliance for every second.
4. `nilm/decode.py` checks its opinion on fixed-power appliances against real
   jumps in power, over all combinations of what could be on. Those appliances
   are then subtracted, and the network looks a second time at what remains,
   because a heat pump is easily lost under an oven and a water heater.
5. `nilm/detect.py` looks at what is left over, pairs switch-ons with
   switch-offs, groups similar runs, and suggests names. Groups that chance
   alone would produce are dropped.
6. `nilm/teach.py` learns a device from a lesson, and `nilm/track.py` follows
   taught devices and found loads by their jumps in power. The live recording
   has both halves of the 240 V supply. A 120 V device loads only one, so the
   difference between them hides every 240 V appliance, and a jump on one half
   is never credited to one.

## Learn how it was made

- [docs/model-and-experiments.md](docs/model-and-experiments.md): Seq2Point, our
  model, how they learn, and every experiment with its result, including what failed.
- [notebooks/](notebooks/README.md): seven Jupyter notebooks that rebuild it step by step.

```powershell
uv run --group notebooks jupyter lab notebooks
```

## The data

`data/nilm.db` is SQLite and safe to read while the app runs.

| Table | One row per |
|---|---|
| `appliance` | appliance: name, who named it, status, typical watts and minutes, suggestions with reasons, test scores |
| `run` | time it ran: start, end, watts, kWh, your verdict |
| `usage` | appliance and hour: kWh |
| `live` | appliance: newest watts, on/off, running kWh total |
| `answer` | decision you made, so a rebuild never loses it |
| `signature` | device you taught: watts at each setting, half of the supply |
| `setting` | setting of the app, such as the price, and the results of the last check and contest |

`usage` rows with the id `_home` are the whole home. Raw recordings of lessons
are kept in `data/lessons/`.

The same data as JSON: `/api/appliances`, `/api/appliances/<id>/runs`,
`/api/usage?days=30`, `/api/power?start=…&end=…`, `/api/status`, `/api/model`. Full list at
http://localhost:8765/docs.

## Privacy

Second-by-second power shows when people are home, asleep or cooking. Everything here stays on
your computer: recordings in `data/`, models in `models/`, your appliances in `house.toml`. Git ignores
all of them. The only connections are to your meter's service and, if you set it up, your own MQTT broker.

Notebook outputs show your home too. Before committing changes to notebooks, turn on the filter
that strips outputs from commits (your copies keep theirs):

```powershell
python tools/strip_notebook.py --install
```

A second check stops a commit that holds calendar dates, addresses or your meter's device ids:

```powershell
python tools/check_private.py --install
```

## Contributing

The most useful things are [adapters for other meters](docs/adapters.md) and reports from other homes: so far
this has been tried in exactly one. Run the tests with `uv run pytest` and `uv run test_sense_logger.py`.
Please leave recordings, tokens and screenshots of your own home out of issues.

## Credits and license

Built on [sense_energy](https://github.com/scottbonline/sense) by Scott Belisle and on published NILM research, above all
Seq2Point (Zhang et al., 2018) and Hart (1992). [CREDITS.md](CREDITS.md) lists everything.

[MIT licensed](LICENSE). Not affiliated with or endorsed by Sense, Emporia or Home Assistant.
