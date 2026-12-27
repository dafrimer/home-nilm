# Seq2Point, our model, and every experiment

How we turned one number per second (the whole home's power) into separate
appliances: the standard Seq2Point network, the model we built instead, how both
learn, everything we tried, and what did not work.

All of this is about **one real home** with a Sense monitor. Numbers, dates and appliance names are that home's;
its recordings and trained models are not published. Papers are listed in [CREDITS.md](../CREDITS.md).

To learn by doing, open the [notebooks](../notebooks/README.md). They cover the same
ground step by step. Raw logs of every run are in [experiments/](experiments/).

**Contents**
1. [Summary](#1-summary)
2. [The problem and the data](#2-the-problem-and-the-data)
3. [Labels](#3-labels-deciding-what-the-truth-is)
4. [Seq2Point](#4-seq2point-the-whole-model)
5. [Our model](#5-our-model)
6. [Learning criteria](#6-learning-criteria)
7. [Experiments](#7-experiments)
8. [Final results](#8-final-results)
9. [Beyond the network: unknown loads, live tracking, teaching](#9-beyond-the-network)
10. [Mistakes we made and found](#10-mistakes-we-made-and-found)
11. [Reproduce it](#11-reproduce-it)
12. [What to try next](#12-what-to-try-next)

## 1. Summary

- We built Seq2Point as a baseline and a larger **sequence-to-sequence** network
  (a 1-D U-Net with a small transformer) as the main model.
- **The biggest gain came from physics, not from the network.** A 4,540 W heater cannot
  switch on without a 4,540 W jump in home power. Checking the network against such jumps
  raised the average F1 of our team of networks from 0.62 to 0.84. With the same check, plain Seq2Point
  reaches 0.76 (0.59 without).
- **Our network earns its place on loads without clean jumps**: fridges and freezer, and
  the heat pump and car charger (table in [section 8](#8-final-results)).
- **Repairing the labels mattered as much as the model.** Sense reports 240 V appliances at
  half their power, invents runs, and cuts long ones short.
- Of the training choices, more days of data helped most, then dropout. A wider network, a longer
  window and varying the strength of loads did not help.
- Scores for heaters are partly circular (same jump decoder in labels and model). Two
  independent checks exist: the thermostat (we match Sense, 0.95) and the dryer's meter (we read
  about 20 to 30 % low).

## 2. The problem and the data

*Non-intrusive load monitoring* (NILM) works back from total power to appliances.

| | |
|---|---|
| Source | Sense monitor, history downloaded from Sense's cloud (`sense_history.py`) |
| Span | 88 days, September 29 to December 25, 2026 |
| Resolution | 1 value per second, 7.6 million in all; 0.08 % missing |
| Home | average 1,914 W, peak 24,420 W, 45.9 kWh a day |
| Labels | Sense's own per-device estimates, repaired (section 3) |
| Independent truth | the dryer's energy meters and the thermostat, from Home Assistant. Never used in training |

What the model learns:

| Load | Typical W | On, share of time | kWh a day |
|---|---|---|---|
| Heat pump | varies, about 2,570 | 15.4 % | 7.47 |
| EV charger | 9,850 | 1.7 % | 4.08 |
| Water heater | 4,540 | 5.3 % | 5.82 |
| Dryer, high heat | 5,350 | 0.7 % | 0.93 |
| Dryer, low heat | 1,500 | 2.8 % | 1.04 |
| Oven pulses (Sense calls it "Kettle") | 2,970 | 0.6 % | 0.42 |
| Oven at full power | 4,380 | 0.8 % | 0.87 |
| Fridge 2 | 160 | 37 % | 1.44 |
| Freezer | 65 | 35 % | 0.54 |
| Fridge 3 | 89 | 29 % | 0.61 |
| Microwave | 1,190 | 0.2 % | 0.07 |
| 1 kW load (Sense calls it "Light 3") | 1,000 | 0.4 % | 0.11 |

That the "Kettle" is the oven is our conclusion from its size and rhythm. Nobody has confirmed it.

**Splits are by date**, never at random: neighbouring seconds are nearly the same, so a random
split would test memory. Training days come first, then validation days (to pick the best
moment of training), then test days.

| Used for | Train until | Validate | Test |
|---|---|---|---|
| Round 1 (`v…`, `w…`, first Seq2Point) | Nov 24 | Nov 25 to Dec 3 (9 days) | Dec 4 to 25 (22 days) |
| Rounds 2 and 3 (`r…`, `t…`, `a` to `c3`, second Seq2Point) | Dec 13 (76 days) | Dec 14 to 17 (4 days) | Dec 18 to 25 (8 days) |

There was no EV charging on the validation days, so the EV shows F1 = 0 in every training log
and is left out of the selection score.

## 3. Labels: deciding what the truth is

What is wrong with Sense's own readings, measured over 88 days:

| Fault | Evidence |
|---|---|
| Reports half the power of 240 V loads | real drop ÷ Sense's drop: water heater 1.99, dryer 2.00, oven 2.04 |
| Never reports a water heater run longer than 2,209 s | 22 runs end at that length; in all of them home power shows the heater still on |
| Invents runs | 42 % of its water heater runs (median 45 s) have no matching jump in home power |
| Misses runs | 11 % of real water heater runs, 9 % of the dryer's, 15 % of the microwave's |

(The last two rows are measured against our own repaired labels.)

**The repair** (`nilm/labels.py`, `nilm/decode.py`). For the seven fixed-power loads, the jumps
in home power decide, and Sense is only a hint. The *jump decoder* is a hidden Markov model whose state
says which of the seven are on, 2⁷ = 128 combinations. It walks through the jumps of 600 W or more and scores:

| Event | Cost |
|---|---|
| Switching at a jump of the right size | ½z², z = error ÷ (40 W + 3 %), at most 9 |
| Any switch | 0.7 |
| Two loads switching in the same moment | 2 more, except two settings of one machine |
| Leaving a jump of exactly a load's size unexplained | 1.5 to 5, more for sizes nothing else has |
| Claiming more power than the home uses | 12 |
| Two settings of one machine at once | forbidden |
| Disagreeing with Sense | grows with time, one "vote" per 150 s, capped at 4 |

Forward-backward then gives the *probability* that each load is on. Between 10 % and 90 % the label
counts as doubtful and training ignores it. A run of over 20 minutes with no visible switch at either end is dropped.
The watts of a run are its own measured jumps, or the typical value.

For the other loads (heat pump, EV, fridges, freezer) there is nothing to check against, so
Sense's readings are used, multiplied by the measured ratio where it differs from 1.

**Is the repair any good?** Against the dryer's own meter, November 1 to December 25: Sense
finds 31.5 of 110.7 kWh; our labels find 88.2.

## 4. Seq2Point: the whole model

Zhang, Zhong, Wang, Goddard and Sutton, *Sequence-to-point learning with neural networks for
non-intrusive load monitoring*, AAAI 2018. The idea: from a window of home power, predict the
appliance's power **at the window's midpoint**, then slide along by one sample.

Ours is in [`nilm/seq2point.py`](../nilm/seq2point.py). Differences from the paper: one network predicts
all twelve loads at once (the paper trains one per appliance), a little dropout is added, and half of each batch is
drawn from moments when a randomly chosen load is on.

```python
nn.Sequential(
    nn.Conv1d(1, 30, 10), nn.ReLU(),
    nn.Conv1d(30, 30, 8), nn.ReLU(),
    nn.Conv1d(30, 40, 6), nn.ReLU(),
    nn.Conv1d(40, 50, 5), nn.ReLU(),
    nn.Conv1d(50, 50, 5), nn.ReLU(),
    nn.Flatten(),
    nn.Linear(50 * 570, 1024), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(1024, 12))
```

| Layer | Output (channels × samples) | Parameters |
|---|---|---|
| input | 1 × 599 | |
| convolution, 30 filters of 10 | 30 × 590 | 330 |
| convolution, 30 filters of 8 | 30 × 583 | 7,230 |
| convolution, 40 filters of 6 | 40 × 578 | 7,240 |
| convolution, 50 filters of 5 | 50 × 574 | 10,050 |
| convolution, 50 filters of 5 | 50 × 570 | 12,550 |
| fully connected | 1,024 | 29,185,024 |
| fully connected | 12 | 12,300 |
| **total** | | **29,234,724** |

| Setting | Value |
|---|---|
| Input | home power averaged over 8 s; 599 samples = 80 minutes |
| Input scaling | minus the training mean, divided by the training standard deviation |
| Target | power at the midpoint ÷ the load's typical power |
| Loss | mean squared error over the 12 loads |
| Optimiser | Adam, one-cycle learning rate, peak 0.001, 10 % warm-up |
| Batch | 512 random moments + about 512 from moments when a random load is on |
| Steps | 30,000 |
| Prediction | negative watts set to 0; each answer held for 8 s |

**Its limits**, which shaped our model:
1. 8-second samples blur quick switching, such as the oven's pulses.
2. It sees only 40 minutes either side.
3. One answer per window, so most of the work is repeated for the next window.
4. It outputs watts only. When unsure between 0 and 4,500 W, squared error rewards an answer in between.

## 5. Our model

A sequence-to-sequence network: 8,192 seconds in, 8,192 answers out for each load.
In [`nilm/model.py`](../nilm/model.py).

```
home power ─ 3 features ─ U-Net + transformer ─ watts, probability "on"   (× 3 networks, averaged)
                                                      │
                                  jump decoder settles the fixed-power loads
                                                      │
                          subtract them, look again: heat pump and EV
                                                      │
                          cap the sum at what the home really uses
```

**Features**, each second: power ÷ 3,000; change since the last second ÷ 1,000 (clamped at ±6,000 W);
height above the quietest minute of the surrounding half hour ÷ 3,000.

**Network** (5,287,656 parameters, a fifth of Seq2Point's):

| Stage | Output (channels × seconds) |
|---|---|
| stem block | 48 × 8,192 |
| down 1 to 5: strided convolution (÷4) + block | 48 × 2,048, 96 × 512, 144 × 128, 192 × 32, 192 × 8 |
| transformer: 2 layers, 4 heads | 192 × 8 |
| up 5 to 1: transposed convolution (×4) + skip connection + block | back to 48 × 8,192 |
| head | 2 × 12 × 8,192: watts (softplus) and on/off |

A block is two convolutions of width 9, each with group normalisation and GELU, plus a shortcut.

**Prediction.** Windows overlap by half and only the middle half of each is kept, so every second has
context on both sides. Watts count only where "on" is at least 50 %.

**Jump decoder.** The same decoder as for the labels, but now the network gives the hints and Sense is not
involved. The network's "no" is limited (log-odds −1.5), and limited more for the microwave and the 1 kW load (−0.2),
because it has seen too few of them to have a strong opinion.

**Second look.** The heaters are subtracted, and the networks trained for it look again at what remains.
A heat pump is easy to lose under an oven and a water heater. Only heat pump and EV use this; small loads came out worse.

**Team.** Three networks trained with different settings; probabilities are averaged before the decoder.

## 6. Learning criteria

**Loss**, for each load and second:

> loss = 2 × SmoothL1(predicted ÷ typical, true ÷ typical; β = 0.1) + binary cross-entropy(on)

averaged over seconds whose label is trusted and whose data is present. SmoothL1 is less swayed by wrong labels
than squared error. The separate on/off output lets the network say "not sure" without inventing half-power answers.

**What counts as on**: above half the typical power for heaters; above 15 % of it (at least 15 W) for the rest.

**Training examples**

| Technique | Setting |
|---|---|
| Balanced windows | half of them placed on a run of a randomly chosen load |
| Mixing | in 60 % of windows, 1 to 3 loads from other days are added on top |
| Cleaned windows (`--clean`) | heaters subtracted in 0 or 50 % of windows, practice for the second look |
| Gain and background | ±3 %, plus 0 to 300 W |
| Dropout (`--drop`) | 0 or 0.2, whole channels |
| Stretch (`--stretch`) | windows played up to 20 % faster or slower |

**Optimisation**: AdamW, peak learning rate 0.001, weight decay 0.01, one-cycle schedule with 10 % warm-up,
gradient norm clipped at 1, 16-bit arithmetic, batch of 24 windows, 9,000 steps (16 to 24 minutes on an
RTX 3090 Ti, two or three at a time). A moving average of the weights (0.002 per step) is what we evaluate and keep.

**Choosing the best moment**: every 1,000 steps, on the validation days,

> score = average over loads of F1 + max(energy score, 0)

and the best-scoring copy is kept. Models for daily use are trained on *all* days (`--everything`).
Nothing is left to validate them with, so their last copy is kept, and the app shows the scores of their held-back twins.

**Metrics**, each over every trusted second of the test days:

| Metric | Meaning |
|---|---|
| Precision | of the seconds called "on", the share that was |
| Recall | of the seconds truly on, the share found |
| **F1** | 2 × hits ÷ (called on + truly on). 1 is perfect; always "off" gives 0 |
| MAE | average error in watts |
| Energy | 1 − Σ\\|error\\| ÷ (2 × Σ true): share of energy in the right second; below 0 is worse than predicting nothing |

We do not use accuracy. The microwave is off 99.8 % of the time, so "always off" would score 99.8 %.

## 7. Experiments

F1 on test days. Compare **only within a table**: test days and labels differ between tables.

### Round 1: size, context, amount of data (test December 4 to 25)

| Run | Days | Steps | What was new |
|---|---|---|---|
| `s2p` | 57 | 30,000 | Seq2Point, without help from jumps |
| `v0` | 17 | 5,000 | our U-Net with the jump decoder |
| `w48` | 33 | 8,000 | more days |
| `w80` | 33 | 8,000 | wider: 80 channels instead of 48 |
| `v1` | 57 | 10,000 | more days; oven at full power as its own load |
| `v1long` | 57 | 10,000 | window of 16,384 s instead of 8,192 |
| `v2` | 57 | 10,000 | weaker "no" for microwave and 1 kW load; gaps filled; varying load strength |

| Load | `s2p` | `v0` | `w48` | `w80` | `v1` | `v1long` | `v2` |
|---|---|---|---|---|---|---|---|
| Heat pump | 0.93 | 0.95 | 0.95 | 0.95 | 0.94 | 0.93 | 0.94 |
| EV charger | 0.85 | 0.99 | 0.98 | 0.95 | 0.99 | 0.97 | 0.96 |
| Water heater | 0.89 | 0.94 | 0.96 | 0.95 | 0.96 | 0.95 | 0.97 |
| Dryer, high heat | 0.76 | 0.87 | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 |
| Dryer, low heat | 0.72 | 0.72 | 0.86 | 0.79 | 0.82 | 0.75 | 0.84 |
| Oven pulses | 0.46 | 0.99 | 0.95 | 0.93 | 0.98 | 0.99 | 0.98 |
| Oven, full power | 0.70 |  |  |  | 0.92 | 0.96 | 0.96 |
| Fridge 2 | 0.60 | 0.68 | 0.74 | 0.75 | 0.78 | 0.80 | 0.78 |
| Freezer | 0.49 | 0.48 | 0.58 | 0.57 | 0.62 | 0.63 | 0.62 |
| Fridge 3 | 0.45 | 0.61 | 0.72 | 0.71 | 0.74 | 0.73 | 0.72 |
| Microwave | 0.06 | 0.08 | 0.36 | 0.50 | 0.64 | 0.33 | 0.81 |
| 1 kW load | 0.20 | 0.17 | 0.19 | 0.28 | 0.32 | 0.38 | 0.88 |
| **average** | **0.59** | **0.68** | **0.75** | **0.76** | **0.81** | **0.78** | **0.87** |

(The 57-day runs were trained on newly downloaded history, and some labels were refined on the way, so
even here small differences mean little.)

- **More data and steps**: the main driver, mostly for fridges and freezer.
- **Wider network**: slower, no consistent gain. **Longer window**: no consistent gain.
- **Weaker veto** (`v2`): microwave 0.64 → 0.81 and 1 kW load 0.32 → 0.88. The network had been overruling clear jumps.

### Round 2: varying strength, second look (test December 18 to 25, older labels)

| Run | Settings |
|---|---|
| `r0`, `r1` | 6,000 steps; `r1` varies each load's strength (heat pump ±30 %) |
| `t0`, `t1` | 7,000 steps, mixing 0.6; `t1` trained and used with a second look for all loads |

| Load | `r0` | `r1` | `t0` | `t1` |
|---|---|---|---|---|
| Heat pump | 0.94 | 0.93 | 0.95 | 0.96 |
| EV charger | 0.97 | 0.97 | 0.98 | 0.97 |
| Water heater | 0.92 | 0.94 | 0.93 | 0.92 |
| Dryer, high heat | 0.98 | 0.98 | 0.98 | 0.97 |
| Dryer, low heat | 0.79 | 0.83 | 0.76 | 0.66 |
| Oven pulses | 1.00 | 1.00 | 1.00 | 1.00 |
| Oven, full power | 0.90 | 1.00 | 1.00 | 0.62 |
| Fridge 2 | 0.78 | 0.76 | 0.76 | 0.73 |
| Freezer | 0.56 | 0.58 | 0.58 | 0.54 |
| Fridge 3 | 0.72 | 0.72 | 0.67 | 0.65 |
| Microwave | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 kW load | 0.73 | 0.73 | 0.73 | 0.73 |
| **average** | **0.86** | **0.87** | **0.86** | **0.81** |

- **Varying strength**: no gain. Removed.
- **Second look**: heat pump 0.95 → 0.96, but small loads got worse. Kept for heat pump and EV only.

After this round the labels were improved: Sense's vote now counts per 150 s instead of 60 s, and more for small loads.

### Round 3: regularisation (same test days, final labels)

9,000 steps each.

| Run | Settings |
|---|---|
| `a` | `--clean 0` |
| `b` | `--clean 0.5 --seed 1` (can do the second look) |
| `c1` | `--clean 0 --drop 0.2` |
| `c2` | `--clean 0 --stretch 0.2` |
| `c3` | `--clean 0 --drop 0.2 --stretch 0.2` |

| Load | `a` | `b` | `c1` | `c2` | `c3` | team |
|---|---|---|---|---|---|---|
| Heat pump | 0.95 | 0.96 | 0.93 | 0.95 | 0.95 | 0.96 |
| EV charger | 0.96 | 1.00 | 0.96 | 0.97 | 0.96 | 1.00 |
| Water heater | 0.99 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| Dryer, high heat | 0.97 | 0.97 | 0.98 | 0.98 | 0.97 | 0.98 |
| Dryer, low heat | 0.90 | 0.73 | 0.82 | 0.80 | 0.90 | 0.73 |
| Oven pulses | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Oven, full power | 0.91 | 0.91 | 0.72 | 0.91 | 0.91 | 0.91 |
| Fridge 2 | 0.78 | 0.75 | 0.80 | 0.77 | 0.80 | 0.82 |
| Freezer | 0.58 | 0.56 | 0.62 | 0.60 | 0.62 | 0.62 |
| Fridge 3 | 0.73 | 0.66 | 0.76 | 0.73 | 0.77 | 0.77 |
| Microwave | 0.44 | 0.52 | 0.44 | 0.52 | 0.72 | 0.52 |
| 1 kW load | 0.73 | 0.73 | 0.73 | 0.73 | 0.73 | 0.73 |
| **average** | **0.83** | **0.82** | **0.81** | **0.83** | **0.86** | **0.84** |

- **Dropout**: +0.02 to +0.04 on fridges and freezer (`a` → `c1`), and `c3` agrees.
- **Stretch**: nothing clear by itself.
- **Team `b` + `c1` + `c3`**: `b` brings the heat pump and EV, `c1` and `c3` the small loads. A fourth member added nothing.

### Which differences are real?

- **Other days.** Resampling the eight test days, `b` beats `c1` on the heat pump by 0.03 (95 % range 0.016 to 0.047), and
  `c1` beats `b` on fridges and freezer by 0.06 to 0.11. Those hold up.
- **Where the recording starts.** Same model, same days, only more or less history in front
  ([alignment.txt](experiments/alignment.txt)): most loads move by 0.01 or 0.02, the microwave between 0.40 and 0.52, and **dryer on low heat
  between 0.72 and 0.90**. All "dryer low" differences in round 3 are therefore noise.
- **One seed each.** We never repeated a recipe with several seeds, so a difference of 0.02 on a single load proves little.

### What each part adds

The final team on December 18 to 25 ([ablation.txt](experiments/ablation.txt)):

| Load | Jumps alone | Networks alone (team) | + jump decoder | + second look |
|---|---|---|---|---|
| Heat pump | 0.00 | 0.95 | 0.95 | 0.96 |
| EV charger | 0.00 | 0.99 | 0.99 | 1.00 |
| Water heater | 0.68 | 0.94 | 1.00 | 1.00 |
| Dryer, high heat | 0.92 | 0.93 | 0.98 | 0.98 |
| Dryer, low heat | 0.01 | 0.73 | 0.73 | 0.73 |
| Oven pulses | 1.00 | 0.61 | 1.00 | 1.00 |
| Oven, full power | 0.68 | 0.07 | 0.91 | 0.91 |
| Fridge 2 | 0.00 | 0.82 | 0.82 | 0.82 |
| Freezer | 0.00 | 0.62 | 0.62 | 0.62 |
| Fridge 3 | 0.00 | 0.77 | 0.77 | 0.77 |
| Microwave | 0.63 | 0.00 | 0.52 | 0.52 |
| 1 kW load | 0.38 | 0.00 | 0.73 | 0.73 |
| **average** | 0.36 | 0.62 | 0.84 | 0.84 |

"Jumps alone" uses no network. It handles the 3 kW oven perfectly and the heat pump not at all. The networks alone
miss rare loads. Together they cover each other. The second look adds about 0.01 on the heat pump and EV.

### Tried and dropped

| Idea | Result |
|---|---|
| Sense's labels as they are | half power, wrong run times; caps any model |
| Repairing labels one appliance at a time | confused by overlaps (2,970 + 1,500 W looks like a water heater); replaced by the joint decoder |
| Wider network, longer window | no consistent gain for the extra cost |
| Varying load strength | no gain |
| Second look for all loads | hurt small ones |
| Jump decoder for small loads (fridges) | their jumps drown in the rest; no gain |
| Softer veto for "dryer low" | no gain on validation days |
| Fourth team member | no gain |

## 8. Final results

All trained on data up to December 13 and tested on December 18 to 25, days that no model here had seen.

| Load | Seq2Point | Seq2Point + jumps | Our best single (`c3`) | **Our team** |
|---|---|---|---|---|
| Heat pump | 0.93 | 0.93 | 0.95 | 0.96 |
| EV charger | 0.87 | 0.87 | 0.96 | 1.00 |
| Water heater | 0.89 | 0.95 | 1.00 | 1.00 |
| Dryer, high heat | 0.78 | 0.96 | 0.97 | 0.98 |
| Dryer, low heat | 0.75 | 0.82 | 0.90 | 0.73 |
| Oven pulses | 0.41 | 1.00 | 1.00 | 1.00 |
| Oven, full power | 0.54 | 0.64 | 0.91 | 0.91 |
| Fridge 2 | 0.57 | 0.57 | 0.80 | 0.82 |
| Freezer | 0.51 | 0.51 | 0.62 | 0.62 |
| Fridge 3 | 0.43 | 0.43 | 0.77 | 0.77 |
| Microwave | 0.00 | 0.72 | 0.72 | 0.52 |
| 1 kW load | 0.34 | 0.73 | 0.73 | 0.73 |
| **average** | **0.59** | **0.76** | **0.86** | **0.84** |

How to read this:

- **Heaters** (water heater, dryer, oven): given the jump check, both networks do well. Their labels
  come from the same decoder, so these scores flatter both.
- **Heat pump, EV, fridges, freezer**: no jump check applies here, so this is the honest contest between the networks.
- **EV**: a car charges about once in ten days, so its score rests on very few charges.
- Some choices (team, veto, second look) were made after seeing these days, so expect a little less on new ones.

**Independent checks** (`uv run python -m nilm.check`):

| Check | Sense | Our held-back team |
|---|---|---|
| Heat pump against the thermostat, 7.8 days, F1 | 0.949 | 0.953 |
| Dryer load on December 25, meter 6.6 kWh | | 4.6 kWh |
| Dryer load on December 22, meter 4.4 kWh, everything else running too | | 0.9 to 3.6 kWh, depending on where the recording starts |

Our heat pump timing is as good as Sense's, not better. The model learned from Sense's labels, so that was to be expected.

**Installed in the app**: `p3` + `p4` + `p5`, the same recipes trained on all 88 days. Their logged scores
(`p*.log`) are on days they were trained on and say nothing about new days.

**Live use** is less certain than history, because the model cannot yet see what comes next. Judged 20 seconds behind,
the heat pump's F1 is 0.90. The app therefore counts energy ten minutes late.

## 9. Beyond the network

**Unknown loads** (`nilm/detect.py`). Subtract the known loads, find jumps, pair each "on" with an "off" of the same size,
cluster the runs by power, length and starting surge (HDBSCAN), and suggest names from size and rhythm. Most pairs are chance: over 30 days we
found 365 matched runs a day, and 334 a day even when we asked for *impossible* pairs whose sizes differ by 25 %. Groups that such decoys
could explain are dropped.

**Live tracking** (`nilm/track.py`). The live feed has both halves of the 240 V supply. In their difference every 240 V load vanishes,
leaving only 120 V devices.

**Teaching** (`nilm/teach.py`). You switch a device on and off; a beam search over all the jumps looks for the cheapest story of which
ones were yours. Tested with simulated devices in real recordings, 30 lessons each. Share learned exactly:

| Device | Used twice | Used twice, tapping |
|---|---|---|
| Kettle, 1,450 W | 97 % | 100 % |
| Heater, 750 / 1,500 W | 93 % | 93 % |
| Hair dryer, 3 settings | 60 % | 90 % |
| TV, 130 W | 67 % | 73 % |
| Lamp, 60 W | 50 % | 70 % |
| Fan, 40 / 60 / 90 W | 13 % | 10 % |

**Keeping the model up to date** (`nilm/upkeep.py`). Every four weeks a new team is trained and judged against the one in
use, on 14 days neither has seen. The score is half the average F1 of the appliances that ran and half the share of energy
put in the right second. Because 14 days are few, they are redrawn at random 4,000 times. The new team has to win 95% of
the redraws and may not be clearly worse at any appliance.

We tested the judge before trusting it:

| Contest | Result |
| --- | --- |
| A model against itself | never wins |
| `c1` against `c3`, two single networks | neither replaces the other (0.861 and 0.885, 80% of redraws) |
| `b` or `c1` against the team of three | the team wins 100% of redraws |
| Simulated models of equal quality, 250 contests | a 90% rule let 9% through, the 95% rule 4% |
| Simulated models, one missing 15% of runs and the other 25% | the better one is recognised in 84% of contests |

Then a rehearsal with one network per side. The old one learned until November 14 and the new one until December 12.
Both were judged on the two weeks after that ([log](experiments/upkeep.txt)):

| Appliance | Old F1 | New F1 |
| --- | --- | --- |
| Heat pump | 0.92 | 0.94 |
| EV charger (ran on one day) | 0.92 | 0.97 |
| Dryer | 0.96 | 0.99 |
| Fridge 2 | 0.75 | 0.80 |
| Fridge 3 | 0.67 | 0.81 |
| Freezer | 0.58 | 0.65 |
| Microwave | 0.83 | 0.97 |
| Water heater, oven, 1 kW load | 0.99, 0.99, 0.83 | the same |
| **Score** | **0.864** | **0.907** |

The new one won every redraw. That does not say how fast a model goes stale: the new one had 28 more days on top of 46, so
part of the gain is simply more data, and there was one training run per side. Expect less from later retrainings.

## 10. Mistakes we made and found

- **We compared unfairly.** Our model was first compared with a Seq2Point that lacked the jump check. With it, the gap on heaters nearly
  closes. Section 8 shows both.
- **We misread Sense's time-out.** Earlier notes said Sense leaves the water heater *on* for 2,209 s when it loses track. Plotting
  it showed the opposite: it stops there while the heater runs on. The labels were right all along; the explanation was wrong.
- **We read meaning into noise.** "Dryer low" scores moved more from the starting second of the recording than from any idea we tried.
- **No version control.** The code and labels behind `early` to `t1` changed as we went and were not saved, so those runs cannot be
  repeated exactly. Their logs remain.

## 11. Reproduce it

Needs an NVIDIA card with about 4 GB free for training. Get data first if `data/hist` is empty:

```powershell
uv run sense_history.py --days 85
```

Notebooks, the easiest way in:

```powershell
uv run --group notebooks jupyter lab notebooks
```

Seq2Point (about 16 minutes on an RTX 3090 Ti), scored without and with jumps:

```powershell
uv run python -m nilm.seq2point --validate-from 2026-12-14 --test-from 2026-12-18
```

Our three networks (change `--name` to keep the present ones):

```powershell
uv run python -m nilm.train --name my-b --steps 9000 --clean 0.5 --seed 1 --validate-from 2026-12-14 --test-from 2026-12-18
```

```powershell
uv run python -m nilm.train --name my-c1 --steps 9000 --clean 0 --drop 0.2 --validate-from 2026-12-14 --test-from 2026-12-18
```

```powershell
uv run python -m nilm.train --name my-c3 --steps 9000 --clean 0 --drop 0.2 --stretch 0.2 --validate-from 2026-12-14 --test-from 2026-12-18
```

The two studies, under a minute each:

```powershell
uv run python docs/experiments/ablation.py
```

```powershell
uv run python docs/experiments/alignment.py
```

Results will differ a little, since GPU arithmetic is not exactly repeatable. To put new models into the app, see
*Train a model for your home* in the [README](../README.md).

## 12. What to try next

1. **Several seeds per recipe**, and average over several window offsets when predicting. That would steady "dryer low".
2. **Better labels for the heat pump.** Combining Sense with the thermostat could beat Sense, which is the present ceiling.
3. **Both supply halves as input.** The live recorder stores them, the history does not. After some weeks of recording, 120 V and
   240 V loads would be far easier to tell apart.
4. **Your confirmations as labels.** Runs you mark right or wrong now correct the labels; devices you teach do not feed the network yet.
