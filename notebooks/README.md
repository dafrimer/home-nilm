# Notebooks

Seven steps from raw power readings to a working model. Open them from the project folder with

```powershell
uv run --group notebooks jupyter lab notebooks
```

and go through a notebook with Shift+Enter. Each ends with small exercises.

| # | Notebook | You learn | Time |
|---|---|---|---|
| 1 | [The data](01_the_data.ipynb) | what the signal looks like, why jumps are fingerprints | 20 s |
| 2 | [Labels](02_labels.ipynb) | what Sense gets wrong; a jump decoder from scratch | 25 s |
| 3 | [Seq2Point](03_seq2point.ipynb) | build, train and judge the classic network | 2 min |
| 4 | [Our model](04_our_model.ipynb) | U-Net and transformer, batches, loss, second look | 2 min |
| 5 | [Experiments](05_experiments.ipynb) | what helped, what was luck, independent checks | 30 s |
| 6 | [Unknown loads](06_unknown_loads.ipynb) | finding appliances nobody has named | 75 s |
| 7 | [Live and teaching](07_live_and_teaching.ipynb) | supply halves, learning from one demonstration | 20 s |

Times are for an RTX 3090 Ti. Notebooks 3 and 4 start with `FULL = False`; set it to `True` to repeat the real
training (16 minutes, and 16 to 24).

- They never change the app, its database or its models. Anything you train goes to `models/learn/`.
- They need your own data: `data/hist` and `house.toml` (all), trained `models/` (4 and 5), `data/ha/truth.json`
  (2 and 5, optional cells), `data/timeline` (6) and a live recording (7). The main [README](../README.md) says how to get each.
- **They were written about one home**, a Sense monitor and twelve appliances. To follow along with yours, change
  the appliance names in the cells; the text describes what that home showed. The cells look at days counted back from
  your newest; to pick others, put them in `notebooks/days.toml` (see `when` in `helpers.py`), which git ignores.
- They are published without outputs, because outputs show how a home uses power. Yours do too: turn on the filter
  described under *Privacy* in the README before you commit any.

The full story in one document: [docs/model-and-experiments.md](../docs/model-and-experiments.md).
