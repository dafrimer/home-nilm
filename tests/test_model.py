import numpy as np
import torch

from nilm.model import Model, Net, Target, Team, fold


def tiny(twice, seed):
    torch.manual_seed(seed)
    targets = [Target("water_heater", "Water heater", 4540, 2270), Target("fridge", "Fridge", 150, 30)]
    return Model(Net(2, 8), targets, 8, {"twice": twice})


def test_a_team_survives_saving(tmp_path):
    team = Team([tiny(True, 1), tiny(False, 2)], {"names": ["a", "b"]})
    team.save(tmp_path / "t.pt")
    again = Model.load(tmp_path / "t.pt", "cpu")
    assert isinstance(again, Team) and again.notes["twice"] and [m.notes["twice"] for m in again.members] == [True, False]
    mains = (500 + 100 * np.random.default_rng(0).random(20000)).astype(np.float32)
    assert again.estimate(mains).shape == (2, 20000)


def test_estimates_never_exceed_what_the_home_uses():
    mains = np.full(20000, 100, np.float32)
    mains[5000:6000] = np.nan
    out = tiny(True, 3).estimate(mains)
    assert out.sum(0).max() <= 100.01 and (out[:, 5000:6000] == 0).all()


def test_parts_are_added_to_their_appliance():
    targets = [Target(k, k, 1, 1) for k in ("dryer", "dryer_low", "ev")]
    assert fold(targets, np.array([[1.0], [2.0], [5.0]])).tolist() == [[3.0], [5.0]]


def test_long_histories_are_estimated_in_pieces_without_a_seam():
    rng = np.random.default_rng(0)
    mains = np.repeat(rng.choice([200, 700, 3200], 4 * 86400 // 600), 600).astype(np.float32) + rng.normal(0, 5, 4 * 86400).astype(np.float32)
    team = Team([tiny(True, 1), tiny(False, 2)], {"twice": True})
    whole, pieces = team.estimate(mains, days=9), team.estimate(mains, days=1)
    assert whole.any()
    assert np.mean(np.abs(whole - pieces) > 1) < 0.001
