import pytest

from nilm import store


@pytest.fixture
def db(tmp_path):
    db = store.connect(tmp_path / "t.db")
    for id in ("a", "b"):
        store.save_appliance(db, id, "Guess", "guess", "suggested", "group", watts=100, by_hour=[1])
    return db


def test_your_name_survives_new_detections(db):
    store.set_name(db, "a", " Kettle ")
    store.save_appliance(db, "a", "Toaster", "guess", "suggested", "group", watts=120)
    a = store.get(db, "a")
    assert (a["name"], a["named_by"], a["status"], a["watts"]) == ("Kettle", "you", "known", 120)


def test_unnamed_entries_follow_the_latest_guess(db):
    store.save_appliance(db, "a", "Toaster", "guess", "suggested", "group")
    assert store.get(db, "a")["name"] == "Toaster"


def test_ignore_survives_and_can_be_undone(db):
    store.set_ignored(db, "a", True)
    store.save_appliance(db, "a", "Toaster", "guess", "suggested", "group")
    assert store.get(db, "a")["status"] == "ignored"
    store.set_ignored(db, "a", False)
    assert store.get(db, "a")["status"] == "suggested"


def test_merge_and_split(db):
    store.merge(db, "a", "b")
    assert store.get(db, "a")["merged_into"] == "b"
    with pytest.raises(ValueError):
        store.merge(db, "b", "a")
    store.split(db, "a")
    assert store.get(db, "a")["status"] == "suggested"


def test_verdicts_follow_a_run_that_moved_slightly(db):
    store.save_runs(db, "a", [(1000, 1100, 50, 0.1), (5000, 5100, 50, 0.1)])
    store.set_verdict(db, "a", 1000, "wrong")
    store.save_runs(db, "a", [(1004, 1101, 50, 0.1), (5000, 5100, 50, 0.1)])
    assert [r["verdict"] for r in db.execute("SELECT verdict FROM run ORDER BY start")] == ["wrong", None]


def test_every_answer_is_logged(db):
    store.set_name(db, "a", "Kettle")
    store.set_name(db, "a", "Oven")
    assert [r["detail"] for r in db.execute("SELECT detail FROM answer")] == ["Kettle", "Oven"]


def test_rejects_empty_names_and_unknown_ids(db):
    with pytest.raises(ValueError):
        store.set_name(db, "a", "  ")
    with pytest.raises(KeyError):
        store.set_name(db, "zzz", "x")
