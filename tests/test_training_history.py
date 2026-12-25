"""Kiểm thử lịch sử huấn luyện."""

import csv

import pytest

from sign_to_speech.training.history import TrainingHistory


@pytest.fixture
def history():

    result = TrainingHistory()

    result.append(
        {
            "epoch": 1,
            "global_step": 100,
            "train_loss": 6.0,
            "val_loss": 5.5,
            "bleu_4": 1.0,
        }
    )

    result.append(
        {
            "epoch": 2,
            "global_step": 200,
            "train_loss": 5.0,
            "val_loss": 4.8,
            "bleu_4": 2.0,
        }
    )

    return result


def test_empty_history():

    history = TrainingHistory()

    assert len(history) == 0
    assert history.last_epoch == 0
    assert history.get_best() is None


def test_history_length(history):

    assert len(history) == 2
    assert history.last_epoch == 2


def test_best_loss(history):

    best = history.get_best("val_loss", "min")

    assert best["epoch"] == 2
    assert best["val_loss"] == 4.8


def test_best_bleu(history):

    best = history.get_best("bleu_4", "max")

    assert best["epoch"] == 2


def test_missing_metric(history):

    assert history.get_best("unknown") is None


def test_invalid_mode(history):

    with pytest.raises(ValueError):
        history.get_best("val_loss", "invalid")


def test_duplicate_epoch(history):

    with pytest.raises(ValueError):
        history.append(
            {
                "epoch": 2,
                "global_step": 300,
                "train_loss": 4.0,
            }
        )


def test_decreasing_global_step(history):

    with pytest.raises(ValueError):
        history.append(
            {
                "epoch": 3,
                "global_step": 50,
                "train_loss": 3.0,
            }
        )


def test_missing_required_fields(history):

    with pytest.raises(ValueError):
        history.append({"epoch": 3})


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_metric(history, value):

    with pytest.raises(ValueError):
        history.append(
            {
                "epoch": 3,
                "global_step": 300,
                "train_loss": value,
            }
        )


def test_history_copy(history):

    records = history.records

    records[0]["train_loss"] = 999

    assert history.records[0]["train_loss"] == 6.0


def test_json_roundtrip(history, tmp_path):

    path = tmp_path / "history.json"

    history.save_json(path)

    restored = TrainingHistory.from_json(path)

    assert restored.records == history.records


def test_csv_export(history, tmp_path):

    path = tmp_path / "history.csv"

    history.save_csv(path)

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert rows[0]["epoch"] == "1"


def test_empty_csv(tmp_path):

    with pytest.raises(ValueError):
        TrainingHistory().save_csv(tmp_path / "history.csv")


def test_missing_json(tmp_path):

    with pytest.raises(FileNotFoundError):
        TrainingHistory.from_json(tmp_path / "missing.json")


def test_restore_from_checkpoint(history):

    restored = TrainingHistory()

    restored.load_records(history.records)

    assert restored.records == history.records


def test_optional_validation_metrics(history):

    history.append(
        {
            "epoch": 3,
            "global_step": 300,
            "train_loss": 4.0,
        }
    )

    assert history.last_epoch == 3

    assert history.get_best("val_loss")["epoch"] == 2
