"""Check the row boundaries used for tuning before fitting either model."""
import numpy as np
import pandas as pd
import pytest

from osaf.process_prediction.dataset import DatasetConfig
from osaf.process_prediction.folds import inner_splits


def config(strategy, *, group=None):
    split = {"strategy": strategy}
    if strategy != "random":
        split["column"] = {"group": "lot", "time": "timestamp", "predefined": "part"}[strategy]
    tuning = {"folds": 3}
    if group:
        tuning["group_column"] = group
    return DatasetConfig(train_csv="train.csv", numeric_inputs=["x"], categorical_inputs=["tool"],
                         targets=["y"], split=split, device="cpu", tuning=tuning)


@pytest.fixture
def training():
    return pd.DataFrame({
        "x": np.arange(18, dtype=float), "tool": "A", "y": np.arange(18),
        "lot": [f"W{i % 6}" for i in range(18)], "part": "train",
    }, index=np.arange(10, 100, 5))


@pytest.mark.parametrize("strategy,group", [
    ("random", None), ("predefined", None), ("group", None),
    ("random", "lot"), ("predefined", "lot"),
])
def test_fold_positions_and_groups(training, strategy, group):
    cfg = config(strategy, group=group)
    folds = inner_splits(cfg, training)
    assert len(folds) == 3
    valid_rows = []
    for (fit, valid), again in zip(folds, inner_splits(cfg, training)):
        np.testing.assert_array_equal(fit, again[0])
        np.testing.assert_array_equal(valid, again[1])
        assert sorted([*fit, *valid]) == list(range(len(training)))
        if group or strategy == "group":
            assert set(training.iloc[fit].lot).isdisjoint(training.iloc[valid].lot)
        valid_rows.extend(valid)
    assert sorted(valid_rows) == list(range(len(training)))


def test_time_folds_expand_by_utc_instant(training):
    times = [stamp for day in reversed(range(1, 10))
             for stamp in (f"2026-01-{day:02}T09:00:00+09:00", f"2026-01-{day:02}T00:00:00Z")]
    training["timestamp"] = times
    utc = pd.to_datetime(training.timestamp, utc=True, format="ISO8601")
    folds = inner_splits(config("time"), training)
    assert len(folds) == 3
    prior = None
    for fit, valid in folds:
        if prior is not None:
            assert set(fit) == prior
        assert utc.iloc[fit].max() < utc.iloc[valid].min()
        assert utc.iloc[valid].value_counts().eq(2).all()
        prior = set(fit) | set(valid)
    assert prior == set(range(len(training)))


@pytest.mark.parametrize("strategy,overrides,message", [
    ("predefined", {"part": ["train"] * 17 + ["test"]}, "train"),
    ("group", {"lot": ["A", "B"] * 9}, "서로 다른 그룹"),
    ("group", {"lot": [None] + list(range(17))}, "결측"),
    ("time", {"timestamp": "invalid"}, "형식 오류"),
    ("time", {"timestamp": "2026-01-01"}, "서로 다른 시각"),
    ("group", {"tool": ["A"] + [None] * 17}, "tool.*결측"),
    ("group", {"y": [1] + [0] * 17}, "y.*분산"),
])
def test_invalid_inner_training_window(training, strategy, overrides, message):
    with pytest.raises(ValueError, match=message):
        inner_splits(config(strategy), training.assign(**overrides))


def test_not_enough_rows(training):
    with pytest.raises(ValueError, match="학습 행"):
        inner_splits(config("random"), training.iloc[:2])


def test_early_stop_rows_keep_time_and_groups_intact(training):
    from osaf.process_prediction.folds import early_stop_rows

    held = early_stop_rows(config("group"), training)
    lots = training.lot.to_numpy()
    assert set(lots[held]).isdisjoint(np.delete(lots, held))
    held = early_stop_rows(config("random", group="lot"), training)
    assert set(lots[held]).isdisjoint(np.delete(lots, held))
    stamps = np.repeat(pd.date_range("2024-01-01", periods=9).astype(str), 2)[::-1]
    times = training.assign(timestamp=stamps).timestamp.to_numpy()
    held = early_stop_rows(config("time"), training.assign(timestamp=stamps))
    assert 0 < len(held) < 9 and min(times[held]) > max(np.delete(times, held))
    # Too few groups or instants fall back to rows instead of failing.
    assert len(early_stop_rows(config("group"), training.assign(lot="one"))) == 3
    assert len(early_stop_rows(config("time"), training.assign(timestamp="2024-01-01"))) == 3
