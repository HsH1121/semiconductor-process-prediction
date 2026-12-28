"""Row choices inside the training partition. All indices are positional."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .dataset import SEED, DatasetConfig


def early_stop_rows(cfg: DatasetConfig, rows: pd.DataFrame) -> np.ndarray:
    """Positions (about 15%) that decide when a fixed MLP stops. Time and groups stay intact."""
    strategy = cfg.split.strategy
    share = 0.15
    if strategy == "time":
        codes, instants = pd.factorize(
            pd.to_datetime(rows[cfg.split.column], format="ISO8601", utc=True), sort=True)
        if len(instants) > 1:
            cut = max(1, np.sort(codes)[int(len(codes) * (1 - share))])
            return np.flatnonzero(codes >= cut)
    group = cfg.split.column if strategy == "group" else None
    keys = rows[group].to_numpy() if group else None
    if group is None or pd.isna(keys).any() or len(pd.unique(keys)) < 2:
        keys = np.arange(len(rows))
    return next(GroupShuffleSplit(1, test_size=share, random_state=SEED).split(rows, groups=keys))[1]
