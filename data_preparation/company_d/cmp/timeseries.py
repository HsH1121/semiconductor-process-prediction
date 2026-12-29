"""Aggregate completed sensor traces. No target information is used."""
from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_traces(rows: pd.DataFrame, *, keys: list[str], timestamp: str,
                     channel: str, channels: list[int], signals: list[str],
                     share_prefix: str) -> tuple[pd.DataFrame, dict]:
    """One row per key. A timestamp has equal weight within a channel.

    Equal observations across files are counted once. For conflicting readings
    at one channel/time, use the per-signal median of distinct readings.
    """
    index = keys + [channel, timestamp]
    if not keys or not signals or len(set(index + signals)) != len(index + signals):
        raise ValueError("시계열 열의 역할을 확인하세요.")
    if rows.empty or not set(index + signals).issubset(rows.columns):
        raise ValueError("센서 기록 또는 필수 열이 없습니다.")
    data = rows[index + signals].copy()
    if data[keys].isna().any().any():
        raise ValueError("시계열 식별자가 비어 있습니다.")
    for col in [timestamp, channel, *signals]:
        data[col] = pd.to_numeric(data[col], errors="raise")
        if not np.isfinite(data[col]).all():
            raise ValueError(f"{col}에 결측 또는 무한값이 있습니다.")
    if not data[channel].isin(channels).all():
        raise ValueError(f"미등록 {channel} 값이 있습니다.")
    unique = data.drop_duplicates()
    samples = unique.groupby(index, sort=False, observed=True)[signals].median().reset_index()
    grouped = samples.groupby(keys, observed=True, sort=True)
    features = grouped[signals].agg(["mean", "std", "max"])
    features.columns = [f"{name}_{stat}" for name, stat in features.columns]
    features["log_elapsed"] = np.log1p(grouped[timestamp].max() - grouped[timestamp].min())
    counts = samples.groupby(keys + [channel], observed=True).size().unstack(fill_value=0)
    for value in channels:
        features[f"{share_prefix}{value}"] = counts.get(value, 0) / grouped.size()
    audit = {
        "raw_rows": len(data), "duplicate_rows": len(data) - len(unique),
        "merged_time_ties": len(unique) - len(samples), "samples": len(samples),
        "examples": len(features),
    }
    return features.reset_index(), audit
