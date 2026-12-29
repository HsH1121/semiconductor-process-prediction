"""D사 CMP 대표값 추출. 웨이퍼와 공정 단계가 같은 전체 시계열을 한 번에 처리한다."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .phm import KEYS, SIGNALS, read_raw

# Membrane and pressurized sheet are proportional to backing film on PHM training.
USAGE = [
    "USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER",
    "USAGE_OF_POLISHING_TABLE", "USAGE_OF_DRESSER_TABLE",
]
PRESSURE = [s for s in SIGNALS if s.endswith("_PRESSURE")]
FLOW = ["SLURRY_FLOW_LINE_A", "SLURRY_FLOW_LINE_B", "SLURRY_FLOW_LINE_C"]
ROTATION = ["WAFER_ROTATION", "STAGE_ROTATION", "HEAD_ROTATION"]
WATER = "DRESSING_WATER_STATUS"
C_SECONDS = "SLURRY_FLOW_LINE_C_ON_SECONDS"
C_MAX_GAP_SECONDS = 2.0
MIN_POINTS = 5
GAP_SECONDS = 2.0
TOLERANCE = 0.05


def pressure_block(t: np.ndarray, chamber: np.ndarray, p: np.ndarray):
    """Longest positive-chamber-pressure plateau. Rank by sample count, then earliest."""
    active = p[:, 0] > 0
    if not active.any():
        # Preserve other zones even if the main pressure signal is silent.
        if np.any(p):
            return np.median(p, axis=0), "fallback", len(p), None
        return p[0], "off", 0, None

    # Break at changes of chamber, large gaps, off samples or a step in any zone.
    scale = np.maximum(np.abs(p[1:]), np.abs(p[:-1]))
    step = np.any(np.abs(np.diff(p, axis=0)) > TOLERANCE * scale, axis=1)
    breaks = (np.diff(chamber) != 0) | (np.diff(t) > GAP_SECONDS) | step
    breaks |= ~active[1:] | ~active[:-1]
    bounds = np.r_[0, np.flatnonzero(breaks) + 1, len(t)]
    lengths = np.diff(bounds)
    # Reject slow ramps even if consecutive readings happen to be close.
    for pos in np.argsort(-lengths, kind="stable"):
        if lengths[pos] < MIN_POINTS:
            break
        start, end = bounds[pos:pos + 2]
        block = p[start:end]
        center = np.median(block, axis=0)
        if np.all(np.abs(block - center) <= TOLERANCE * np.abs(center)):
            return center, "stable", len(block), int(chamber[start])
    return np.median(p[active], axis=0), "fallback", int(active.sum()), None


def positive_level(x: np.ndarray, *, mode: bool) -> float:
    active = x[x > 0]
    if not active.size:
        return 0.0
    if mode:
        values, counts = np.unique(active, return_counts=True)
        return float(values[counts.argmax()])
    return float(np.median(active))


def supply_time(t: np.ndarray, chamber: np.ndarray, flow: np.ndarray) -> tuple[float, int]:
    """Hold the left reading until the next sample only within continuous records."""
    dt = np.diff(t)
    on = flow[:-1] > 0
    continuous = (dt > 0) & (dt <= C_MAX_GAP_SECONDS) & (chamber[:-1] == chamber[1:])
    return float(dt[on & continuous].sum()), int((on & ~continuous).sum())


def summarize(samples: pd.DataFrame) -> dict:
    # Samples are ordered by time, with chamber number as the tie breaker.
    ch = samples.CHAMBER.to_numpy(dtype=int)
    t = samples.TIMESTAMP.to_numpy(dtype=float)
    route = ch[np.r_[True, ch[1:] != ch[:-1]]]
    first = samples.iloc[0]
    row = {key: first[key] for key in KEYS + ["MACHINE_ID", *USAGE]}
    row["CHAMBER_ROUTE"] = ">".join(map(str, route))
    p = samples[PRESSURE].to_numpy(float)
    levels, source, count, chosen = pressure_block(t, ch, p)
    row.update(zip(PRESSURE, levels))
    # All six pressure medians must use the same main-pressure mask.
    active = p[:, 0] > 0
    active_levels = np.median(p[active], axis=0) if active.any() else np.zeros(p.shape[1])
    row.update({name + "_MAIN_ON": v for name, v in zip(PRESSURE, active_levels)})
    row["PRESSURE_MAIN_ON_SAMPLES"] = int(active.sum())
    for name in ROTATION:
        x = samples[name].to_numpy(float)
        row[name] = positive_level(x, mode=False)
        row[name + "_MODE"] = positive_level(x, mode=True)
    for name in FLOW:
        row[name] = positive_level(samples[name].to_numpy(float), mode=name == "SLURRY_FLOW_LINE_B")
    c = samples["SLURRY_FLOW_LINE_C"].to_numpy(float)
    row[C_SECONDS], row["C_SKIPPED_INTERVALS"] = supply_time(t, ch, c)
    row["SLURRY_FLOW_LINE_C_MEAN"] = float(c[c > 0].mean()) if (c > 0).any() else 0.0
    row["SLURRY_FLOW_LINE_C_MODE"] = positive_level(c, mode=True)
    row["DRESSING_WATER_ON_FRACTION"] = float(samples[WATER].mean())
    row.update(PRESSURE_SOURCE=source, PRESSURE_SAMPLES=count, PRESSURE_CHAMBER=chosen,
               TRACE_SAMPLES=len(samples))
    return row


def read_traces(files: list[Path]) -> tuple[pd.DataFrame, dict]:
    raw, audit = read_raw(files)
    if not raw[WATER].isin([0, 1]).all():
        raise ValueError("DRESSING_WATER_STATUS는 0 또는 1이어야 합니다.")
    if (raw[PRESSURE + FLOW + ROTATION] < 0).any().any():
        raise ValueError("음수 압력·유량·회전속도는 별도 해석이 필요합니다.")
    unique = raw.drop_duplicates()
    index = [*KEYS, "TIMESTAMP", "CHAMBER", "MACHINE_ID"]
    samples = unique.groupby(index, sort=True, observed=True)[SIGNALS].median().reset_index()
    result = pd.DataFrame.from_records(
        summarize(group) for _, group in samples.groupby(KEYS, sort=False, observed=True)
    )
    result["PRESSURE_CHAMBER"] = result.PRESSURE_CHAMBER.astype("Int64")
    first = samples.drop_duplicates(KEYS)
    backing = first["USAGE_OF_BACKING_FILM"]
    usage_checks = {}
    for name in ("USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET"):
        nonzero = backing.ne(0)
        ratio = float((first.loc[nonzero, name] / backing[nonzero]).median()) if nonzero.any() else None
        matches = np.isclose(first[name], backing * ratio, rtol=1e-8, atol=1e-8) if ratio is not None else None
        usage_checks[name] = {"backing_ratio": ratio, "matches": int(matches.sum()) if matches is not None else None}
    audit.update(
        raw_rows=len(raw), duplicate_rows=len(raw) - len(unique),
        merged_time_ties=len(unique) - len(samples), samples=len(samples),
        examples=len(result), pressure_sources=result.PRESSURE_SOURCE.value_counts().to_dict(),
        routes=result.CHAMBER_ROUTE.value_counts().to_dict(),
        usage_checks=usage_checks,
        rotation_median_mode_matches={
            name: int(result[name].eq(result[name + "_MODE"]).sum()) for name in ROTATION
        },
        c_max_gap_seconds=C_MAX_GAP_SECONDS, c_skipped_intervals=int(result.C_SKIPPED_INTERVALS.sum()),
        c_zero_time_runs=int(result[C_SECONDS].eq(0).sum()),
        off_counts={name: int(result[name].eq(0).sum()) for name in FLOW + ROTATION},
    )
    return result, audit
