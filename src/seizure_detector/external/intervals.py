"""Shared interval-based window labeling for external EEG corpora."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import WindowConfig


def label_windows_by_intervals(
    starts: np.ndarray,
    duration: float,
    intervals: np.ndarray,
    cfg: WindowConfig,
    *,
    overlap_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (positive_mask, negative_mask) for window starts.

    Positive: fraction of the window overlapping any seizure interval >= overlap_frac.
    Negative: window entirely outside every interval by ``negative_guard_seconds``.
    Otherwise dropped (ambiguous peri-ictal band).
    """
    starts = np.asarray(starts, dtype=float)
    centers = starts + duration / 2.0
    ends = starts + duration
    n = len(starts)
    if intervals is None or len(intervals) == 0:
        return np.zeros(n, dtype=bool), np.ones(n, dtype=bool)

    intervals = np.asarray(intervals, dtype=float).reshape(-1, 2)
    overlap = np.zeros(n, dtype=float)
    dist = np.full(n, np.inf, dtype=float)
    for lo, hi in intervals:
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            continue
        ov = np.maximum(0.0, np.minimum(ends, hi) - np.maximum(starts, lo))
        overlap = np.maximum(overlap, ov / max(duration, 1e-8))
        # Distance from window center to interval (0 if inside).
        inside = (centers >= lo) & (centers <= hi)
        d = np.where(centers < lo, lo - centers, np.where(centers > hi, centers - hi, 0.0))
        d = np.where(inside, 0.0, d)
        dist = np.minimum(dist, d)

    positive = overlap >= overlap_frac
    negative = (~positive) & (dist >= cfg.negative_guard_seconds)
    return positive, negative


def patient_level_splits(
    patients: list[int],
    *,
    seed: int = 1337,
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[int, str]:
    """Assign each patient id to train/val/test without leakage."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(int(p) for p in patients)), dtype=int)
    rng.shuffle(uniq)
    n = len(uniq)
    n_train = max(1, int(round(n * fractions[0])))
    n_val = max(1, int(round(n * fractions[1]))) if n >= 3 else 0
    if n_train + n_val >= n:
        n_val = max(0, n - n_train - 1)
    n_test = n - n_train - n_val
    if n_test <= 0 and n > n_train:
        n_test = 1
        n_train = n - n_val - n_test
    assign: dict[int, str] = {}
    for i, pid in enumerate(uniq):
        if i < n_train:
            assign[int(pid)] = "train"
        elif i < n_train + n_val:
            assign[int(pid)] = "val"
        else:
            assign[int(pid)] = "test"
    return assign


def subsample_windows(
    positive_idx: np.ndarray,
    negative_idx: np.ndarray,
    cfg: WindowConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if len(negative_idx) > cfg.max_negative_windows_per_recording:
        negative_idx = rng.choice(
            negative_idx, cfg.max_negative_windows_per_recording, replace=False
        )
    return positive_idx, negative_idx


def finalize_windows(rows: list[dict], output_path) -> pd.DataFrame:
    windows = pd.DataFrame(rows)
    if windows.empty:
        raise RuntimeError("No windows created for external dataset")
    if windows.groupby("patient")["split"].nunique().gt(1).any():
        raise RuntimeError("Patient leakage detected while creating windows")
    windows["window_id"] = np.arange(len(windows), dtype=np.int64)
    output_path = __import__("pathlib").Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    windows.to_parquet(output_path, index=False)
    summary = windows.groupby("split").agg(
        windows=("label", "size"),
        positives=("label", "sum"),
        patients=("patient", "nunique"),
    )
    print(summary.to_string())
    print(f"Wrote {len(windows):,} windows to {output_path}")
    return windows
