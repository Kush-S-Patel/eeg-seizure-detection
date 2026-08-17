"""CHB-MIT Scalp EEG adapter (PhysioNet chbmit 1.0.0)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, WindowConfig
from ..preprocess import recording_info
from .intervals import (
    finalize_windows,
    label_windows_by_intervals,
    patient_level_splits,
    subsample_windows,
)

# chb21 is the same subject as chb01 (recorded 1.5 years later).
_SAME_SUBJECT = {"chb21": "chb01"}


def _case_patient_id(case: str, case_to_idx: dict[str, int]) -> int:
    root = _SAME_SUBJECT.get(case, case)
    return case_to_idx[root]


def parse_chb_summary(summary_path: Path) -> dict[str, list[tuple[float, float]]]:
    """Map relative edf filename -> list of (start_s, end_s) seizure intervals."""
    text = summary_path.read_text(encoding="utf-8", errors="replace")
    by_file: dict[str, list[tuple[float, float]]] = {}
    current: str | None = None
    pending_start: float | None = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("File Name:"):
            current = line.split(":", 1)[1].strip()
            by_file.setdefault(current, [])
            pending_start = None
        elif line.startswith("Seizure Start Time:") and current:
            # Formats: "Seizure Start Time: 2996 seconds" or "Seizure 1 Start Time: ..."
            m = re.search(r"(\d+)\s*seconds", line, re.I)
            pending_start = float(m.group(1)) if m else None
        elif line.startswith("Seizure End Time:") and current and pending_start is not None:
            m = re.search(r"(\d+)\s*seconds", line, re.I)
            if m:
                by_file[current].append((pending_start, float(m.group(1))))
            pending_start = None
        elif re.match(r"Seizure\s+\d+\s+Start Time:", line, re.I) and current:
            m = re.search(r"(\d+)\s*seconds", line, re.I)
            pending_start = float(m.group(1)) if m else None
        elif re.match(r"Seizure\s+\d+\s+End Time:", line, re.I) and current and pending_start is not None:
            m = re.search(r"(\d+)\s*seconds", line, re.I)
            if m:
                by_file[current].append((pending_start, float(m.group(1))))
            pending_start = None
    return by_file


def discover_chb_records(root: Path) -> pd.DataFrame:
    root = Path(root)
    rows = []
    cases = sorted(
        p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"chb\d+", p.name, re.I)
    )
    # Stable patient index; merge chb21 into chb01.
    bases = sorted({_SAME_SUBJECT.get(c, c) for c in cases})
    case_to_idx = {c: i + 1 for i, c in enumerate(bases)}
    for case in cases:
        summary = root / case / f"{case}-summary.txt"
        seizures = parse_chb_summary(summary) if summary.is_file() else {}
        edfs = sorted((root / case).glob("*.edf"))
        for edf in edfs:
            intervals = seizures.get(edf.name, [])
            rows.append(
                {
                    "record_id": f"{case}/{edf.stem}",
                    "case": case,
                    "patient": _case_patient_id(case, case_to_idx),
                    "session": int(re.sub(r"\D", "", edf.stem) or "0") or 0,
                    "edf_path": str(edf.resolve()),
                    "n_seizures": len(intervals),
                    "seizure_intervals": intervals,
                }
            )
    return pd.DataFrame(rows)


def build_chb_splits(
    records: pd.DataFrame,
    *,
    seed: int = 1337,
    output_path: Path | None = None,
) -> pd.DataFrame:
    assign = patient_level_splits(records["patient"].tolist(), seed=seed)
    splits = records.copy()
    splits["split"] = splits["patient"].map(assign)
    out = output_path or (ARTIFACTS_DIR / "chb_mit" / "splits.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [
        "record_id",
        "patient",
        "session",
        "split",
        "edf_path",
        "case",
        "n_seizures",
    ]
    table = splits[keep].copy()
    table.to_parquet(out, index=False)
    print(f"CHB splits: {table.groupby('split').patient.nunique().to_dict()} patients")
    print(f"Wrote {out}")
    return splits


def build_chb_windows(
    root: Path,
    *,
    cfg: WindowConfig = WindowConfig(),
    overlap_frac: float = 0.25,
    seed: int = 1337,
    max_records: int | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    records = discover_chb_records(root)
    out = output_path or (ARTIFACTS_DIR / "chb_mit" / "windows.parquet")
    splits = build_chb_splits(records, seed=seed, output_path=out.parent / "splits.parquet")
    interval_map = {
        r.record_id: list(r.seizure_intervals) for r in records.itertuples(index=False)
    }
    if max_records is not None:
        splits = splits.head(max_records)
    rng = np.random.default_rng(cfg.seed)
    rows: list[dict] = []
    for rec in splits.itertuples(index=False):
        edf = Path(rec.edf_path)
        if not edf.is_file():
            continue
        try:
            info = recording_info(edf)
        except (ValueError, OSError) as exc:
            print(f"  ! skip {edf.name}: {exc}")
            continue
        duration = float(info["duration_seconds"])
        if duration < cfg.window_seconds:
            continue
        intervals = interval_map.get(rec.record_id, [])
        arr = np.asarray(intervals, dtype=float).reshape(-1, 2) if intervals else np.zeros((0, 2))
        if len(arr):
            arr[:, 0] = np.clip(arr[:, 0], 0, duration)
            arr[:, 1] = np.clip(arr[:, 1], 0, duration)
            arr = arr[arr[:, 1] > arr[:, 0]]
        starts = np.arange(0.0, duration - cfg.window_seconds + 1e-9, cfg.stride_seconds)
        pos, neg = label_windows_by_intervals(
            starts, cfg.window_seconds, arr, cfg, overlap_frac=overlap_frac
        )
        pos_idx, neg_idx = subsample_windows(np.flatnonzero(pos), np.flatnonzero(neg), cfg, rng)
        for index, label in [
            *[(i, 1) for i in pos_idx],
            *[(i, 0) for i in neg_idx],
        ]:
            rows.append(
                {
                    "record_id": rec.record_id,
                    "patient": int(rec.patient),
                    "session": int(rec.session),
                    "split": rec.split,
                    "edf_path": str(edf),
                    "start_seconds": float(starts[index]),
                    "duration_seconds": float(cfg.window_seconds),
                    "label": int(label),
                    "label_source": "chb_interval_overlap",
                    "n_recording_seizure_markers": int(len(arr)),
                    "montage_mode": "prebipolar",
                }
            )
    return finalize_windows(rows, out)
