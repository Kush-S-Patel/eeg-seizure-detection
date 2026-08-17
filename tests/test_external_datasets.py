"""Unit tests for CHB-MIT / Siena adapters and prebipolar montage mapping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from seizure_detector.config import WindowConfig
from seizure_detector.external.chb_mit import parse_chb_summary
from seizure_detector.external.intervals import label_windows_by_intervals, patient_level_splits
from seizure_detector.external.siena import parse_siena_seizure_list
from seizure_detector.preprocess import (
    MONTAGE_NAMES,
    _normalize_bipolar_label,
    edf_looks_prebipolar,
    resolve_prebipolar_channels,
)


def test_normalize_bipolar_strips_mne_duplicate_suffix():
    assert _normalize_bipolar_label("T8-P8-0") == "T4-T6"
    assert _normalize_bipolar_label("F7-T7") == "F7-T3"
    assert _normalize_bipolar_label("EEG FP1-F7") == "FP1-F7"


def test_resolve_prebipolar_maps_chb_style_names():
    names = [
        "FP1-F7",
        "F7-T7",
        "T7-P7",
        "P7-O1",
        "FP2-F8",
        "F8-T8",
        "T8-P8-0",
        "P8-O2",
        "FP1-F3",
        "F3-C3",
        "C3-P3",
        "P3-O1",
        "FP2-F4",
        "F4-C4",
        "C4-P4",
        "P4-O2",
        "FZ-CZ",
        "CZ-PZ",
    ]
    assert edf_looks_prebipolar(names)
    picks, mask = resolve_prebipolar_channels(names)
    assert float(mask.sum()) == 18
    assert all(p is not None for p in picks)
    assert picks[MONTAGE_NAMES.index("T4-T6")] == names.index("T8-P8-0")


def test_parse_chb_summary_intervals(tmp_path: Path):
    text = """\
File Name: chb01_03.edf
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb01_15.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 1732 seconds
Seizure 1 End Time: 1772 seconds
Seizure 2 Start Time: 2000 seconds
Seizure 2 End Time: 2050 seconds
"""
    path = tmp_path / "chb01-summary.txt"
    path.write_text(text, encoding="utf-8")
    parsed = parse_chb_summary(path)
    assert parsed["chb01_03.edf"] == [(2996.0, 3036.0)]
    assert parsed["chb01_15.edf"] == [(1732.0, 1772.0), (2000.0, 2050.0)]


def test_parse_siena_per_file_and_multi_seizure(tmp_path: Path):
    path = tmp_path / "Seizures-list-PN00.txt"
    path.write_text(
        """\
Seizure n 1
File name: PN00-1.edf
Registration start time: 19.39.33
Seizure start time: 19.58.36
Seizure end time: 19.59.46

File name: PN01.edf
Registration start time: 19.00.44
Registration end time: 08.29.41

Seizure n 1
Start time: 21:51:02
End time: 21.51.56

Seizure n 2
Start time: 07.53.17
End time: 07.54.31
""",
        encoding="utf-8",
    )
    parsed = parse_siena_seizure_list(path)
    assert len(parsed["PN00-1.edf"]) == 1
    lo, hi = parsed["PN00-1.edf"][0]
    assert abs(lo - (19 * 3600 + 58 * 60 + 36 - (19 * 3600 + 39 * 60 + 33))) < 1e-6
    assert abs((hi - lo) - 70) < 1e-6
    assert len(parsed["PN01.edf"]) == 2
    # Midnight wrap for second seizure (07:53 after 19:00 start)
    assert parsed["PN01.edf"][1][0] > 12 * 3600


def test_interval_labeling_and_patient_splits():
    cfg = WindowConfig(window_seconds=10, negative_guard_seconds=30)
    starts = np.asarray([0.0, 100.0, 200.0, 250.0])
    intervals = np.asarray([[205.0, 230.0]])
    pos, neg = label_windows_by_intervals(starts, 10.0, intervals, cfg, overlap_frac=0.25)
    assert pos.tolist() == [False, False, True, False]
    assert neg[0] and neg[1]
    assert not neg[2] and not neg[3]  # peri-ictal / overlapping dropped from negatives
    assign = patient_level_splits([1, 1, 2, 3, 4, 5], seed=0)
    assert set(assign.values()) <= {"train", "val", "test"}
    assert len(assign) == 5


def test_live_chb_summary_if_present():
    summary = Path("src/DESTINATION/chb01/chb01-summary.txt")
    if not summary.is_file():
        return
    parsed = parse_chb_summary(summary)
    assert "chb01_03.edf" in parsed
    assert parsed["chb01_03.edf"][0] == (2996.0, 3036.0)


def test_live_siena_list_if_present():
    path = Path("src/DESTINATION1/PN00/Seizures-list-PN00.txt")
    if not path.is_file():
        return
    parsed = parse_siena_seizure_list(path)
    assert sum(len(v) for v in parsed.values()) >= 5
