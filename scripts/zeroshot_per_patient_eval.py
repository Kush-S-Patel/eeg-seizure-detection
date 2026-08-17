"""Zero-shot inference on all external windows with per-patient metric breakdown."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from seizure_detector.engine import predict_windows
from seizure_detector.metrics import binary_metrics


def _subject_map(windows: pd.DataFrame, splits_path: Path | None) -> dict[int, str]:
    if splits_path is None or not splits_path.is_file():
        return {}
    splits = pd.read_parquet(splits_path)
    key = "subject" if "subject" in splits.columns else "case" if "case" in splits.columns else None
    if key is None:
        return {}
    return splits.groupby("patient")[key].first().astype(str).to_dict()


def per_patient_metrics(
    pred: pd.DataFrame,
    *,
    subject_by_patient: dict[int, str],
    threshold: float,
) -> pd.DataFrame:
    rows: list[dict] = []
    for pid, g in pred.groupby("patient"):
        y = g["label"].to_numpy(dtype=int)
        p = g["probability"].to_numpy(dtype=float)
        hours = float(g["duration_seconds"].sum() / 3600)
        n_pos = int(y.sum())
        n_neg = int((1 - y).sum())
        row: dict = {
            "patient": int(pid),
            "subject": subject_by_patient.get(int(pid), str(pid)),
            "n_windows": len(g),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "prevalence": float(y.mean()) if len(y) else 0.0,
            "evaluable_pr": bool(n_pos > 0 and n_neg > 0),
        }
        if row["evaluable_pr"]:
            m = binary_metrics(y, p, threshold, hours)
            row.update(
                {
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"],
                    "precision": m["precision"],
                    "f1": m["f1"],
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("patient")


def summarize(per_patient: pd.DataFrame, pooled: dict) -> dict:
    evaluable = per_patient[per_patient["evaluable_pr"]]
    out = {
        "n_patients_total": int(len(per_patient)),
        "n_patients_evaluable_pr": int(len(evaluable)),
        "n_patients_zero_positives": int((per_patient["n_pos"] == 0).sum()),
        "pooled": pooled,
    }
    for col in ("pr_auc", "roc_auc"):
        vals = evaluable[col].dropna().to_numpy(dtype=float)
        if len(vals):
            out[f"{col}_median"] = float(np.median(vals))
            out[f"{col}_iqr_lo"] = float(np.percentile(vals, 25))
            out[f"{col}_iqr_hi"] = float(np.percentile(vals, 75))
            out[f"{col}_mean"] = float(np.mean(vals))
    return out


def run(
    checkpoint: Path,
    windows_path: Path,
    cache_dir: Path,
    output_dir: Path,
    *,
    splits_path: Path | None = None,
    smooth_seconds: float = 15.0,
    smooth_mode: str = "max",
) -> dict:
    windows = pd.read_parquet(windows_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred = predict_windows(
        checkpoint,
        windows.reset_index(drop=True),
        cache_dir=cache_dir,
        smooth_seconds=smooth_seconds,
        smooth_mode=smooth_mode,
        tta_flip=True,
    )
    pred.to_csv(output_dir / "all_predictions_smooth15s.csv", index=False)

    threshold = float(pred["threshold"].iloc[0])
    hours = float(pred["duration_seconds"].sum() / 3600)
    pooled = binary_metrics(
        pred["label"].to_numpy(),
        pred["probability"].to_numpy(),
        threshold,
        hours,
    )
    pooled["smooth_seconds"] = smooth_seconds
    pooled["smooth_mode"] = smooth_mode

    subjects = _subject_map(windows, splits_path)
    per_patient = per_patient_metrics(pred, subject_by_patient=subjects, threshold=threshold)
    per_patient.to_csv(output_dir / "per_patient_metrics.csv", index=False)

    summary = summarize(per_patient, pooled)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--windows", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", default=None, help="Optional splits.parquet for subject/case ids")
    parser.add_argument("--smooth-seconds", type=float, default=15.0)
    parser.add_argument("--smooth-mode", default="max")
    args = parser.parse_args()
    summary = run(
        Path(args.checkpoint),
        Path(args.windows),
        Path(args.cache_dir),
        Path(args.output),
        splits_path=Path(args.splits) if args.splits else None,
        smooth_seconds=args.smooth_seconds,
        smooth_mode=args.smooth_mode,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
