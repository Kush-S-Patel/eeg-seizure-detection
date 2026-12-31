# EEG Seizure-Marker Proximity Detection

![Project banner](docs/showcase/figures/readme_banner.png)

**Author:** [Kush Patel](mailto:patelskush@gmail.com)  
**Task:** patient-independent seizure-marker-proximity detection on scalp EEG  
**Stack:** PyTorch · MNE · memmap window cache · AWS/BDSP ingest

> **Not a medical device.** This repo detects windows near technician workflow seizure markers, not multi-expert gold-standard seizure intervals. Do not use for diagnosis, treatment, or unattended alarms.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-1f6f8b)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-99c24d)](LICENSE)

---

## This repo vs the official dataset tooling

| | This project | Dataset authors' code |
|---|---|---|
| Purpose | ML detection pipeline, training, evaluation, showcase | BIDS conversion, de-ID, EHR extraction |
| GitHub | [Kush-S-Patel/eeg-seizure-detection](https://github.com/Kush-S-Patel/eeg-seizure-detection) | [`bdsp-core/Neurotech-EEG-Wrangling`](https://github.com/bdsp-core/Neurotech-EEG-Wrangling) |
| Contains EEG data? | No (code + lightweight metrics only) | N/A (points at BDSP download) |

**Dataset credits:** Morgan, K., Pickering, C., Goodwin, M., Wu, H., Ghanta, M., Gupta, A., Goldenholz, D., & Westover, M. B. (2026). *The Neurotech EEG Dataset* (version 1.0). Brain Data Science Platform. https://doi.org/10.60508/v99k-ek82

Access is credentialed under the BDSP DUA. Official project page / DOI are on [BDSP](https://bdsp.io/); the authors note that annotations are clinical workflow annotations, not multi-expert research labels.

---

## Highlights

- 10.2 TB clinical scalp EEG corpus (Neurotech / BDSP): 23,607 recordings, 4,914 patients, 212,186 hours
- End-to-end engineering: BIDS paths → Xltek weak labels → patient-level splits (zero leakage) → filter/resample → 244 GB window cache
- Detector: EEG Conformer + focal loss + TTA + temporal smoothing
- Metrics chosen for clinical relevance: PR-AUC, PRG-AUC, precision@recall, event FA/24h
- Honest null: preictal forecasting stayed near chance (failure analysis below)
- Classical baselines included: bandpower logistic regression and EEGNet CNN
- Cross-dataset zero-shot on CHB-MIT / Siena: ranking mostly holds, PR-AUC drops (CHB pooled 0.106 vs 0.460 in-domain)

### Headline test numbers (held-out patients)

| Model | PR-AUC | ROC-AUC | Δ PR-AUC vs spectral LR |
|---|---:|---:|---:|
| Logistic regression (bandpower) | 0.082 | 0.680 | — |
| EEGNet-style CNN | 0.174 | 0.757 | +0.09 |
| EEG Conformer (raw windows) | 0.318 | 0.780 | +0.24 |
| Conformer + 15 s max-smooth | **0.460** | **0.859** | **+0.38** |

The Conformer + smoothing stack beats bandpower logistic regression by 0.38 PR-AUC (0.082 → 0.460) and a compact EEGNet CNN by 0.29 PR-AUC (0.174 → 0.460) on the same held-out patients.

![Model comparison](docs/showcase/figures/model_comparison.png)

```text
Best: outputs/conformer_ft/best.pt
Eval: --smooth-seconds 15 --smooth-mode max
PR-AUC ≈ 0.46 (bootstrap 95% CI ≈ 0.44–0.48)  ·  ~12× test prevalence
Event sensitivity ≈ 60%  ·  ≈ 45 FA / 24h (SzCORE-style merge)
```

![PR curve](docs/showcase/figures/pr_curve_test.png)
![Operating points](docs/showcase/figures/operating_points.png)

---

## Plain-language framing

**What it is:** a model that scores 10‑second EEG windows for proximity to technician seizure markers (±30 s).

**What it is not:** clinically validated seizure-interval detection, FDA-ready software, or a bedside alarm.

That wording matches the dataset's own limitations section.

---

## Pipeline

![Pipeline](docs/showcase/figures/pipeline.png)

1. Collect credentialed Neurotech BIDS EEG + Xltek CSVs from BDSP  
2. Split by patient (train/val/test never share a person)  
3. Weak-label 10 s / 5 s-stride windows from marker proximity  
4. Preprocess once (18-ch bipolar, 0.5–45 Hz, 128 Hz) into a memmap cache  
5. Train Conformer with focal loss / imbalance handling  
6. Evaluate with PR/PRG, smoothing, event FA rates  

Full-scale path used rolling EC2 download → cache → delete raw EDF; cache archived to S3 (not in git).

---

## Cross-dataset evaluation (CHB-MIT, Siena)

Zero-shot: frozen Neurotech `conformer_ft` (the 0.460 in-domain stack, 15 s max-smooth) scored on **all** PhysioNet patients. No training or fine-tuning on CHB/Siena. External labels are true onset/offset intervals, not ±30 s marker proximity.

Because this is frozen inference, a train/val/test split does not protect against leakage — it only throws away patients. Headline numbers are **per-patient distributions** over the full corpora; pooled window PR-AUC is secondary (it is dominated by a few high-prevalence subjects).

| Corpus | N (evaluable PR) | Pooled PR-AUC | Per-patient PR-AUC median [IQR] | Pooled ROC-AUC | Per-patient ROC median [IQR] |
|---|---:|---:|---:|---:|---:|
| Neurotech (in-domain test) | held-out | **0.460** | — | **0.859** | — |
| CHB-MIT (zero-shot, all) | 23 / 23 | **0.106** | **0.205** [0.056–0.443] | 0.783 | **0.900** [0.761–0.935] |
| Siena (zero-shot, all) | 12 / 14 | 0.428 | **0.550** [0.334–0.766] | 0.770 | **0.886** [0.832–0.964] |

CHB-MIT is the primary transfer result (larger N, ~1.8% prevalence, coherent drop from 0.460 → 0.106 pooled PR). Ranking mostly survives (median ROC ~0.90); precision-recall collapses at low prevalence. Siena is supplementary: 2/14 patients have zero positives (excluded from PR/ROC), and per-patient PR spans 0.15–0.92.

Example spread (same checkpoint):

| Subject | Prevalence | PR-AUC | ROC-AUC |
|---|---:|---:|---:|
| chb11 | 2.3% | 0.751 | 0.983 |
| chb09 | 1.5% | 0.742 | 0.953 |
| chb01 | 0.9% | 0.014 | 0.704 |
| chb16 | 0.7% | 0.010 | 0.649 |
| PN17 | 7.6% | 0.922 | 0.960 |
| PN12 | 9.6% | 0.876 | 0.981 |
| PN00 | 31.2% | 0.482 | 0.599 |
| PN06 | 1.8% | 0.149 | 0.873 |

Full tables: [`docs/showcase/metrics/zeroshot_chb_per_patient.csv`](docs/showcase/metrics/zeroshot_chb_per_patient.csv), [`zeroshot_siena_per_patient.csv`](docs/showcase/metrics/zeroshot_siena_per_patient.csv).

CHB-MIT EDFs are already bipolar; the preprocessor maps those channels onto the same 18-channel 10–20 montage (including T7/T8 → T3/T4 aliases). PhysioNet files are **not** in this repo.

```powershell
seizure-detector prepare-external --dataset chb-mit --root path\to\chbmit
seizure-detector cache --windows data/artifacts/chb_mit/windows.parquet --cache-dir data/artifacts/chb_mit/window_cache
python scripts/zeroshot_per_patient_eval.py outputs/conformer_ft/best.pt `
  --windows data/artifacts/chb_mit/windows.parquet `
  --cache-dir data/artifacts/chb_mit/window_cache `
  --splits data/artifacts/chb_mit/splits.parquet `
  --output outputs/zeroshot_chb_full
```

Same pattern for Siena (`--dataset siena`, `data/artifacts/siena/...`). Raw EDFs and caches stay gitignored.

---

## Why forecasting failed

I tried preictal forecasting (SOP/SPH windows minutes before estimated onsets). Results stayed near chance (~1.1× prevalence), and a bandpower logistic probe also failed — so this was not merely “need a bigger net.”

Likely drivers:
1. Scalp EEG preictal signal is weak or inconsistent across patients at multi-minute horizons  
2. Onsets are approximate (clusters of point markers), injecting horizon noise  
3. Existing windows were detection-subsampled, not densely tiled in the preictal band  
4. Patient-independent evaluation is much harder than patient-specific forecasting literature  

Documenting the null is deliberate: detection ≠ forecasting on this setup.

---

## Resources & citations

| Resource | Use |
|---|---|
| Neurotech EEG Dataset (BDSP) — [DOI 10.60508/v99k-ek82](https://doi.org/10.60508/v99k-ek82) | Data source (full citation above) |
| [`bdsp-core/Neurotech-EEG-Wrangling`](https://github.com/bdsp-core/Neurotech-EEG-Wrangling) | Authors' BIDS/de-ID pipeline (not this repo) |
| [CHB-MIT Scalp EEG](https://physionet.org/content/chbmit/1.0.0/) | Pediatric interval-labeled corpus for zero-shot eval |
| [Siena Scalp EEG](https://physionet.org/content/siena-scalp-eeg/1.0.0/) | Adult interval-labeled corpus for zero-shot eval |
| EEGNet; Conformer / attention-EEG papers | Model families |
| Focal loss; Flach & Kull PRG; SzCORE-style events | Training / metrics |
| [arXiv:2404.15332](https://arxiv.org/abs/2404.15332) | Clinical-translation metric discipline |

---

## Scope

| Lens | Verdict |
|---|---|
| Applied ML / engineering portfolio | Strong — quantifiable scale, leakage hygiene, clinical metrics, honest failure analysis |
| Clinical deployment | Not ready — weak labels; R90 precision ~7%; hundreds–thousands FA/day at high recall |

See [`docs/FAQ.md`](docs/FAQ.md) for design choices (splits, loss, metrics, windows, smoothing, cache).

---

## Showcase notebooks (no EEG data required)

```powershell
python -m pip install -e ".[notebooks]"
jupyter notebook notebooks/
```

| Notebook | Content |
|---|---|
| [`01_project_walkthrough.ipynb`](notebooks/01_project_walkthrough.ipynb) | Story + splits |
| [`02_detection_results.ipynb`](notebooks/02_detection_results.ipynb) | PR/ROC efficacy |
| [`03_clinical_reality_check.ipynb`](notebooks/03_clinical_reality_check.ipynb) | Operating points and limits |

Assets: [`docs/showcase/`](docs/showcase/). Regenerate figures: `python scripts/make_showcase_assets.py`.

---

## Quickstart (code only)

This clone does not include raw EDFs, the 244 GB cache, or full prediction CSVs.

```powershell
python -m pip install -e ".[dev,notebooks]"
python -m pytest tests -q
```

To reproduce training you need BDSP credentialed access + your own cache build (`scripts/`, `infra/`). Never commit `data/raw/`, `data/artifacts/window_cache/`, or full `outputs/`.

### Layout

```text
src/seizure_detector/            # models, engine, metrics, CLI
src/seizure_detector/external/   # CHB-MIT / Siena interval adapters
notebooks/                       # lightweight demos
docs/showcase/                   # committed metrics + figures (no PHI/EEG)
docs/FAQ.md                      # design FAQ
scripts/                         # ingest helpers, baselines, showcase builder
tests/
```

---

## Disclaimer

Research/education only. Dataset access requires a BDSP credentialed DUA. Respect HIPAA-oriented terms: no re-identification attempts. Weak workflow labels limit clinical ceiling.

---

## AI / LLM disclosure

AI tools based on large language models (LLMs) were used to assist with this project:

- **Cursor** was used for code generation.
- **ChatGPT** was used to search for related research literature.

The author is responsible for the code, analysis, and conclusions in this repository. The detection models themselves are trained directly on EEG signals and do not use an LLM to make predictions.
